"""
Per-run provenance: what code, what config, what data, how long.

A reviewer asked to reproduce a number wants four things, and none of them are
recoverable after the fact: the commit the run was made from, the configuration
that was in force, the checksums of the data artifacts it read, and where the
wall time went. This module collects all four into a manifest written next to
the results.

Usage (see `scripts/run_batch.py` for the real caller):

    ctx = RunContext.create(run_dir)
    with ctx.timed("discover_and_evaluate", drug="sildenafil"):
        result = agent.discover_and_evaluate("sildenafil")
    ctx.finalize()                    # writes manifest.json

Three deliberate choices:

* **Config is read from the modules that own it**, not re-declared here. A
  snapshot that drifts from the running code is worse than no snapshot, so
  every value is imported live and a failed import is recorded as an explicit
  `unavailable` marker rather than silently dropped.
* **Checksums are cached by (size, mtime).** `data/drkg.tsv` is 384MB; hashing
  it on every run would dominate a short batch, and on a 9p mount it is minutes.
  The cache is keyed on the file's own stat, so a changed file re-hashes.
* **Timings stream to disk as they complete.** A batch killed at hour three
  should still carry the timings of the drugs that finished.
"""

import getpass
import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Data artifacts whose content changes results. Missing ones are reported as
# absent rather than skipped -- "drkg.tsv was not present" is itself provenance.
PROVENANCE_FILES = (
    "data/drkg.tsv",
    "data/entity_maps.json",
    "data/meta_learner.pkl",
    "data/doid.json",
    "data/ground_truth.json",
    "data/hgtdr",
    "data/rotate_model",
)

_CHECKSUM_CACHE_ENV = "DRUG_CHECKSUM_CACHE"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_run_id() -> str:
    """A sortable, collision-free run identifier.

    The random suffix is not decoration: two runs started in the same second on
    the same machine would otherwise share an output directory and interleave
    their results.
    """
    return (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-" + uuid.uuid4().hex[:6])


# ---------------------------------------------------------------------------
# Git
# ---------------------------------------------------------------------------

def _git(*args: str) -> Optional[str]:
    """Run a git command in the repo root; None if git or the repo is absent."""
    try:
        out = subprocess.run(
            ("git", *args),
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def git_state() -> Dict[str, Any]:
    """Commit, branch, and whether the tree was dirty at run time.

    `dirty` matters more than the commit: a run made from an edited tree is not
    reproducible from that commit alone, and the manifest should say so rather
    than imply a clean checkout.
    """
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "branch": None, "dirty": None,
                "note": "not a git repository, or git unavailable"}

    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status),
        "dirty_files": [line[3:] for line in status.splitlines()][:50] if status else [],
    }


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------

def _checksum_cache_path() -> Path:
    override = os.getenv(_CHECKSUM_CACHE_ENV)
    if override:
        return Path(override)
    return REPO_ROOT / "data" / ".checksums.json"


def _load_checksum_cache() -> Dict[str, Dict[str, Any]]:
    path = _checksum_cache_path()
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_checksum_cache(cache: Dict[str, Dict[str, Any]]) -> None:
    path = _checksum_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(cache, indent=2, sort_keys=True))
    except OSError as exc:  # pragma: no cover - disk-full and similar
        logger.warning(f"Could not persist checksum cache: {exc}")


def file_digest(path: Path, chunk_size: int = 1 << 20) -> str:
    """sha256 of a file, streamed so a 384MB TSV does not enter memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checksum_file(path: Path, use_cache: bool = True) -> Dict[str, Any]:
    """Checksum one file, reusing a cached digest when (size, mtime) match."""
    stat = path.stat()
    record = {"path": str(path.relative_to(REPO_ROOT)) if _under_root(path) else str(path),
              "bytes": stat.st_size,
              "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}

    if not use_cache:
        record["sha256"] = file_digest(path)
        return record

    cache = _load_checksum_cache()
    key = str(path.resolve())
    hit = cache.get(key)
    if hit and hit.get("bytes") == stat.st_size and hit.get("mtime_ns") == stat.st_mtime_ns:
        record["sha256"] = hit["sha256"]
        record["digest_cached"] = True
        return record

    started = time.perf_counter()
    record["sha256"] = file_digest(path)
    cache[key] = {"sha256": record["sha256"], "bytes": stat.st_size,
                  "mtime_ns": stat.st_mtime_ns}
    _save_checksum_cache(cache)
    logger.info(f"hashed {record['path']} ({stat.st_size / 1e6:.0f} MB) "
                f"in {time.perf_counter() - started:.1f}s")
    return record


def _under_root(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def checksum_artifacts(
    paths: Iterable[str] = PROVENANCE_FILES,
    use_cache: bool = True,
    compute: bool = True,
) -> Dict[str, Any]:
    """Checksum every provenance artifact.

    Directories (the HGTDR and RotatE model dirs) are summarised by the
    checksums of their immediate files, so a swapped weight file is visible.

    `compute=False` records sizes and mtimes only -- useful for a smoke run
    where hashing 384MB is not worth the wall time. The distinction is recorded
    in the manifest so a checksum-free run cannot be mistaken for a checksummed
    one.
    """
    out: Dict[str, Any] = {}
    for rel in paths:
        path = REPO_ROOT / rel
        if not path.exists():
            out[rel] = {"present": False}
            continue

        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.is_file())
            out[rel] = {
                "present": True,
                "kind": "directory",
                "files": [
                    checksum_file(p, use_cache) if compute
                    else {"path": p.name, "bytes": p.stat().st_size}
                    for p in files
                ],
            }
            continue

        if compute:
            out[rel] = {"present": True, **checksum_file(path, use_cache)}
        else:
            stat = path.stat()
            out[rel] = {
                "present": True,
                "bytes": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "sha256": None,
                "note": "checksums disabled for this run",
            }
    return out


# ---------------------------------------------------------------------------
# Config snapshot
# ---------------------------------------------------------------------------

def _unavailable(exc: Exception) -> Dict[str, str]:
    return {"unavailable": f"{type(exc).__name__}: {exc}"}


def config_snapshot(options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Every knob that can move a reported number, read from its owning module.

    Imports are deferred and individually guarded: `ml_scoring_layer` pulls in
    torch and the DRKG loader, and a manifest is still worth writing on a
    machine where that import fails. A failed import is recorded, never
    silently omitted -- an absent `META_LEARNER_TRUSTED` in the manifest would
    otherwise read as "the flag was not set", which is the opposite of true.
    """
    snap: Dict[str, Any] = {"options": dict(options or {})}

    try:
        from agents.reasoning_agent import DIMENSION_WEIGHTS
        weights = {dim.value if hasattr(dim, "value") else str(dim): w
                   for dim, w in DIMENSION_WEIGHTS.items()}
        snap["dimension_weights"] = weights
        snap["dimension_weights_sum"] = round(sum(weights.values()), 10)
    except Exception as exc:  # pragma: no cover - import-environment dependent
        snap["dimension_weights"] = _unavailable(exc)

    try:
        from ml.ml_scoring_layer import META_LEARNER_TRUSTED
        snap["meta_learner_trusted"] = META_LEARNER_TRUSTED
    except Exception as exc:  # pragma: no cover - heavy optional deps
        snap["meta_learner_trusted"] = _unavailable(exc)

    # Discovery defaults live as literals in master_agent's option reads; they
    # are restated here as the documented defaults so a manifest from a run that
    # passed no options still records what was in force.
    snap["discovery_defaults"] = {
        "min_bridging_genes": 2,
        "max_qvalue": 0.05,
        "kg_max_results": 25,
        "max_candidates": 3,
        "baseline_shortcircuit": False,
    }

    snap["env"] = {
        # Presence only. The values are secrets and must never reach a manifest
        # that ends up in a repo or a supplementary file.
        "NCBI_API_KEY": bool(os.getenv("NCBI_API_KEY")),
        "PATENTSVIEW_API_KEY": bool(os.getenv("PATENTSVIEW_API_KEY")),
        "GROQ_API_KEY": bool(os.getenv("GROQ_API_KEY")),
        "OPENAI_API_KEY": bool(os.getenv("OPENAI_API_KEY")),
        "DRUG_CACHE_DIR": os.getenv("DRUG_CACHE_DIR"),
    }
    return snap


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same directory, then `os.replace`.

    Non-atomic writes are what make a resume scan unsafe: a Ctrl-C partway
    through `json.dump` leaves a truncated file that a `glob("*.json")` resume
    counts as a completed unit of work. `os.replace` is atomic on POSIX and on
    Windows, so a killed run leaves either the old file or the new one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover
                pass


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, default=str))


# ---------------------------------------------------------------------------
# RunContext
# ---------------------------------------------------------------------------

class RunContext:
    """Identity, config, provenance and timings for one batch or one CLI run."""

    def __init__(
        self,
        run_id: str,
        run_dir: Optional[Path] = None,
        options: Optional[Dict[str, Any]] = None,
        compute_checksums: bool = True,
    ):
        self.run_id = run_id
        self.run_dir = Path(run_dir) if run_dir else None
        self.options = dict(options or {})
        self.started_at = _utc_now()
        self.finished_at: Optional[str] = None
        self.timings: List[Dict[str, Any]] = []
        self.notes: List[str] = []

        self.git = git_state()
        self.config = config_snapshot(self.options)
        self.artifacts = checksum_artifacts(compute=compute_checksums)
        self.checksums_computed = compute_checksums

        self.timings_path: Optional[Path] = None
        if self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.timings_path = self.run_dir / "timings.jsonl"

    # -- construction ----------------------------------------------------

    @classmethod
    def create(
        cls,
        run_dir: Optional[Path] = None,
        run_id: Optional[str] = None,
        options: Optional[Dict[str, Any]] = None,
        compute_checksums: bool = True,
    ) -> "RunContext":
        """Build a context, defaulting `run_id` to `new_run_id()`."""
        return cls(run_id or new_run_id(), run_dir=run_dir, options=options,
                   compute_checksums=compute_checksums)

    # -- timing ----------------------------------------------------------

    @contextmanager
    def timed(self, stage: str, **fields: Any):
        """Time a stage and stream the record to `timings.jsonl` on exit.

        Failures are timed too, and carry `ok=False` plus the exception text --
        a stage that takes 90s and then throws is a different performance
        problem from one that returns in 90s, and a timings file that only
        records successes hides the expensive failures.

        Yields a mutable dict; anything put in it lands in the record.
        """
        extra: Dict[str, Any] = {}
        started = time.perf_counter()
        ok = True
        error = None
        try:
            yield extra
        except BaseException as exc:  # noqa: BLE001 - re-raised below
            ok = False
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record = {
                "run_id": self.run_id,
                "stage": stage,
                "seconds": round(time.perf_counter() - started, 3),
                "ok": ok,
                "ts": _utc_now(),
                **fields,
                **extra,
            }
            if error:
                record["error"] = error
            self._append_timing(record)

    def _append_timing(self, record: Dict[str, Any]) -> None:
        self.timings.append(record)
        if self.timings_path is None:
            return
        try:
            with open(self.timings_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
                fh.flush()
        except OSError as exc:  # pragma: no cover
            logger.warning(f"Could not append timing record: {exc}")

    def stage_totals(self) -> Dict[str, Dict[str, Any]]:
        """Per-stage count / total / mean seconds, for the manifest summary."""
        totals: Dict[str, Dict[str, Any]] = {}
        for record in self.timings:
            bucket = totals.setdefault(
                record["stage"], {"n": 0, "n_failed": 0, "total_seconds": 0.0}
            )
            bucket["n"] += 1
            bucket["total_seconds"] += record.get("seconds", 0.0)
            if not record.get("ok", True):
                bucket["n_failed"] += 1
        for bucket in totals.values():
            bucket["total_seconds"] = round(bucket["total_seconds"], 3)
            bucket["mean_seconds"] = round(bucket["total_seconds"] / bucket["n"], 3)
        return totals

    # -- output ----------------------------------------------------------

    def http_stats(self) -> Dict[str, Any]:
        try:
            from utils.http_client import get_http_stats
            return get_http_stats()
        except Exception as exc:  # pragma: no cover
            return _unavailable(exc)

    def note(self, message: str) -> None:
        """Record something a reader of the manifest needs to know."""
        self.notes.append(message)
        logger.info(message)

    def provenance(self) -> Dict[str, Any]:
        """The block attached to every result file."""
        return {
            "run_id": self.run_id,
            "git": self.git,
            "started_at": self.started_at,
            "checksums_computed": self.checksums_computed,
            "artifacts": self.artifacts,
        }

    def manifest(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at or _utc_now(),
            "git": self.git,
            "config": self.config,
            "checksums_computed": self.checksums_computed,
            "artifacts": self.artifacts,
            "http_stats": self.http_stats(),
            "stage_totals": self.stage_totals(),
            "notes": self.notes,
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "hostname": socket.gethostname(),
                "user": _safe_user(),
                "cwd": os.getcwd(),
            },
            **(extra or {}),
        }

    def finalize(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Stamp the end time and write `manifest.json` if a run dir was given."""
        self.finished_at = _utc_now()
        payload = self.manifest(extra)
        if self.run_dir is not None:
            atomic_write_json(self.run_dir / "manifest.json", payload)
        return payload


def _safe_user() -> Optional[str]:
    try:
        return getpass.getuser()
    except Exception:  # pragma: no cover - no passwd entry in some containers
        return None
