"""
Run the pipeline over a list of drugs, resumably.

`main.py` runs one drug in one process. Every evaluation-scale question -- what
fraction of KG candidates survive the gates, how the score distributions differ
by source -- needs hundreds of drugs, and a single process cannot be restarted
without losing the ones already done. This script is that runner.

    python scripts/run_batch.py --drugs tests/fixtures/drugs_5.txt
    python scripts/run_batch.py --drugs drugs.txt --max-candidates 10
    python scripts/run_batch.py --run-id 20260816T101500Z-ab12cd     # resume
    python scripts/run_batch.py --drugs drugs.txt --precache-only    # warm cache

Output layout:

    runs/<run_id>/
      results/<slug>.json     one per drug that completed
      errors/<slug>.json      one per drug that raised
      features.jsonl          one row per evaluated candidate (B2 harvest)
      timings.jsonl           streamed as stages complete
      manifest.json           commit, config, artifact checksums, http stats
      drugs.txt               the resolved input list, for reproducibility

Four properties this runner has that the obvious version does not:

* **One `MasterAgent` for the whole batch.** DRKG costs ~30s per process --
  `mechanistic_explainer` line-scans a 384MB TSV and `rotate_scorer` loads
  156MB of embeddings. Per-drug processes would spend more time loading the
  graph than using it. This is why A9's agent reuse had to land first.
* **Atomic result writes.** Resume works by listing `results/*.json`, so a
  half-written file from a Ctrl-C would be counted as done and silently
  truncate the batch. Every write goes through `.tmp` + `os.replace`.
* **SIGINT finishes the drug in flight.** Killing mid-drug wastes the API
  budget already spent on it and, worse, leaves cache entries for a candidate
  set no result file records. A second Ctrl-C exits immediately.
* **Per-drug errors are recorded, not fatal.** One drug ChEMBL cannot resolve
  must not end a six-hour batch.
"""

import argparse
import hashlib
import json
import logging
import random
import re
import signal
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.run_context import (  # noqa: E402
    RunContext,
    atomic_write_json,
    atomic_write_text,
    new_run_id,
)

logger = logging.getLogger("run_batch")

DEFAULT_RUNS_DIR = REPO_ROOT / "runs"

# Set by the SIGINT handler; checked between drugs.
_stop_requested = False


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------

def read_drug_list(path: Path) -> List[str]:
    """One drug per line. Blank lines and `#` comments ignored, order kept.

    Duplicates are dropped rather than run twice: the resume scan would skip
    the second occurrence anyway, so running it would just be a silent no-op
    that inflates the "to do" count.
    """
    drugs: List[str] = []
    seen = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        name = raw.split("#", 1)[0].strip()
        if not name:
            continue
        key = name.lower()
        if key in seen:
            logger.warning(f"duplicate in drug list, skipping: {name}")
            continue
        seen.add(key)
        drugs.append(name)
    return drugs


def slug(name: str) -> str:
    """Filesystem-safe, collision-free, stable identifier for a drug name.

    Stability is the requirement: resume matches `results/<slug>.json` against
    the input list, so a slug that changed between runs would re-run
    everything. A hash suffix is appended whenever the slug is lossy, so
    "vitamin c" and "vitamin-c" cannot collide onto one result file.
    """
    normalized = name.strip().lower()
    safe = re.sub(r"[^a-z0-9._-]+", "_", normalized).strip("_")
    if safe == normalized and safe:
        return safe
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:6]
    return f"{safe or 'drug'}-{digest}"


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------

def _install_sigint_handler():
    """First Ctrl-C requests a graceful stop; second one is immediate."""
    original = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        global _stop_requested
        if _stop_requested:
            logger.warning("second interrupt — exiting now, current drug is lost")
            signal.signal(signal.SIGINT, original)
            raise KeyboardInterrupt
        _stop_requested = True
        logger.warning(
            "interrupt received — finishing the drug in flight, then stopping. "
            "Ctrl-C again to abandon it."
        )

    signal.signal(signal.SIGINT, handler)
    return original


# ---------------------------------------------------------------------------
# Per-drug work
# ---------------------------------------------------------------------------

def _discard(path: Path) -> None:
    """Remove a superseded artifact, tolerating its absence.

    Never raises: a drug that just produced a good result must not be recorded
    as a crash because a stale file from an earlier run could not be unlinked.
    """
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning(f"could not remove stale {path.name}: {exc}")


def _http_delta(before: Dict[str, Dict[str, int]],
                after: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, int]]:
    """Per-API counters attributable to one drug.

    The counters are process-global and cumulative; resetting them per drug
    would destroy the batch total, so the delta is taken instead.
    """
    delta: Dict[str, Dict[str, int]] = {}
    for api, counters in after.items():
        prior = before.get(api, {})
        diff = {k: v - prior.get(k, 0) for k, v in counters.items()}
        if any(diff.values()):
            delta[api] = diff
    return delta


def harvest_features(result: Dict[str, Any], drug: str, run_id: str) -> List[Dict[str, Any]]:
    """Feature rows for every evaluated candidate of one drug.

    Uses the same `extract_features` the ML layer calls at serve time — that
    shared definition is the whole point of `ml/feature_extraction.py`.
    Imported lazily so a batch run with the ML stack unavailable still produces
    results; the harvest is a by-product, not the deliverable.
    """
    try:
        from ml.feature_extraction import extract_from_candidate
    except Exception as exc:  # pragma: no cover - optional-deps environment
        logger.warning(f"feature harvest unavailable: {exc}")
        return []

    rows = []
    for candidate in result.get("candidates") or []:
        try:
            rows.append(extract_from_candidate(candidate, drug, run_id))
        except Exception as exc:
            logger.warning(f"feature extraction failed for {drug} → "
                           f"{candidate.get('indication')}: {exc}")
    return rows


def run_one(
    agent,
    drug: str,
    options: Dict[str, Any],
    ctx: RunContext,
    results_dir: Path,
    errors_dir: Path,
    features_path: Path,
) -> str:
    """Evaluate one drug and write its result. Returns 'ok', 'failed' or 'error'.

    'failed' means the pipeline returned an `error` key (an unresolvable drug,
    a discovery step that found nothing) — a normal outcome that belongs in the
    errors directory, not a crash.

    A drug leaves behind exactly one artifact: a result *or* an error, never
    both. Resume reads `results/*.json` to decide what is done, so a stale
    result beside a fresh error means a re-run that failed is treated as
    finished — the outcome the error file was written to prevent. Seen for
    real: propranolol had a 0-candidate result from a ChEMBL outage, and the
    `--fresh` re-run that correctly failed left the old result in place.
    """
    from utils.http_client import get_http_stats

    name = slug(drug)
    before = get_http_stats()

    result_path = results_dir / f"{name}.json"
    error_path = errors_dir / f"{name}.json"

    try:
        with ctx.timed("drug", drug=drug, slug=name) as timing:
            result = agent.discover_and_evaluate(drug, options=dict(options))
            candidates = result.get("candidates") or []
            timing["n_candidates_evaluated"] = len(candidates)
            timing["n_candidates_discovered"] = (
                result.get("discovery_result", {}) or {}
            ).get("candidates_found")
            timing["error"] = result.get("error")
    except Exception as exc:
        logger.exception(f"{drug}: pipeline raised")
        atomic_write_json(error_path, {
            "drug": drug,
            "run_id": ctx.run_id,
            "error": f"{type(exc).__name__}: {exc}",
            "http_delta": _http_delta(before, get_http_stats()),
        })
        _discard(result_path)
        return "error"

    http_delta = _http_delta(before, get_http_stats())
    result["run_id"] = ctx.run_id
    result["provenance"] = ctx.provenance()
    result["http_stats_delta"] = http_delta

    if result.get("error"):
        atomic_write_json(error_path, {
            "drug": drug,
            "run_id": ctx.run_id,
            "error": result["error"],
            "http_delta": http_delta,
            "result": result,
        })
        _discard(result_path)
        return "failed"

    atomic_write_json(result_path, result)
    _discard(error_path)

    rows = harvest_features(result, drug, ctx.run_id)
    if rows:
        from ml.feature_extraction import append_jsonl
        append_jsonl(features_path, rows)

    return "ok"


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------

def build_options(args: argparse.Namespace) -> Dict[str, Any]:
    """Pipeline options from CLI flags, omitting anything not passed.

    Only explicitly-set flags are included so the pipeline's own defaults stay
    the single source of truth; a runner that restates them drifts from them.
    """
    options: Dict[str, Any] = {"population": args.population}
    if args.precache_only:
        # Phase 1 only: profile the drug and generate candidates, evaluate none.
        # That is where the cold cost lives (ChEMBL, Open Targets, the DRKG
        # walk), so warming it makes a later demo run fast without paying for
        # the LLM-heavy Phase 2 twice.
        options["max_candidates"] = 0
    elif args.evaluate_all:
        options["evaluate_all"] = True
    elif args.max_candidates is not None:
        options["max_candidates"] = args.max_candidates

    for flag, key in (
        ("min_bridging_genes", "min_bridging_genes"),
        ("max_qvalue", "max_qvalue"),
        ("kg_max_results", "kg_max_results"),
    ):
        value = getattr(args, flag)
        if value is not None:
            options[key] = value

    if args.baseline_shortcircuit:
        options["baseline_shortcircuit"] = True
    return options


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the repurposing pipeline over a list of drugs, resumably."
    )
    parser.add_argument("--drugs", type=Path,
                        help="file with one drug name per line ('#' comments allowed)")
    parser.add_argument("--drug", action="append", default=[], metavar="NAME",
                        help="a drug name; repeatable, combines with --drugs")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR,
                        help=f"base output directory (default: {DEFAULT_RUNS_DIR})")
    parser.add_argument("--run-id", help="resume this run id, or name a new one")
    parser.add_argument("--fresh", action="store_true",
                        help="re-run drugs that already have result files")
    parser.add_argument("--limit", type=int, help="stop after this many drugs")
    parser.add_argument("--shuffle", action="store_true",
                        help="shuffle the drug list (use with --seed)")
    parser.add_argument("--seed", type=int, default=0, help="shuffle seed")
    parser.add_argument("--population", default="general_adult")
    parser.add_argument("--max-candidates", type=int,
                        help="candidates evaluated per drug (pipeline default: 3)")
    parser.add_argument("--evaluate-all", action="store_true",
                        help="evaluate every discovered candidate")
    parser.add_argument("--min-bridging-genes", type=int)
    parser.add_argument("--max-qvalue", type=float)
    parser.add_argument("--kg-max-results", type=int)
    parser.add_argument("--baseline-shortcircuit", action="store_true",
                        help="re-enable the approved-indication short-circuit (off by default)")
    parser.add_argument("--precache-only", action="store_true",
                        help="Phase 1 only — warm the cache without evaluating candidates")
    parser.add_argument("--no-checksums", action="store_true",
                        help="skip artifact hashing (faster start, weaker provenance)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s  %(message)s",
    )

    # ---- resolve the run directory ------------------------------------
    # The id is generated before the context so the run directory is named
    # correctly from the first write; a rename afterwards would race any
    # concurrently-started batch.
    run_id = args.run_id or new_run_id()
    run_dir = args.runs_dir / run_id
    ctx = RunContext.create(
        run_dir=run_dir,
        run_id=run_id,
        options=build_options(args),
        compute_checksums=not args.no_checksums,
    )

    results_dir = run_dir / "results"
    errors_dir = run_dir / "errors"
    results_dir.mkdir(parents=True, exist_ok=True)
    errors_dir.mkdir(parents=True, exist_ok=True)
    features_path = run_dir / "features.jsonl"

    # ---- resolve the drug list ----------------------------------------
    # `drugs.txt` is the run's canonical input list, and resume reads it when no
    # new input is given. It therefore records the list *before* --shuffle and
    # --limit are applied: writing the truncated working set would silently
    # shrink the run, so a later resume without --limit would never see the
    # drugs the first invocation deferred.
    recorded_path = run_dir / "drugs.txt"
    recorded = read_drug_list(recorded_path) if recorded_path.exists() else []

    supplied: List[str] = []
    if args.drugs:
        if not args.drugs.exists():
            parser.error(f"drug list not found: {args.drugs}")
        supplied.extend(read_drug_list(args.drugs))
    supplied.extend(args.drug)

    if not supplied and not recorded:
        parser.error("no drugs given (--drugs FILE or --drug NAME)")

    # Recorded first so resume order is stable; anything new is appended.
    seen = {d.lower() for d in recorded}
    drugs = list(recorded) + [d for d in supplied
                              if not (d.lower() in seen or seen.add(d.lower()))]
    if recorded and not supplied:
        logger.info(f"resuming from recorded list: {len(drugs)} drugs")

    atomic_write_text(recorded_path, "\n".join(drugs) + "\n")

    # Selection applies to this invocation only.
    n_recorded = len(drugs)
    if args.shuffle:
        random.Random(args.seed).shuffle(drugs)
    if args.limit is not None:
        drugs = drugs[: args.limit]

    selection = {"drugs_recorded": n_recorded, "drugs_selected": len(drugs),
                 "limit": args.limit, "shuffle": args.shuffle,
                 "seed": args.seed if args.shuffle else None}

    # ---- resume --------------------------------------------------------
    # A result file is only ever created by an atomic replace, so its presence
    # means that drug genuinely finished. Errors are NOT treated as done: a
    # transient API failure should be retried on the next invocation.
    done = set()
    if not args.fresh:
        done = {p.stem for p in results_dir.glob("*.json")}
    todo = [d for d in drugs if slug(d) not in done]

    logger.info(f"run_id      : {ctx.run_id}")
    logger.info(f"run dir     : {run_dir}")
    logger.info(f"commit      : {ctx.git.get('commit')} "
                f"({'dirty' if ctx.git.get('dirty') else 'clean'})")
    logger.info(f"drugs       : {len(drugs)} selected of {n_recorded} recorded, "
                f"{len(done)} already done, {len(todo)} to run")
    if args.precache_only:
        logger.info("mode        : precache only (Phase 1, no candidate evaluation)")

    if not todo:
        logger.info("nothing to do")
        ctx.finalize({"drugs_total": len(drugs), "selection": selection,
                      "counts": {"ok": 0, "failed": 0, "error": 0,
                                 "skipped": len(done)}})
        return 0

    # ---- the batch -----------------------------------------------------
    original_sigint = _install_sigint_handler()
    counts = {"ok": 0, "failed": 0, "error": 0, "skipped": len(done)}
    started = time.perf_counter()

    # A provider outage is invisible from the results: every agent falls back to
    # its lexicon and the batch reports success. Check once, up front, loudly.
    from utils.llm_client import llm_health, preflight_llm
    llm_status = preflight_llm()
    if llm_status.get("ok"):
        logger.info(f"llm         : {llm_status['provider']}/{llm_status['model']} ready")
    elif llm_status.get("configured"):
        logger.error(f"llm         : UNUSABLE — {llm_status.get('detail')}")
        logger.error("              this batch will run on lexicon/regex fallbacks only")
    else:
        logger.warning("llm         : not configured; rule-based fallbacks only")

    try:
        with ctx.timed("agent_construction"):
            from agents.master_agent import MasterAgent
            agent = MasterAgent()

        for i, drug in enumerate(todo, 1):
            if _stop_requested:
                ctx.note(f"stopped by interrupt after {i - 1} of {len(todo)} drugs")
                break
            logger.info(f"[{i}/{len(todo)}] {drug}")
            outcome = run_one(agent, drug, ctx.options, ctx,
                              results_dir, errors_dir, features_path)
            counts[outcome] += 1
            logger.info(f"[{i}/{len(todo)}] {drug} → {outcome}")

    except KeyboardInterrupt:
        ctx.note("abandoned mid-drug by a second interrupt")
    finally:
        signal.signal(signal.SIGINT, original_sigint)
        elapsed = round(time.perf_counter() - started, 1)
        health = llm_health()
        manifest = ctx.finalize({
            "drugs_total": len(drugs),
            "drugs_attempted": counts["ok"] + counts["failed"] + counts["error"],
            "selection": selection,
            "counts": counts,
            "elapsed_seconds": elapsed,
            "precache_only": args.precache_only,
            "interrupted": _stop_requested,
            "llm_preflight": llm_status,
            "llm_health": health,
        })

        from utils.http_client import log_http_stats
        log_http_stats()
        logger.info(f"\n{'=' * 70}")
        logger.info(f"run {ctx.run_id} — {counts['ok']} ok, {counts['failed']} failed, "
                    f"{counts['error']} error, {counts['skipped']} skipped, {elapsed}s")
        logger.info(f"llm      : {health['live']} live, {health['cached']} cached, "
                    f"{health['failed']} failed")
        # Loud, because the results are already written and look fine. A run
        # whose LLM layer was mostly dead is not a run to draw conclusions from.
        if health["failed"]:
            for message, count in health["errors"].items():
                logger.error(f"           {count}x {message}")
        logger.info(f"results  : {results_dir}")
        logger.info(f"manifest : {run_dir / 'manifest.json'}")
        if _stop_requested:
            logger.info(f"resume   : python scripts/run_batch.py --run-id {ctx.run_id}")
        logger.info(f"{'=' * 70}")
        json.dumps(manifest, default=str)  # fail loudly here, not on read

    return 1 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
