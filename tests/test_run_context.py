"""
Guards utils/run_context.py.

The provenance block is the part of a run a reviewer actually checks, and it
has one dangerous optimization in it: artifact digests are cached by
(size, mtime_ns) rather than recomputed, because `data/drkg.tsv` is 384MB and
hashing it on every run would cost more than the run. A cache that returns a
stale digest for a changed file would attach the wrong provenance to every
result — silently, and in exactly the direction that makes a result look
reproducible when it is not. Most of this file is about that.
"""
import json
import os
import time

import pytest

from utils import run_context
from utils.run_context import (
    RunContext,
    atomic_write_json,
    checksum_artifacts,
    checksum_file,
    config_snapshot,
    file_digest,
    git_state,
    new_run_id,
)


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    """Point the digest cache at tmp so tests never write data/.checksums.json."""
    path = tmp_path / "checksums.json"
    monkeypatch.setenv("DRUG_CHECKSUM_CACHE", str(path))
    return path


# ---------------------------------------------------------------------------
# Run ids
# ---------------------------------------------------------------------------

def test_run_ids_are_unique_within_the_same_second():
    """Two batches started together must not share an output directory."""
    ids = {new_run_id() for _ in range(50)}
    assert len(ids) == 50


def test_run_ids_sort_chronologically():
    first = new_run_id()
    time.sleep(1.05)
    assert first < new_run_id()


# ---------------------------------------------------------------------------
# Checksums
# ---------------------------------------------------------------------------

def test_digest_matches_hashlib(tmp_path):
    import hashlib

    target = tmp_path / "f.bin"
    target.write_bytes(b"x" * 3_000_000)   # spans several read chunks
    assert file_digest(target) == hashlib.sha256(b"x" * 3_000_000).hexdigest()


def test_second_checksum_is_served_from_cache(tmp_path, isolated_cache):
    target = tmp_path / "f.bin"
    target.write_bytes(b"payload")

    first = checksum_file(target)
    second = checksum_file(target)

    assert "digest_cached" not in first
    assert second["digest_cached"] is True
    assert first["sha256"] == second["sha256"]


def test_changed_file_is_rehashed(tmp_path, isolated_cache):
    """The whole risk of the cache: a modified artifact keeping its old digest."""
    target = tmp_path / "f.bin"
    target.write_bytes(b"before")
    before = checksum_file(target)

    target.write_bytes(b"after")
    after = checksum_file(target)

    assert after["sha256"] != before["sha256"]
    assert after["sha256"] == file_digest(target)


def test_same_size_different_content_is_rehashed(tmp_path, isolated_cache):
    """Size alone would collide; mtime_ns is what separates these."""
    target = tmp_path / "f.bin"
    target.write_bytes(b"aaaa")
    before = checksum_file(target)

    time.sleep(0.01)
    target.write_bytes(b"bbbb")
    after = checksum_file(target)

    assert before["bytes"] == after["bytes"] == 4
    assert after["sha256"] != before["sha256"]


def test_cache_can_be_bypassed(tmp_path, isolated_cache):
    target = tmp_path / "f.bin"
    target.write_bytes(b"payload")
    checksum_file(target)
    assert "digest_cached" not in checksum_file(target, use_cache=False)


def test_corrupt_cache_file_is_survivable(tmp_path, isolated_cache):
    isolated_cache.write_text("{not json", encoding="utf-8")
    target = tmp_path / "f.bin"
    target.write_bytes(b"payload")
    assert checksum_file(target)["sha256"] == file_digest(target)


def test_missing_artifacts_are_recorded_as_absent(tmp_path):
    result = checksum_artifacts(paths=["data/does_not_exist.tsv"], compute=False)
    assert result["data/does_not_exist.tsv"] == {"present": False}


def test_checksum_free_run_is_labelled_as_such():
    """A run without digests must not be mistakable for one with them."""
    result = checksum_artifacts(paths=["requirements.txt"], compute=False)
    entry = result["requirements.txt"]
    assert entry["present"] is True
    assert entry["sha256"] is None
    assert "note" in entry


# ---------------------------------------------------------------------------
# Config snapshot
# ---------------------------------------------------------------------------

def test_config_snapshot_reads_live_weights():
    """Read from the owning module, so the snapshot cannot drift from the code."""
    from agents.reasoning_agent import DIMENSION_WEIGHTS

    snap = config_snapshot()
    assert len(snap["dimension_weights"]) == len(DIMENSION_WEIGHTS)
    assert snap["dimension_weights_sum"] == pytest.approx(1.0)


def test_config_snapshot_records_the_meta_learner_flag():
    """An absent flag would read as "not set", which is the opposite of true."""
    snap = config_snapshot()
    assert "meta_learner_trusted" in snap
    assert snap["meta_learner_trusted"] is False


def test_config_snapshot_records_key_presence_not_key_values(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-not-a-real-key")
    snap = config_snapshot()
    assert snap["env"]["GROQ_API_KEY"] is True
    assert "gsk-not-a-real-key" not in json.dumps(snap)


def test_options_are_recorded_verbatim():
    snap = config_snapshot({"max_candidates": 25, "evaluate_all": True})
    assert snap["options"] == {"max_candidates": 25, "evaluate_all": True}


# ---------------------------------------------------------------------------
# Git
# ---------------------------------------------------------------------------

def test_git_state_reports_commit_and_cleanliness():
    state = git_state()
    assert set(state) >= {"commit", "branch", "dirty"}
    if state["commit"] is not None:
        assert len(state["commit"]) == 40
        assert isinstance(state["dirty"], bool)


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

def test_timed_records_success(tmp_path):
    ctx = RunContext(run_id="r1", run_dir=tmp_path, compute_checksums=False)
    with ctx.timed("stage_a", drug="sildenafil"):
        pass

    record = ctx.timings[0]
    assert record["stage"] == "stage_a"
    assert record["ok"] is True
    assert record["drug"] == "sildenafil"
    assert record["seconds"] >= 0


def test_timed_records_failures_and_reraises(tmp_path):
    """A stage that runs long and then throws is the expensive case to see."""
    ctx = RunContext(run_id="r1", run_dir=tmp_path, compute_checksums=False)
    with pytest.raises(ValueError):
        with ctx.timed("stage_b"):
            raise ValueError("nope")

    record = ctx.timings[0]
    assert record["ok"] is False
    assert "ValueError: nope" in record["error"]


def test_timed_yields_a_mutable_record(tmp_path):
    ctx = RunContext(run_id="r1", run_dir=tmp_path, compute_checksums=False)
    with ctx.timed("stage_c") as fields:
        fields["n_candidates"] = 7
    assert ctx.timings[0]["n_candidates"] == 7


def test_timings_stream_to_disk_immediately(tmp_path):
    """A batch killed at hour three keeps the timings of what finished."""
    ctx = RunContext(run_id="r1", run_dir=tmp_path, compute_checksums=False)
    with ctx.timed("stage_a"):
        pass

    lines = (tmp_path / "timings.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["stage"] == "stage_a"


def test_stage_totals_aggregate_by_stage(tmp_path):
    ctx = RunContext(run_id="r1", run_dir=tmp_path, compute_checksums=False)
    for _ in range(3):
        with ctx.timed("drug"):
            pass
    with pytest.raises(RuntimeError):
        with ctx.timed("drug"):
            raise RuntimeError("x")

    totals = ctx.stage_totals()["drug"]
    assert totals["n"] == 4
    assert totals["n_failed"] == 1
    assert totals["mean_seconds"] == pytest.approx(
        totals["total_seconds"] / 4, abs=1e-6
    )


def test_context_without_a_run_dir_still_times(tmp_path):
    ctx = RunContext(run_id="r1", run_dir=None, compute_checksums=False)
    with ctx.timed("stage_a"):
        pass
    assert ctx.timings[0]["stage"] == "stage_a"
    assert ctx.finalize()["run_id"] == "r1"


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def test_finalize_writes_the_manifest(tmp_path):
    ctx = RunContext(run_id="r1", run_dir=tmp_path, compute_checksums=False)
    ctx.note("something a reader needs to know")
    ctx.finalize({"counts": {"ok": 2}})

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "r1"
    assert manifest["counts"] == {"ok": 2}
    assert manifest["notes"] == ["something a reader needs to know"]
    assert manifest["finished_at"] >= manifest["started_at"]
    assert "python" in manifest["environment"]


def test_provenance_is_attachable_to_every_result(tmp_path):
    ctx = RunContext(run_id="r1", run_dir=tmp_path, compute_checksums=False)
    prov = ctx.provenance()
    assert prov["run_id"] == "r1"
    assert prov["checksums_computed"] is False
    assert "artifacts" in prov and "git" in prov


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

def test_atomic_write_replaces_existing_content(tmp_path):
    target = tmp_path / "out.json"
    atomic_write_json(target, {"v": 1})
    atomic_write_json(target, {"v": 2})
    assert json.loads(target.read_text()) == {"v": 2}


def test_temp_file_is_pid_scoped(tmp_path, monkeypatch):
    """Two processes writing the same path must not share a temp file."""
    captured = []
    real_replace = os.replace

    def spy(src, dst):
        captured.append(str(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    atomic_write_json(tmp_path / "out.json", {"v": 1})
    assert str(os.getpid()) in captured[0]


def test_non_serialisable_values_do_not_crash_the_manifest(tmp_path):
    """`default=str` — a stray dataclass must not lose an entire run's manifest."""
    class Opaque:
        def __repr__(self):
            return "<opaque>"

    atomic_write_json(tmp_path / "out.json", {"weird": Opaque()})
    assert "opaque" in (tmp_path / "out.json").read_text()


def test_module_exposes_the_artifacts_it_claims_to_track():
    assert "data/drkg.tsv" in run_context.PROVENANCE_FILES
    assert "data/entity_maps.json" in run_context.PROVENANCE_FILES
    assert "data/meta_learner.pkl" in run_context.PROVENANCE_FILES
