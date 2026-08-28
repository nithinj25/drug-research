"""
Guards scripts/run_batch.py and the atomic-write helpers it depends on.

The failure this file is really about: resume works by listing
`results/*.json`, so any way a partial file can appear in that directory turns
a killed batch into a *silently truncated* one — the rerun skips the drug, the
result file is half a JSON document, and nothing raises until something tries
to parse it days later. Every test here is downstream of that.

MasterAgent is stubbed. Constructing the real one loads 156MB of embeddings and
line-scans a 384MB TSV, and none of that is what these tests are checking.
"""
import json
import sys
import types
from pathlib import Path

import pytest

import scripts.run_batch as run_batch
from utils.run_context import atomic_write_json, atomic_write_text

FIXTURES = Path(__file__).resolve().parent / "fixtures"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class StubMaster:
    """Records the drugs it was asked to evaluate."""

    calls = []
    raise_on = set()
    error_on = set()

    def __init__(self):
        type(self).constructions += 1

    constructions = 0

    def discover_and_evaluate(self, drug, options=None):
        type(self).calls.append(drug)
        if drug in type(self).raise_on:
            raise RuntimeError(f"boom: {drug}")
        if drug in type(self).error_on:
            return {"drug_name": drug, "error": "DrugProfiler failed: not found"}
        return {
            "drug_name": drug,
            "chembl_id": "CHEMBL1",
            "discovery_result": {"candidates_found": 2, "top_candidates": []},
            "candidates": [
                {
                    "indication": "Disease A",
                    "source": "kg_abc",
                    "tier": "tier_2_plausible",
                    "composite_score": 0.31,
                    "agent_results": {"molecular": {"overlap_score": 0.2,
                                                    "has_mechanistic_overlap": True}},
                }
            ],
            "options_seen": dict(options or {}),
        }


@pytest.fixture(autouse=True)
def _reset_stub(monkeypatch):
    StubMaster.calls = []
    StubMaster.raise_on = set()
    StubMaster.error_on = set()
    StubMaster.constructions = 0
    # The stop flag is module-global; a test that trips it would leak into the next.
    monkeypatch.setattr(run_batch, "_stop_requested", False, raising=False)

    stub_module = types.ModuleType("agents.master_agent")
    stub_module.MasterAgent = StubMaster
    monkeypatch.setitem(sys.modules, "agents.master_agent", stub_module)
    yield


@pytest.fixture
def drugs_file(tmp_path):
    path = tmp_path / "drugs.txt"
    path.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    return path


def run(tmp_path, *args):
    """Invoke the CLI with checksums off (they hash a 384MB TSV)."""
    return run_batch.main([
        "--runs-dir", str(tmp_path / "runs"), "--no-checksums", *args
    ])


def only_run_dir(tmp_path) -> Path:
    dirs = [p for p in (tmp_path / "runs").iterdir() if p.is_dir()]
    assert len(dirs) == 1, f"expected one run dir, found {dirs}"
    return dirs[0]


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------

def test_read_drug_list_strips_comments_and_blanks(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text(
        "# header\n\nsildenafil   # thin profile\nmetformin\n\n  \n", encoding="utf-8"
    )
    assert run_batch.read_drug_list(path) == ["sildenafil", "metformin"]


def test_read_drug_list_drops_duplicates_case_insensitively(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("aspirin\nAspirin\nmetformin\n", encoding="utf-8")
    assert run_batch.read_drug_list(path) == ["aspirin", "metformin"]


def test_shipped_fixture_parses():
    drugs = run_batch.read_drug_list(FIXTURES / "drugs_5.txt")
    assert len(drugs) == 5
    assert "sildenafil" in drugs
    assert all("#" not in d for d in drugs)


# ---------------------------------------------------------------------------
# Slugs — the key resume depends on
# ---------------------------------------------------------------------------

def test_slug_is_stable_across_calls():
    """An unstable slug would re-run the entire batch on resume."""
    assert run_batch.slug("Sildenafil") == run_batch.slug("sildenafil  ")


def test_slug_is_filesystem_safe():
    assert "/" not in run_batch.slug("acetylsalicylic acid / aspirin")
    assert " " not in run_batch.slug("vitamin c")


def test_lossy_slugs_do_not_collide():
    """"vitamin c" and "vitamin-c" both flatten; a hash suffix keeps them apart.

    Colliding would silently overwrite one drug's results with another's.
    """
    assert run_batch.slug("vitamin c") != run_batch.slug("vitamin_c")


def test_clean_names_keep_a_readable_slug():
    assert run_batch.slug("metformin") == "metformin"


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

def test_atomic_write_leaves_no_temp_file(tmp_path):
    target = tmp_path / "out.json"
    atomic_write_json(target, {"a": 1})
    assert json.loads(target.read_text()) == {"a": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_failed_write_preserves_the_previous_file(tmp_path, monkeypatch):
    """A crash mid-write must leave the old file, never a truncated new one."""
    import os

    target = tmp_path / "out.json"
    atomic_write_json(target, {"version": 1})

    def explode(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", explode)
    with pytest.raises(OSError):
        atomic_write_json(target, {"version": 2})

    assert json.loads(target.read_text()) == {"version": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_creates_missing_parents(tmp_path):
    target = tmp_path / "a" / "b" / "c.txt"
    atomic_write_text(target, "hello")
    assert target.read_text() == "hello"


# ---------------------------------------------------------------------------
# The batch itself
# ---------------------------------------------------------------------------

def test_batch_writes_one_result_per_drug(tmp_path, drugs_file):
    assert run(tmp_path, "--drugs", str(drugs_file)) == 0
    run_dir = only_run_dir(tmp_path)

    results = sorted(p.stem for p in (run_dir / "results").glob("*.json"))
    assert results == ["alpha", "beta", "gamma"]
    assert StubMaster.calls == ["alpha", "beta", "gamma"]


def test_every_result_file_is_parseable(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    for path in (only_run_dir(tmp_path) / "results").glob("*.json"):
        json.loads(path.read_text(encoding="utf-8"))


def test_agent_is_constructed_once_for_the_whole_batch(tmp_path, drugs_file):
    """DRKG costs ~30s per construction; per-drug would dominate the run."""
    run(tmp_path, "--drugs", str(drugs_file))
    assert StubMaster.constructions == 1


def test_resume_skips_completed_drugs(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    run_id = only_run_dir(tmp_path).name

    StubMaster.calls = []
    assert run(tmp_path, "--run-id", run_id) == 0
    assert StubMaster.calls == [], "resume re-ran drugs that already had results"


def test_resume_reruns_only_the_missing_drug(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    run_dir = only_run_dir(tmp_path)
    (run_dir / "results" / "beta.json").unlink()

    StubMaster.calls = []
    run(tmp_path, "--run-id", run_dir.name)
    assert StubMaster.calls == ["beta"]


def test_resume_reads_the_recorded_drug_list(tmp_path, drugs_file):
    """A resume needs no --drugs: the list it ran is recorded in the run dir."""
    run(tmp_path, "--drugs", str(drugs_file))
    run_dir = only_run_dir(tmp_path)
    assert (run_dir / "drugs.txt").exists()
    (run_dir / "results" / "gamma.json").unlink()

    StubMaster.calls = []
    run(tmp_path, "--run-id", run_dir.name)
    assert StubMaster.calls == ["gamma"]


def test_fresh_reruns_everything(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    run_dir = only_run_dir(tmp_path)

    StubMaster.calls = []
    run(tmp_path, "--run-id", run_dir.name, "--fresh")
    assert StubMaster.calls == ["alpha", "beta", "gamma"]


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------

def test_a_raising_drug_does_not_end_the_batch(tmp_path, drugs_file):
    StubMaster.raise_on = {"beta"}
    assert run(tmp_path, "--drugs", str(drugs_file)) == 1  # non-zero: something errored
    run_dir = only_run_dir(tmp_path)

    assert sorted(p.stem for p in (run_dir / "results").glob("*.json")) == ["alpha", "gamma"]
    assert (run_dir / "errors" / "beta.json").exists()
    assert StubMaster.calls == ["alpha", "beta", "gamma"]


def test_pipeline_level_error_goes_to_errors_not_results(tmp_path, drugs_file):
    StubMaster.error_on = {"alpha"}
    run(tmp_path, "--drugs", str(drugs_file))
    run_dir = only_run_dir(tmp_path)

    assert not (run_dir / "results" / "alpha.json").exists()
    payload = json.loads((run_dir / "errors" / "alpha.json").read_text())
    assert "DrugProfiler failed" in payload["error"]


def test_errored_drugs_are_retried_on_resume(tmp_path, drugs_file):
    """A transient API failure must not be recorded as permanently done."""
    StubMaster.raise_on = {"beta"}
    run(tmp_path, "--drugs", str(drugs_file))
    run_id = only_run_dir(tmp_path).name

    StubMaster.raise_on = set()
    StubMaster.calls = []
    run(tmp_path, "--run-id", run_id)
    assert StubMaster.calls == ["beta"]


# ---------------------------------------------------------------------------
# One artifact per drug
#
# Resume decides what is done by listing results/*.json. A result left beside a
# fresh error therefore un-does the error: the drug is skipped on the next
# resume even though its last run failed. Observed for real — propranolol got a
# 0-candidate result from a ChEMBL outage, and the --fresh re-run that failed
# correctly left the stale result in place.
# ---------------------------------------------------------------------------

def test_fresh_failure_removes_the_earlier_result(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    run_id = only_run_dir(tmp_path).name
    run_dir = only_run_dir(tmp_path)
    assert (run_dir / "results" / "alpha.json").exists()

    StubMaster.error_on = {"alpha"}
    run(tmp_path, "--run-id", run_id, "--fresh")

    assert not (run_dir / "results" / "alpha.json").exists()
    assert (run_dir / "errors" / "alpha.json").exists()


def test_drug_that_failed_on_rerun_is_retried_not_skipped(tmp_path, drugs_file):
    """The property the file cleanup exists for, stated end to end."""
    run(tmp_path, "--drugs", str(drugs_file))
    run_id = only_run_dir(tmp_path).name

    StubMaster.error_on = {"alpha"}
    run(tmp_path, "--run-id", run_id, "--fresh")

    StubMaster.error_on = set()
    StubMaster.calls = []
    run(tmp_path, "--run-id", run_id)
    assert StubMaster.calls == ["alpha"]


def test_fresh_crash_removes_the_earlier_result(tmp_path, drugs_file):
    """Same invariant on the raising path, which writes errors separately."""
    run(tmp_path, "--drugs", str(drugs_file))
    run_id = only_run_dir(tmp_path).name
    run_dir = only_run_dir(tmp_path)

    StubMaster.raise_on = {"beta"}
    run(tmp_path, "--run-id", run_id, "--fresh")

    assert not (run_dir / "results" / "beta.json").exists()
    assert (run_dir / "errors" / "beta.json").exists()


def test_success_clears_a_stale_error(tmp_path, drugs_file):
    """The reverse: a drug that recovers must not keep an error file forever.

    Without this, `errors/` accumulates entries contradicted by `results/`, and
    the run's own error count stops describing its final state.
    """
    StubMaster.raise_on = {"beta"}
    run(tmp_path, "--drugs", str(drugs_file))
    run_id = only_run_dir(tmp_path).name
    run_dir = only_run_dir(tmp_path)
    assert (run_dir / "errors" / "beta.json").exists()

    StubMaster.raise_on = set()
    run(tmp_path, "--run-id", run_id)

    assert (run_dir / "results" / "beta.json").exists()
    assert not (run_dir / "errors" / "beta.json").exists()


def test_no_drug_has_both_artifacts(tmp_path, drugs_file):
    StubMaster.error_on = {"alpha"}
    StubMaster.raise_on = {"beta"}
    run(tmp_path, "--drugs", str(drugs_file))
    run_dir = only_run_dir(tmp_path)

    results = {p.stem for p in (run_dir / "results").glob("*.json")}
    errors = {p.stem for p in (run_dir / "errors").glob("*.json")}
    assert results & errors == set()
    assert results | errors == {"alpha", "beta", "gamma"}


def test_discard_tolerates_a_missing_file(tmp_path):
    """Called on every success for an error file that usually is not there."""
    run_batch._discard(tmp_path / "never-existed.json")


# ---------------------------------------------------------------------------
# Manifest, timings, features
# ---------------------------------------------------------------------------

def test_manifest_records_provenance_and_counts(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    manifest = json.loads((only_run_dir(tmp_path) / "manifest.json").read_text())

    assert manifest["counts"]["ok"] == 3
    assert manifest["drugs_total"] == 3
    assert "git" in manifest and "config" in manifest
    assert manifest["checksums_computed"] is False
    assert manifest["config"]["dimension_weights_sum"] == pytest.approx(1.0)


def test_manifest_never_contains_secret_values(tmp_path, drugs_file, monkeypatch):
    """Key *presence* is provenance; key *values* must never reach a file."""
    monkeypatch.setenv("NCBI_API_KEY", "super-secret-value")
    run(tmp_path, "--drugs", str(drugs_file))
    text = (only_run_dir(tmp_path) / "manifest.json").read_text()

    assert "super-secret-value" not in text
    assert json.loads(text)["config"]["env"]["NCBI_API_KEY"] is True


def test_timings_stream_one_line_per_stage(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    lines = (only_run_dir(tmp_path) / "timings.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]

    stages = [r["stage"] for r in records]
    assert stages.count("drug") == 3
    assert "agent_construction" in stages
    assert all("seconds" in r for r in records)


def test_failed_stage_is_still_timed(tmp_path, drugs_file):
    """A stage that runs for 90s and then throws is a timing worth keeping."""
    StubMaster.raise_on = {"beta"}
    run(tmp_path, "--drugs", str(drugs_file))
    records = [json.loads(line) for line
               in (only_run_dir(tmp_path) / "timings.jsonl").read_text().splitlines()]

    failed = [r for r in records if r["stage"] == "drug" and not r["ok"]]
    assert len(failed) == 1
    assert failed[0]["drug"] == "beta"
    assert "RuntimeError" in failed[0]["error"]


def test_features_are_harvested_per_candidate(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    path = only_run_dir(tmp_path) / "features.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]

    assert len(rows) == 3                      # one candidate per stubbed drug
    assert {r["drug"] for r in rows} == {"alpha", "beta", "gamma"}
    assert rows[0]["features"]["molecular_score"] == pytest.approx(0.2)
    assert rows[0]["run_id"] == only_run_dir(tmp_path).name


def test_result_carries_run_id_and_provenance(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    run_dir = only_run_dir(tmp_path)
    payload = json.loads((run_dir / "results" / "alpha.json").read_text())

    assert payload["run_id"] == run_dir.name
    assert payload["provenance"]["run_id"] == run_dir.name
    assert "git" in payload["provenance"]
    assert "http_stats_delta" in payload


# ---------------------------------------------------------------------------
# Options and selection
# ---------------------------------------------------------------------------

def test_limit_truncates_the_list(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file), "--limit", "2")
    assert StubMaster.calls == ["alpha", "beta"]


def test_limit_does_not_shrink_the_recorded_list(tmp_path, drugs_file):
    """drugs.txt is the run's canonical input, not this invocation's working set.

    Recording the truncated list would silently drop the deferred drugs: a
    resume without --limit would never see them again.
    """
    run(tmp_path, "--drugs", str(drugs_file), "--limit", "2")
    run_dir = only_run_dir(tmp_path)
    assert run_batch.read_drug_list(run_dir / "drugs.txt") == ["alpha", "beta", "gamma"]

    StubMaster.calls = []
    run(tmp_path, "--run-id", run_dir.name)
    assert StubMaster.calls == ["gamma"]


def test_shuffle_does_not_reorder_the_recorded_list(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file), "--shuffle", "--seed", "3")
    run_dir = only_run_dir(tmp_path)
    assert run_batch.read_drug_list(run_dir / "drugs.txt") == ["alpha", "beta", "gamma"]


def test_new_drugs_extend_an_existing_run(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file))
    run_dir = only_run_dir(tmp_path)

    StubMaster.calls = []
    run(tmp_path, "--run-id", run_dir.name, "--drug", "delta")
    assert StubMaster.calls == ["delta"]
    assert run_batch.read_drug_list(run_dir / "drugs.txt") == [
        "alpha", "beta", "gamma", "delta"
    ]


def test_manifest_records_the_selection(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file), "--limit", "2", "--shuffle", "--seed", "5")
    selection = json.loads(
        (only_run_dir(tmp_path) / "manifest.json").read_text()
    )["selection"]

    assert selection == {"drugs_recorded": 3, "drugs_selected": 2,
                         "limit": 2, "shuffle": True, "seed": 5}


def test_shuffle_is_seeded_and_reproducible(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file), "--shuffle", "--seed", "7")
    first = list(StubMaster.calls)

    StubMaster.calls = []
    run(tmp_path / "second", "--drugs", str(drugs_file), "--shuffle", "--seed", "7")
    assert StubMaster.calls == first


def test_options_reach_the_pipeline(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file), "--max-candidates", "9",
        "--max-qvalue", "0.01", "--population", "elderly")
    payload = json.loads((only_run_dir(tmp_path) / "results" / "alpha.json").read_text())
    seen = payload["options_seen"]

    assert seen["max_candidates"] == 9
    assert seen["max_qvalue"] == pytest.approx(0.01)
    assert seen["population"] == "elderly"


def test_unset_options_are_not_forwarded(tmp_path, drugs_file):
    """The pipeline's own defaults stay the single source of truth."""
    run(tmp_path, "--drugs", str(drugs_file))
    seen = json.loads(
        (only_run_dir(tmp_path) / "results" / "alpha.json").read_text()
    )["options_seen"]

    assert "max_qvalue" not in seen
    assert "max_candidates" not in seen
    assert "min_bridging_genes" not in seen
    assert "baseline_shortcircuit" not in seen


def test_baseline_shortcircuit_is_off_unless_asked(tmp_path, drugs_file):
    """It awards a fixed 0.95 from an 11-entry table; evaluation runs must not use it."""
    run(tmp_path, "--drugs", str(drugs_file))
    seen = json.loads(
        (only_run_dir(tmp_path) / "results" / "alpha.json").read_text()
    )["options_seen"]
    assert not seen.get("baseline_shortcircuit", False)


def test_precache_only_evaluates_no_candidates(tmp_path, drugs_file):
    """Phase 1 warms the expensive cold path without paying for Phase 2."""
    run(tmp_path, "--drugs", str(drugs_file), "--precache-only")
    run_dir = only_run_dir(tmp_path)
    seen = json.loads((run_dir / "results" / "alpha.json").read_text())["options_seen"]

    assert seen["max_candidates"] == 0
    assert json.loads((run_dir / "manifest.json").read_text())["precache_only"] is True


def test_evaluate_all_overrides_the_cap(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file), "--evaluate-all", "--max-candidates", "3")
    seen = json.loads(
        (only_run_dir(tmp_path) / "results" / "alpha.json").read_text()
    )["options_seen"]
    assert seen["evaluate_all"] is True
    assert "max_candidates" not in seen


def test_drug_flag_combines_with_file(tmp_path, drugs_file):
    run(tmp_path, "--drugs", str(drugs_file), "--drug", "delta")
    assert StubMaster.calls == ["alpha", "beta", "gamma", "delta"]


def test_no_input_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path)


def test_missing_drug_file_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        run(tmp_path, "--drugs", str(tmp_path / "nope.txt"))
