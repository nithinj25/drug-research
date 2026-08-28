"""
"Not found in ChEMBL" must mean ChEMBL said so.

Run 20260818-propranolol-test hit a full ChEMBL outage: three HTTP 500s, then
an EBI error page even on /status. The profiler reported

    WARNING  Drug 'propranolol' not found in ChEMBL

which is a claim about propranolol that no completed search supports, and the
batch runner filed the empty result under results/ as `ok`. Because resume
skips anything with a result file, a transient outage would have removed
propranolol from the batch permanently.

Same shape as the patent connectors' `last_search_ok` (see
test_gates_and_evidence.py): a search that did not complete must not read as a
search that found nothing.
"""
import pytest
import requests

from agents.drug_profiler_agent import DrugProfile, DrugProfilerAgent


class _Response:
    """Minimal stand-in for the http_client response the profiler uses."""

    def __init__(self, payload=None, status=200):
        self._payload = payload if payload is not None else {}
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")

    def json(self):
        return self._payload


@pytest.fixture
def agent(monkeypatch):
    return DrugProfilerAgent()


def _patch_http(monkeypatch, responder):
    monkeypatch.setattr(
        "agents.drug_profiler_agent.http_get",
        lambda *args, **kwargs: responder(),
    )


# ---------------------------------------------------------------------------
# The flag
# ---------------------------------------------------------------------------

def test_starts_not_ok(agent):
    """A profiler that has never searched must not look authoritative."""
    assert agent.last_search_ok is False


def test_server_error_leaves_search_not_ok(agent, monkeypatch):
    """The exact failure from the propranolol run."""
    _patch_http(monkeypatch, lambda: _Response(status=500))

    chembl_id, synonyms = agent._search_drug("propranolol")

    assert chembl_id is None
    assert agent.last_search_ok is False


def test_empty_result_is_a_completed_search(agent, monkeypatch):
    """ChEMBL answering "no molecules" is a real answer, and stays one."""
    _patch_http(monkeypatch, lambda: _Response({"molecules": []}))

    chembl_id, synonyms = agent._search_drug("notadrug")

    assert chembl_id is None
    assert agent.last_search_ok is True


def test_successful_search_sets_ok(agent, monkeypatch):
    _patch_http(monkeypatch, lambda: _Response({
        "molecules": [{"molecule_chembl_id": "CHEMBL25", "pref_name": "ASPIRIN"}]
    }))

    chembl_id, _ = agent._search_drug("aspirin")

    assert chembl_id == "CHEMBL25"
    assert agent.last_search_ok is True


def test_flag_resets_between_searches(agent, monkeypatch):
    """A stale True from an earlier drug would re-create the original bug."""
    _patch_http(monkeypatch, lambda: _Response({
        "molecules": [{"molecule_chembl_id": "CHEMBL25"}]
    }))
    agent._search_drug("aspirin")
    assert agent.last_search_ok is True

    _patch_http(monkeypatch, lambda: _Response(status=500))
    agent._search_drug("propranolol")
    assert agent.last_search_ok is False


# ---------------------------------------------------------------------------
# What the profile says afterwards
# ---------------------------------------------------------------------------

def test_outage_profile_does_not_claim_not_found(agent, monkeypatch):
    _patch_http(monkeypatch, lambda: _Response(status=500))

    profile = agent.run("propranolol")

    assert profile.lookup_failed is True
    assert "not found" not in profile.error.lower()
    assert "unknown" in profile.error.lower()


def test_genuine_absence_still_says_not_found(agent, monkeypatch):
    _patch_http(monkeypatch, lambda: _Response({"molecules": []}))

    profile = agent.run("definitelynotadrug")

    assert profile.lookup_failed is False
    assert "not found in ChEMBL" in profile.error


def test_default_profile_is_not_a_failed_lookup():
    """`lookup_failed` defaults False, so only a real outage sets it."""
    assert DrugProfile(drug_name="x").lookup_failed is False


def test_lookup_failed_survives_serialization(agent, monkeypatch):
    """run_batch writes profiles to JSON; the flag has to reach the file."""
    _patch_http(monkeypatch, lambda: _Response(status=500))

    assert agent.run("propranolol").to_dict()["lookup_failed"] is True
