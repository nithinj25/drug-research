"""
Tests for the PatentsView v1 migration.

The property that matters is not "does the search return patents" -- it is that
a failed or impossible search is never mistaken for a clean one. Stage 2 passed
100% of candidates for the entire life of the project because a dead endpoint
returned [] and [] read as freedom-to-operate.
"""
import json

import pytest
import requests

from agents.patent_agent import USPTOConnector
from utils import http_client


class FakeResponse:
    def __init__(self, status_code=200, payload=None):
        self.status_code = status_code
        self.text = json.dumps(payload if payload is not None else {})
        self.headers = {"Content-Type": "application/json"}

    def raise_for_status(self):
        if 400 <= self.status_code < 600:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}", response=self)


@pytest.fixture
def spy(monkeypatch):
    calls = []
    queue = []

    def fake_request(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        if queue:
            return queue.pop(0)
        return FakeResponse(payload={"error": False, "patents": []})

    monkeypatch.setattr(http_client.requests, "request", fake_request)
    return {"calls": calls, "queue": queue}


def test_without_a_key_search_is_skipped_not_passed(monkeypatch, spy):
    """No key must mean 'we could not look', never 'nothing found'."""
    monkeypatch.delenv("PATENTSVIEW_API_KEY", raising=False)
    connector = USPTOConnector()

    assert connector.search("aspirin") == []
    assert connector.last_search_ok is False
    assert spy["calls"] == [], "should not attempt a request without a key"


def test_successful_search_sets_last_search_ok(monkeypatch, spy):
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    spy["queue"].append(FakeResponse(payload={
        "error": False,
        "patents": [{
            "patent_id": "10000000",
            "patent_title": "Aspirin formulation",
            "patent_abstract": "An improved formulation.",
            "patent_date": "2020-01-07",
            "assignees": [{"assignee_organization": "Example Pharma"}],
            "inventors": [{"inventor_name_first": "Ada", "inventor_name_last": "Lovelace"}],
            "cpc_current": [{"cpc_subclass_id": "A61K"}],
        }],
    }))

    results = USPTOConnector().search("aspirin", limit=1)

    assert len(results) == 1
    record = results[0]
    # Downstream reads patent_number; v1 supplies patent_id.
    assert record["patent_number"] == "10000000"
    assert record["assignee_organization"] == "Example Pharma"
    assert record["inventors"] == ["Lovelace, Ada"]
    assert record["ipc_classes"] == ["A61K"]


def test_http_failure_reports_not_ok(monkeypatch, spy):
    """A sustained 5xx must exhaust retries and report not-ok.

    Queue one response per attempt: a single 500 followed by a success is a
    *recovered* search, not a failed one, and should report ok.
    """
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    for _ in range(3):
        spy["queue"].append(FakeResponse(status_code=500))

    connector = USPTOConnector()
    assert connector.search("aspirin") == []
    assert connector.last_search_ok is False


def test_transient_500_that_recovers_is_a_clean_search(monkeypatch, spy):
    """The complement: retry succeeded, so the result is trustworthy."""
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    spy["queue"].append(FakeResponse(status_code=500))
    spy["queue"].append(FakeResponse(payload={"error": False, "patents": []}))

    connector = USPTOConnector()
    assert connector.search("aspirin") == []
    assert connector.last_search_ok is True


def test_api_level_error_flag_reports_not_ok(monkeypatch, spy):
    """A 200 carrying {"error": true} is still a failed search."""
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    spy["queue"].append(FakeResponse(payload={"error": True, "patents": []}))

    connector = USPTOConnector()
    assert connector.search("aspirin") == []
    assert connector.last_search_ok is False


def test_request_uses_post_with_key_header(monkeypatch, spy):
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    USPTOConnector().search("aspirin", limit=1)

    assert len(spy["calls"]) == 1
    call = spy["calls"][0]
    assert call["method"] == "POST"
    assert call["headers"]["X-Api-Key"] == "test-key"
    assert "search.patentsview.org/api/v1/patent" in call["url"]


def test_query_is_restricted_to_cpc_a61k(monkeypatch, spy):
    """Without the CPC filter the result volume is unusable."""
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    USPTOConnector().search("aspirin", limit=1)

    body = spy["calls"][0]["json"]
    assert json.dumps(body["q"]).count("A61K") == 1
    assert "patent_id" in body["f"]


def test_empty_result_with_working_api_is_a_clean_search(monkeypatch, spy):
    """Distinguishing this from the failure cases above is the whole point."""
    monkeypatch.setenv("PATENTSVIEW_API_KEY", "test-key")
    spy["queue"].append(FakeResponse(payload={"error": False, "patents": []}))

    connector = USPTOConnector()
    assert connector.search("obscure-molecule") == []
    assert connector.last_search_ok is True
