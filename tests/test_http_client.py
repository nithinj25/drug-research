"""
Tests for utils/http_client.py.

The properties worth guarding here are the ones whose failure would be silent:
a cache that never hits still works, just slowly and expensively; a cache that
stores XML as JSON breaks PubMed parsing on the *second* run only; and a cache
that writes API keys to disk is a problem nobody notices until the cache is
shared as a reproducibility artifact.
"""
import json

import pytest
import requests

from utils import http_client
from utils.http_client import get, post, get_http_stats, reset_http_stats


class FakeResponse:
    """Stand-in for requests.Response with the attributes the shim reads."""

    def __init__(self, status_code=200, text="{}", headers=None):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {"Content-Type": "application/json"}

    def raise_for_status(self):
        if 400 <= self.status_code < 600:
            raise requests.exceptions.HTTPError(
                f"HTTP {self.status_code}", response=self
            )


@pytest.fixture(autouse=True)
def _reset_stats():
    reset_http_stats()
    yield
    reset_http_stats()


@pytest.fixture
def spy(monkeypatch):
    """Replace requests.request and record every call that reaches the network."""
    calls = []
    queue = []

    def fake_request(method, url, **kwargs):
        calls.append({"method": method, "url": url, **kwargs})
        if queue:
            return queue.pop(0)
        return FakeResponse(text=json.dumps({"ok": True, "n": len(calls)}))

    monkeypatch.setattr(http_client.requests, "request", fake_request)
    return {"calls": calls, "queue": queue}


def test_second_identical_call_makes_no_request(spy):
    """The whole point of the shim: replay instead of re-fetching."""
    first = get("chembl", "https://example.org/molecule", params={"q": "aspirin"})
    second = get("chembl", "https://example.org/molecule", params={"q": "aspirin"})

    assert len(spy["calls"]) == 1
    assert first.json() == second.json()
    assert second.from_cache is True

    stats = get_http_stats()["chembl"]
    assert stats["misses"] == 1
    assert stats["hits"] == 1
    assert stats["network_calls"] == 1


def test_different_params_are_different_cache_entries(spy):
    get("chembl", "https://example.org/molecule", params={"q": "aspirin"})
    get("chembl", "https://example.org/molecule", params={"q": "metformin"})
    assert len(spy["calls"]) == 2


def test_param_order_does_not_change_the_key(spy):
    get("chembl", "https://example.org/m", params={"a": "1", "b": "2"})
    get("chembl", "https://example.org/m", params={"b": "2", "a": "1"})
    assert len(spy["calls"]) == 1


def test_xml_text_round_trips(spy):
    """PubMed is parsed off .text; a JSON-only cache would break on replay."""
    xml = "<PubmedArticleSet><PubmedArticle><PMID>123</PMID></PubmedArticle></PubmedArticleSet>"
    spy["queue"].append(FakeResponse(text=xml, headers={"Content-Type": "text/xml"}))

    live = get("pubmed", "https://example.org/efetch.fcgi", params={"id": "123"})
    replayed = get("pubmed", "https://example.org/efetch.fcgi", params={"id": "123"})

    assert live.text == xml
    assert replayed.text == xml
    assert replayed.from_cache is True


def test_non_2xx_is_not_cached(spy):
    """Caching a 404 would pin a transient failure in for the TTL."""
    spy["queue"].append(FakeResponse(status_code=404, text="not found"))

    first = get("chembl", "https://example.org/missing")
    assert first.status_code == 404

    second = get("chembl", "https://example.org/missing")
    # Second call had to go back to the network, so the 404 was not stored.
    assert len(spy["calls"]) == 2
    assert second.status_code == 200


def test_429_is_retried_then_succeeds(spy):
    spy["queue"].append(FakeResponse(status_code=429, text="slow down"))
    spy["queue"].append(FakeResponse(text=json.dumps({"ok": True})))

    response = get("chembl", "https://example.org/retry", max_retries=3)

    assert response.status_code == 200
    assert len(spy["calls"]) == 2


def test_api_keys_never_reach_the_cache_key_or_file(spy, tmp_path):
    """Secrets must not be hashed into keys nor written to disk.

    NCBI passes its key as a query parameter, so the same request with two
    different keys must resolve to one cache entry -- and neither key may
    appear anywhere in the cache directory.
    """
    get("pubmed", "https://example.org/esearch.fcgi",
        params={"term": "aspirin", "api_key": "SECRET-ONE"},
        headers={"X-Api-Key": "SECRET-TWO"})
    get("pubmed", "https://example.org/esearch.fcgi",
        params={"term": "aspirin", "api_key": "DIFFERENT-KEY"},
        headers={"X-Api-Key": "ALSO-DIFFERENT"})

    # Same logical request => one network call despite different keys.
    assert len(spy["calls"]) == 1

    cache_root = http_client.get_cached.__globals__["resolve_cache_dir"]()
    written = "\n".join(
        p.read_text(encoding="utf-8") for p in cache_root.rglob("*.json")
    )
    for secret in ("SECRET-ONE", "SECRET-TWO", "DIFFERENT-KEY", "ALSO-DIFFERENT"):
        assert secret not in written


def test_post_body_is_part_of_the_key(spy):
    """PatentsView and Open Targets send their query in a JSON body."""
    post("open_targets", "https://example.org/graphql", json={"query": "{a}"})
    post("open_targets", "https://example.org/graphql", json={"query": "{a}"})
    post("open_targets", "https://example.org/graphql", json={"query": "{b}"})
    assert len(spy["calls"]) == 2


def test_use_cache_false_always_hits_the_network(spy):
    get("chembl", "https://example.org/fresh", use_cache=False)
    get("chembl", "https://example.org/fresh", use_cache=False)
    assert len(spy["calls"]) == 2


def test_raise_for_status_carries_the_response(spy):
    """rate_limited_request inspects e.response.status_code to back off."""
    spy["queue"].append(FakeResponse(status_code=404, text="nope"))
    response = get("chembl", "https://example.org/missing")

    with pytest.raises(requests.exceptions.HTTPError) as excinfo:
        response.raise_for_status()
    assert excinfo.value.response.status_code == 404
