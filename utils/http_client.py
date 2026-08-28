"""
Single HTTP entry point for every external biomedical API.

Before this module, `utils/cache_manager.py` and `utils/api_limiter.py` both
existed, both worked, and neither was called by any agent -- every connector
went straight to `requests.get`. This module wraps them so that one import
swap per call site buys caching, rate limiting and retry at once.

Usage (the only two functions call sites need):

    from utils.http_client import get, post

    response = get('chembl', url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

`response` is a `CachedResponse`, which carries the small slice of the
`requests.Response` interface the connectors actually use -- `.status_code`,
`.text`, `.json()`, `.headers`, `.raise_for_status()` -- so downstream parsing
code is untouched.

Design notes worth keeping in mind when editing:

* **Text bodies are cached, not parsed JSON.** `literature_agent` parses
  PubMed's XML off `.text`; a JSON-only cache would silently break it.
* **Only 2xx responses are cached.** Caching a 500 would pin a transient
  outage into the run for the next 30 days.
* **API keys never enter the cache key or the cache file.** Only an allowlist
  of request headers is hashed, and secrets are not on it.
* Per-API hit/miss counters back the paper's API-budget claim, and are what
  the "second run makes zero network calls" check reads.
"""

import hashlib
import json
import logging
import threading
from collections import defaultdict
from typing import Any, Dict, Optional

import requests

from utils.api_limiter import RATE_LIMITERS, rate_limited_request
from utils.cache_manager import get_cached, set_cached

logger = logging.getLogger(__name__)

# Request headers that legitimately change the response and so belong in the
# cache key. Everything else -- crucially Authorization, X-Api-Key, api_key --
# is excluded, so rotating a key does not invalidate the cache and no secret
# is ever written to disk.
_KEY_HEADERS = ("accept", "content-type")

# Query/body parameters that carry secrets. Excluded from the cache key for
# the same reason; NCBI passes its key as a query param rather than a header.
_SECRET_PARAMS = frozenset({"api_key", "apikey", "key", "token", "email", "tool"})

_stats_lock = threading.Lock()
_stats: Dict[str, Dict[str, int]] = defaultdict(
    lambda: {"hits": 0, "misses": 0, "network_calls": 0, "errors": 0, "uncacheable": 0}
)


class CachedResponse:
    """The subset of `requests.Response` the connectors actually touch."""

    def __init__(
        self,
        status_code: int,
        text: str,
        headers: Optional[Dict[str, str]] = None,
        from_cache: bool = False,
    ):
        self.status_code = status_code
        self.text = text
        self.headers = headers or {}
        self.from_cache = from_cache

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self):
        """Mirror requests' behaviour, including the `.response` attribute.

        `rate_limited_request` inspects `e.response.status_code` to decide
        whether to back off, so the raised error must carry a response object.
        """
        if 400 <= self.status_code < 600:
            raise requests.exceptions.HTTPError(
                f"HTTP {self.status_code} for cached/live request", response=self
            )

    def __repr__(self) -> str:
        src = "cache" if self.from_cache else "network"
        return f"<CachedResponse [{self.status_code}] from {src}>"


def _stable(value: Any) -> Any:
    """Recursively sort dict keys so equivalent payloads hash identically."""
    if isinstance(value, dict):
        return {k: _stable(value[k]) for k in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_stable(v) for v in value]
    return value


def _cache_key(
    method: str,
    url: str,
    params: Optional[Dict],
    json_body: Optional[Dict],
    headers: Optional[Dict],
) -> str:
    """Stable hash over everything that can change the response body."""
    safe_params = None
    if params:
        safe_params = {k: v for k, v in params.items() if k.lower() not in _SECRET_PARAMS}

    safe_headers = None
    if headers:
        safe_headers = {
            k.lower(): v for k, v in headers.items() if k.lower() in _KEY_HEADERS
        }

    payload = {
        "method": method.upper(),
        "url": url,
        "params": _stable(safe_params),
        "json": _stable(json_body),
        "headers": _stable(safe_headers),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _record(api: str, field: str, n: int = 1):
    with _stats_lock:
        _stats[api][field] += n


def _request(
    method: str,
    api: str,
    url: str,
    *,
    use_cache: bool = True,
    max_retries: int = 3,
    **kwargs,
) -> CachedResponse:
    """Rate-limited, cached, retried HTTP request.

    Args:
        method: 'GET' or 'POST'.
        api: key into RATE_LIMITERS; also the cache namespace.
        url: full URL.
        use_cache: set False for endpoints whose responses must stay fresh.
        max_retries: passed through to the retry decorator.
        **kwargs: forwarded to requests (params, json, headers, timeout, ...).
    """
    if api not in RATE_LIMITERS:
        # Not fatal, but it means an unthrottled API slipped in unnoticed.
        logger.warning(
            f"No rate limiter configured for '{api}' -- add it to RATE_LIMITERS"
        )

    params = kwargs.get("params")
    json_body = kwargs.get("json")
    headers = kwargs.get("headers")

    key = _cache_key(method, url, params, json_body, headers)

    if use_cache:
        cached = get_cached(api, key)
        if cached is not None:
            _record(api, "hits")
            return CachedResponse(
                status_code=cached.get("status_code", 200),
                text=cached.get("text", ""),
                headers=cached.get("headers", {}),
                from_cache=True,
            )
        _record(api, "misses")

    @rate_limited_request(api, max_retries=max_retries)
    def _do() -> requests.Response:
        _record(api, "network_calls")
        response = requests.request(method, url, **kwargs)
        # Raise inside the decorated function so 429/5xx trigger its backoff.
        # 4xx other than 429 propagate immediately, which is what we want.
        if response.status_code == 429 or 500 <= response.status_code < 600:
            response.raise_for_status()
        return response

    try:
        raw = _do()
    except Exception:
        _record(api, "errors")
        raise

    result = CachedResponse(
        status_code=raw.status_code,
        text=raw.text,
        headers=dict(raw.headers),
        from_cache=False,
    )

    if use_cache:
        if result.ok:
            set_cached(
                api,
                key,
                {
                    "status_code": result.status_code,
                    "text": result.text,
                    # Only headers that matter downstream; response headers can
                    # carry rate-limit state that is meaningless once replayed.
                    "headers": {
                        k: v
                        for k, v in result.headers.items()
                        if k.lower() in ("content-type", "content-encoding")
                    },
                },
            )
        else:
            _record(api, "uncacheable")

    return result


def get(api: str, url: str, **kwargs) -> CachedResponse:
    """Rate-limited, cached GET. Drop-in for `requests.get`."""
    return _request("GET", api, url, **kwargs)


def post(api: str, url: str, **kwargs) -> CachedResponse:
    """Rate-limited, cached POST. Drop-in for `requests.post`.

    POSTs are cached because PatentsView's v1 API takes its query as a JSON
    body; the body is part of the cache key, so this stays correct.
    """
    return _request("POST", api, url, **kwargs)


def get_http_stats() -> Dict[str, Dict[str, int]]:
    """Per-API cache hit/miss and network-call counters."""
    with _stats_lock:
        return {api: dict(counters) for api, counters in _stats.items()}


def reset_http_stats():
    """Zero the counters (used by tests and between batch runs)."""
    with _stats_lock:
        _stats.clear()


def log_http_stats():
    """Emit a one-line-per-API summary; called at the end of a run."""
    stats = get_http_stats()
    if not stats:
        logger.info("HTTP: no external calls made")
        return
    for api, c in sorted(stats.items()):
        total = c["hits"] + c["misses"]
        rate = (c["hits"] / total * 100) if total else 0.0
        logger.info(
            f"HTTP {api}: {c['hits']} hits / {c['misses']} misses "
            f"({rate:.0f}% cached), {c['network_calls']} network calls, "
            f"{c['errors']} errors"
        )
