"""
Single entry point for LLM access.

Replaces eleven near-identical `try ChatGroq / except ChatOpenAI` blocks
scattered across five agents. Each of those blocks picked a provider, hardcoded
a model and a temperature, and swallowed its own failures -- so provider
choice, sampling temperature and failure behaviour were all decided in eleven
places that had quietly drifted apart.

Three things live here now:

1. **Provider choice and model/temperature**, in `LLM_PURPOSES` below.
2. **Caching.** Keyed on (provider, model, temperature, prompt). This is the
   reproducibility artifact: temperature 0 is *not* determinism on a hosted
   model, so the defensible claim is "LLM outputs are cached and replayed",
   and the cache ships with the paper.
3. **Rate and token budget.** Groq's free tier is limited by tokens-per-minute
   as well as requests-per-minute -- a 30-RPM limiter does not save you when
   each call carries 6k tokens of abstracts.

The langchain import is deliberately *inside* `_build_client`. At module scope
it costs minutes on a network filesystem and made the offline test suite
impossible to collect, for a dependency most tests never touch.

Usage:

    from utils.llm_client import get_llm

    self.llm = get_llm('clinical_ner')      # None if no provider configured
    ...
    if self.llm:
        response = self.llm.invoke(prompt)  # str or [HumanMessage(...)]
        text = response.content
"""

import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

from utils.api_limiter import RATE_LIMITERS
from utils.cache_manager import get_cached, set_cached

logger = logging.getLogger(__name__)

# Every LLM call site in the codebase, with its model and temperature.
#
# NOTE: temperature is 0.0 everywhere. Three sites previously used 0.3-0.5
# (the summarisers and the FTO analyst). Sampling was buying nothing except
# unreproducible output and a cache that could never hit, which is the
# opposite of what a paper needs.
# Groq retired `llama-3.1-8b-instant`, the previous default, some time between
# 2026-08-16 and 2026-08-18. `resolve_groq_model` below now checks this name
# against the live catalog on every run, so the next retirement degrades to a
# logged substitution instead of a silently LLM-less batch.
_DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
_DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# `max_tokens` is set only on the purposes that emit a JSON *array* whose length
# tracks the input. Two AE extractions in run 20260818-aspirin-sildenafil were
# cut off mid-array at ~6.2KB by the provider default; `extract_json_objects`
# correctly refused the fragment, so the abstract fell through to the lexicon
# and its adverse events were never counted. Truncation is silent at the API
# level -- the reply just stops -- so the only defence is asking for enough room.
# The summarisers are left at the default: their output is bounded by the
# prompt, not by how many findings the source happens to contain.
_EXTRACTION_MAX_TOKENS = int(os.getenv("LLM_EXTRACTION_MAX_TOKENS", "4096"))

LLM_PURPOSES: Dict[str, Dict[str, Any]] = {
    "reasoning_explanation": {"temperature": 0.0},
    "reasoning_synthesis": {"temperature": 0.0},
    "literature_ner": {"temperature": 0.0, "max_tokens": _EXTRACTION_MAX_TOKENS},
    "literature_summary": {"temperature": 0.0},
    "patent_claim_classification": {"temperature": 0.0},
    "patent_fto_analysis": {"temperature": 0.0},
    "clinical_ner": {"temperature": 0.0, "max_tokens": _EXTRACTION_MAX_TOKENS},
    "clinical_trial_summary": {"temperature": 0.0},
    "safety_ae_extraction": {"temperature": 0.0, "max_tokens": _EXTRACTION_MAX_TOKENS},
    "safety_pkpd_extraction": {"temperature": 0.0, "max_tokens": _EXTRACTION_MAX_TOKENS},
    "safety_assessment": {"temperature": 0.0},
}


def estimate_tokens(text: str) -> int:
    """Rough token count. Deliberately crude -- it only has to be conservative.

    ~4 characters per token is the usual English approximation; being wrong by
    20% costs a little throughput, never a 429.
    """
    return max(1, len(text) // 4)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Trim a payload to fit the budget, marking where it was cut."""
    limit = max_tokens * 4
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated to fit token budget]"


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(content: str) -> Optional[Any]:
    """Return the first complete JSON value in an LLM reply, or None.

    Instructing a model to "return only JSON" does not make it do so. Three
    call sites each hand-rolled their own extraction and each failed on a
    different real reply:

    * `re.search(r'\\[.*\\]', ...)` is greedy, so a reply of ``[] ... [see
      label]`` matched from the first bracket to the *last* one and
      `json.loads` raised ``Extra data: line 2 column 1 (char 3)``. That is
      what killed all 20 AE extractions in run 20260816-drugs5-evalall.
    * bare `json.loads(content)` dies on any prose preamble.
    * fence-stripping by `split("```json")` dies when the fence is absent.

    Decoding with `raw_decode` from each candidate opener instead means
    trailing commentary is ignored rather than fatal: the value ends where
    JSON says it ends, not where the last bracket happens to sit.

    Returns whatever JSON value came first -- object or array. Note that a
    reply truncated mid-array yields the first *element* that completed, so
    most callers want `extract_json_objects` below rather than this.
    """
    if not content:
        return None

    text = content.strip()
    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    decoder = json.JSONDecoder()
    for idx, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text, idx)
        except ValueError:
            continue  # a bracket in prose, not the payload
        return value
    return None


def extract_json_objects(content: str) -> Optional[List[Dict[str, Any]]]:
    """The array-of-objects every prompt in this repo asks for, or None.

    None means "the reply was not the requested array" -- no JSON at all, a
    truncated one, or a bare `{...}`. It is deliberately distinct from `[]`,
    which means the model looked and found nothing. Callers fall back to their
    lexicon/regex extractor on None and trust `[]`, so collapsing the two turns
    "the reply was cut off at the token limit" into "this abstract reports no
    adverse events" -- silently, and in the direction that makes a drug look
    safer than the evidence says.

    Scalars inside the array are dropped rather than fatal, but an array with
    no objects at all is None: `"the half-life is 4 hours [1]"` parses as the
    perfectly valid JSON `[1]`, and a citation marker is not a payload.
    """
    value = extract_json(content)
    if not isinstance(value, list):
        return None
    objects = [item for item in value if isinstance(item, dict)]
    if not objects and value:
        return None
    return objects


class _TokenBudget:
    """Rolling tokens-per-minute window.

    Groq's free tier enforces TPM independently of RPM. Without this, a run
    that respects 30 requests/minute still dies partway through because each
    request carried several thousand tokens of abstracts.
    """

    def __init__(self, tokens_per_minute: int):
        self.tokens_per_minute = tokens_per_minute
        self._window: deque = deque()  # (timestamp, tokens)
        self._lock = threading.Lock()

    def consume(self, tokens: int):
        if self.tokens_per_minute <= 0:
            return
        with self._lock:
            while True:
                now = time.time()
                while self._window and now - self._window[0][0] > 60.0:
                    self._window.popleft()

                used = sum(t for _, t in self._window)
                if used + tokens <= self.tokens_per_minute or not self._window:
                    self._window.append((now, tokens))
                    return

                sleep_for = 60.0 - (now - self._window[0][0]) + 0.1
                logger.warning(
                    f"Token budget reached ({used}/{self.tokens_per_minute} TPM); "
                    f"waiting {sleep_for:.1f}s"
                )
                time.sleep(max(sleep_for, 0.1))


_TOKEN_BUDGETS = {
    "groq": _TokenBudget(int(os.getenv("GROQ_TPM", "6000"))),
    "openai": _TokenBudget(int(os.getenv("OPENAI_TPM", "0"))),  # 0 = unlimited
}


# Failures no retry can fix: the model name is wrong, or the key cannot use it.
# Matched on message text rather than exception class because the class comes
# from whichever provider SDK langchain imported, and this module deliberately
# does not import either one at module scope.
_CONFIG_ERROR_MARKERS = (
    "does not exist or you do not have access",
    "model_not_found",
    "model not found",
    "invalid_api_key",
    "invalid api key",
    "authentication",
    "unauthorized",
)


def _is_config_error(exc: BaseException) -> bool:
    """True when the failure is configuration, not weather."""
    text = str(exc).lower()
    if any(marker in text for marker in _CONFIG_ERROR_MARKERS):
        return True
    return getattr(exc, "status_code", None) in (401, 403, 404)


class _LLMHealth:
    """Per-process tally of LLM call outcomes.

    Every agent catches its own LLM failures on purpose -- a lexicon result
    beats no result -- so from the outside a total provider outage is
    indistinguishable from a clean run. This counter is the only place that
    sees both sides, and the run summary reads it so the distinction reaches
    the operator.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self.live = 0
        self.cached = 0
        self.failed = 0
        self.errors: Dict[str, int] = {}
        self._config_error_logged = False

    def record_ok(self, cached: bool) -> None:
        with self._lock:
            if cached:
                self.cached += 1
            else:
                self.live += 1

    def record_failure(self, exc: BaseException, provider: str, model: str) -> None:
        label = f"{type(exc).__name__}: {exc}"
        with self._lock:
            self.failed += 1
            self.errors[label[:200]] = self.errors.get(label[:200], 0) + 1
            shout = _is_config_error(exc) and not self._config_error_logged
            if shout:
                self._config_error_logged = True
        if shout:
            # Once per process, at ERROR. Repeating it 373 times buries it.
            logger.error(
                f"LLM provider rejected every request as a configuration problem "
                f"({provider}/{model}): {exc}. All LLM steps will fall back to "
                f"lexicon/regex extraction for the rest of this run."
            )

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            total = self.live + self.cached + self.failed
            return {
                "calls": total,
                "live": self.live,
                "cached": self.cached,
                "failed": self.failed,
                "failure_rate": round(self.failed / total, 3) if total else 0.0,
                "errors": dict(sorted(self.errors.items(),
                                      key=lambda kv: -kv[1])[:5]),
            }


LLM_HEALTH = _LLMHealth()


def llm_health() -> Dict[str, Any]:
    """LLM call outcomes so far this process, for run summaries and manifests."""
    return LLM_HEALTH.snapshot()


class _Response:
    """Matches the one attribute call sites read off a langchain response."""

    def __init__(self, content: str):
        self.content = content


class LLMGate:
    """Wraps a provider client with caching, rate limiting and a token budget."""

    def __init__(self, provider: str, model: str, temperature: float,
                 max_tokens: Optional[int] = None):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None
        self._lock = threading.Lock()

    def _build_client(self):
        """Import langchain and construct the client, once, on first use."""
        extra = {"max_tokens": self.max_tokens} if self.max_tokens else {}
        if self.provider == "groq":
            from langchain_groq import ChatGroq

            return ChatGroq(
                model=self.model,
                temperature=self.temperature,
                groq_api_key=os.getenv("GROQ_API_KEY"),
                **extra,
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.model,
            temperature=self.temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
            **extra,
        )

    def _client_or_build(self):
        with self._lock:
            if self._client is None:
                self._client = self._build_client()
            return self._client

    @staticmethod
    def _as_text(prompt: Any) -> str:
        """Normalise a bare string or a list of langchain messages to text."""
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, (list, tuple)):
            parts = []
            for item in prompt:
                content = getattr(item, "content", None)
                parts.append(content if content is not None else str(item))
            return "\n".join(parts)
        return str(prompt)

    def _cache_key(self, text: str) -> str:
        blob = f"{self.provider}|{self.model}|{self.temperature}|{text}"
        if self.max_tokens:
            # Appended only when set. A cap is part of what produced the reply --
            # replaying a truncated answer for a request that now allows more
            # room would re-serve the bug this parameter exists to fix -- but
            # unconditionally adding the field would orphan every entry cached
            # before it existed.
            blob = f"{blob}|max_tokens={self.max_tokens}"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def invoke(self, prompt: Any, use_cache: bool = True) -> _Response:
        """Cached, rate-limited, budgeted LLM call.

        Accepts either a bare string or a list of langchain messages, so call
        sites need no change and no langchain import of their own.

        `use_cache=False` forces a live call and stores nothing. Only the
        preflight wants this: a cached health check answers "the provider
        worked the last time anyone asked", which is precisely the question it
        is not being asked. It also keeps the probe prompt out of the cache
        that ships as the reproducibility artifact.
        """
        text = self._as_text(prompt)
        key = self._cache_key(text)

        if use_cache:
            cached = get_cached("llm", key)
            if cached is not None and "content" in cached:
                LLM_HEALTH.record_ok(cached=True)
                return _Response(cached["content"])

        limiter = RATE_LIMITERS.get(self.provider)
        if limiter:
            limiter.wait()

        budget = _TOKEN_BUDGETS.get(self.provider)
        if budget:
            budget.consume(estimate_tokens(text))

        try:
            response = self._client_or_build().invoke(prompt)
        except Exception as exc:
            # Counted, then re-raised unchanged: the call sites' fallbacks are
            # the right behaviour, they just must not be the only record.
            LLM_HEALTH.record_failure(exc, self.provider, self.model)
            raise

        content = getattr(response, "content", str(response))
        LLM_HEALTH.record_ok(cached=False)

        if use_cache:
            set_cached(
                "llm",
                key,
                {
                    "provider": self.provider,
                    "model": self.model,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "content": content,
                },
            )
        return _Response(content)


# ---------------------------------------------------------------------------
# Model availability
# ---------------------------------------------------------------------------
#
# Hosted model catalogs are not stable, and this project has already been bitten
# by that. `llama-3.1-8b-instant` was the configured Groq model until Groq
# retired it, after which every call raised
#
#     The model `llama-3.1-8b-instant` does not exist or you do not have
#     access to it
#
# and every agent caught it and fell back to its lexicon, exactly as designed.
# Run 20260818-aspirin-sildenafil therefore finished, wrote 35 scored
# candidates, and reported "2 ok, 0 failed" -- while 373 LLM calls had failed
# and the whole LLM evidence layer was inert. Nothing in the output said so.
#
# Two defences, because either one alone still loses a run:
#
#   * resolve the model against the live catalog before work starts and
#     substitute an available one, rather than failing every call (below);
#   * count call outcomes so a degraded run cannot be mistaken for a clean one
#     (`LLM_HEALTH` further down).

_GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

# Ranked substitutes, used only when the configured model is not in the live
# catalog. Every entry is a general instruction-following chat model: the work
# is structured extraction from biomedical abstracts at temperature 0, so
# instruction-following and JSON discipline are what matter and nothing else
# does. Names that no longer exist are skipped rather than fatal -- this is a
# preference order, not a claim about what Groq currently serves.
#
# The 20b model leads the 120b deliberately: the free tier is throttled by
# tokens per minute (see `_TOKEN_BUDGETS`), so on this budget the larger model
# buys accuracy the rate limiter then takes back in wall-clock time. Checked
# against the AE prompt on 2026-08-18: both gpt-oss models returned a clean
# array in under 200 completion tokens; `qwen/qwen3.6-27b` spent 1163 emitting
# a `<think>` block into `content` before its (correct) answer, which
# `extract_json` recovers but the TPM budget pays for. The `groq/compound*`
# entries are last because they are agentic systems with built-in tool use
# rather than plain chat models.
_GROQ_MODEL_PREFERENCE = (
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b",
    "llama-3.3-70b-versatile",
    "groq/compound-mini",
    "groq/compound",
)

# Substrings marking a model that cannot do this job whatever its context
# window: embedding models, and safety classifiers that answer *about* content
# rather than extracting from it. `openai/gpt-oss-safeguard-20b` is why this
# filter still exists alongside the size check -- it has a 131k window and
# would otherwise look like a general chat model.
_GROQ_MODEL_EXCLUDE = ("guard", "embed", "whisper", "tts")

# Below this, a model cannot hold the prompts this repo sends: they carry
# several thousand tokens of abstracts. This is what rules out the 448-token
# whisper models, the 512-token prompt classifiers and the 4000-token orpheus
# speech models, without this file having to know what any of them are.
_MIN_CONTEXT_WINDOW = 8192

_model_lock = threading.Lock()
_resolved_groq_model: Optional[str] = None


def _fetch_groq_models(timeout: float = 10.0) -> Optional[List[Dict[str, Any]]]:
    """Models this API key can actually reach, or None if that is unknown.

    None is not an empty list. A metadata endpoint that times out is not
    evidence that the key has no models, and must not trigger a substitution --
    the same "failure is not a finding" distinction `extract_json_objects`
    draws above, for the same reason.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return None
    try:
        import requests

        response = requests.get(
            _GROQ_MODELS_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        logger.warning(
            f"could not list Groq models ({exc}); using the configured model unchecked"
        )
        return None

    models = [{"id": m["id"], "context_window": m.get("context_window") or 0}
              for m in payload.get("data", []) if m.get("id")]
    return models or None


def _usable_groq_models(models: List[Dict[str, Any]]) -> List[str]:
    """Ids that could plausibly do this repo's extraction work.

    Both filters are needed. Size alone lets `openai/gpt-oss-safeguard-20b`
    through; name alone lets `canopylabs/orpheus-*` through, a text-to-speech
    model whose name says nothing about speech.
    """
    usable = []
    for model in models:
        name = model["id"]
        if any(bad in name.lower() for bad in _GROQ_MODEL_EXCLUDE):
            continue
        window = model.get("context_window") or 0
        if window and window < _MIN_CONTEXT_WINDOW:
            continue
        usable.append(name)
    return usable


def _pick_groq_model(models: List[Dict[str, Any]], configured: str) -> Optional[str]:
    """Best usable stand-in for a configured model that the key cannot reach."""
    usable = _usable_groq_models(models)
    for preferred in _GROQ_MODEL_PREFERENCE:
        if preferred != configured and preferred in usable:
            return preferred
    # Nothing ranked survived, but an unranked chat model still beats no LLM.
    return usable[0] if usable else None


def resolve_groq_model(force: bool = False) -> str:
    """The Groq model to use, checked against the live catalog once per process.

    Substitution is logged at ERROR, not INFO: it changes which model produced
    the run's scientific output and it invalidates cache reuse from earlier
    runs. That belongs in the operator's face, not in a debug stream.
    """
    global _resolved_groq_model
    with _model_lock:
        if _resolved_groq_model is not None and not force:
            return _resolved_groq_model

        configured = _DEFAULT_GROQ_MODEL
        available = _fetch_groq_models()

        if available is None:
            # Catalog unreachable: proceed with what was asked for. A run that
            # would have worked must not be blocked by a metadata endpoint.
            _resolved_groq_model = configured
            return configured

        ids = [m["id"] for m in available]
        if configured in ids:
            _resolved_groq_model = configured
            return configured

        substitute = _pick_groq_model(available, configured)
        if substitute is None:
            logger.error(
                f"Groq model '{configured}' is not available to this API key, and "
                f"none of the {len(ids)} models it can reach are usable for text "
                f"extraction. Every LLM step will fail and fall back to its "
                f"lexicon. Reachable: {', '.join(sorted(ids))}"
            )
            _resolved_groq_model = configured
        else:
            logger.error(
                f"Groq model '{configured}' is not available to this API key — "
                f"substituting '{substitute}'. Set GROQ_MODEL to pick a different "
                f"one. Reachable: {', '.join(sorted(ids))}"
            )
            _resolved_groq_model = substitute

        return _resolved_groq_model


def _resolve_provider() -> Optional[Tuple[str, str]]:
    """Pick a provider from the environment. Returns (provider, model) or None.

    Groq first when USE_GROQ is set, matching the previous per-agent logic,
    then OpenAI. Returning None means no LLM is configured, and every call
    site already has a non-LLM fallback path for that case.
    """
    if os.getenv("USE_GROQ") and os.getenv("GROQ_API_KEY"):
        return "groq", resolve_groq_model()
    if os.getenv("OPENAI_API_KEY"):
        return "openai", _DEFAULT_OPENAI_MODEL
    return None


def get_llm(purpose: str) -> Optional[LLMGate]:
    """Return a gate for the named purpose, or None if no provider configured.

    Unknown purposes are allowed (temperature 0) but logged, so a typo shows up
    rather than silently inheriting someone else's sampling settings.
    """
    if purpose not in LLM_PURPOSES:
        logger.warning(f"Unregistered LLM purpose '{purpose}'; defaulting to temperature 0")

    resolved = _resolve_provider()
    if resolved is None:
        logger.info(f"No LLM provider configured for '{purpose}'; using rule-based fallback")
        return None

    provider, model = resolved
    settings = LLM_PURPOSES.get(purpose, {})
    temperature = settings.get("temperature", 0.0)
    max_tokens = settings.get("max_tokens")
    logger.info(f"LLM '{purpose}': {provider}/{model} @ temperature {temperature}")
    return LLMGate(provider, model, temperature, max_tokens)


_PREFLIGHT_PROMPT = 'Reply with exactly this JSON and nothing else: [{"ok": true}]'


def preflight_llm() -> Dict[str, Any]:
    """Prove the LLM is usable before a long run starts. Never raises.

    Catalog resolution proves the model *name* is real; only a live call proves
    this key may use it on this tier. One tiny request up front costs a second
    and would have saved the 43-minute aspirin run, which discovered the
    problem only in hindsight, in the log, after the results were written.

    Returns a dict for the manifest. `ok` false is not fatal -- the pipeline
    runs on lexicon fallbacks -- but it means the LLM evidence layer is absent,
    and the caller is expected to say so loudly.
    """
    gate = get_llm("literature_ner")
    if gate is None:
        return {"configured": False, "ok": False,
                "detail": "no LLM provider configured; rule-based fallbacks only"}

    info: Dict[str, Any] = {"configured": True, "provider": gate.provider,
                            "model": gate.model}
    try:
        reply = gate.invoke(_PREFLIGHT_PROMPT, use_cache=False)
    except Exception as exc:
        info.update(ok=False, detail=f"{type(exc).__name__}: {exc}")
        return info

    # A model that cannot return the array every prompt in this repo asks for
    # will fall back on every call, so it is worth knowing now rather than
    # inferring it later from a suspiciously lexicon-shaped result set.
    info["returns_json"] = extract_json_objects(reply.content) is not None
    info["ok"] = True
    return info
