"""
A retired model must not read as a working pipeline.

Groq removed `llama-3.1-8b-instant` between 2026-08-16 and 2026-08-18. The
configured model stayed, so every call raised

    The model `llama-3.1-8b-instant` does not exist or you do not have access
    to it

and every agent caught it and fell back to its lexicon, which is what those
fallbacks are for. The result: run 20260818-aspirin-sildenafil reported
"2 ok, 0 failed", wrote 35 scored candidates for aspirin, and gave no
indication anywhere in its output that 373 LLM calls had failed and the LLM
evidence layer had contributed nothing.

Same shape as `test_profiler_lookup_failure.py` and the `last_search_ok`
idiom: a step that did not run must not read as a step that ran and found
nothing. Two mechanisms are tested here --

* `resolve_groq_model`, which checks the live catalog and substitutes;
* `_LLMHealth`, which counts what the fallbacks swallow.
"""
import pytest

from utils import llm_client
from utils.llm_client import (
    _GROQ_MODEL_EXCLUDE,
    _LLMHealth,
    _is_config_error,
    _pick_groq_model,
    _usable_groq_models,
    preflight_llm,
    resolve_groq_model,
)


def model(name, context_window=131072):
    return {"id": name, "context_window": context_window}


# Groq's catalog exactly as returned on 2026-08-18: 13 models, and the one this
# project was configured to use absent from all of them.
LIVE_CATALOG = [
    model("allam-2-7b", 4096),
    model("canopylabs/orpheus-arabic-saudi", 4000),
    model("canopylabs/orpheus-v1-english", 4000),
    model("groq/compound"),
    model("groq/compound-mini"),
    model("meta-llama/llama-prompt-guard-2-22m", 512),
    model("meta-llama/llama-prompt-guard-2-86m", 512),
    model("openai/gpt-oss-120b"),
    model("openai/gpt-oss-20b"),
    model("openai/gpt-oss-safeguard-20b"),
    model("qwen/qwen3.6-27b"),
    model("whisper-large-v3", 448),
    model("whisper-large-v3-turbo", 448),
]

CATALOG_IDS = [m["id"] for m in LIVE_CATALOG]

RETIRED = "llama-3.1-8b-instant"


@pytest.fixture(autouse=True)
def _clear_resolution_cache():
    """The resolver memoises per process; tests must not inherit each other."""
    llm_client._resolved_groq_model = None
    yield
    llm_client._resolved_groq_model = None


def _catalog(monkeypatch, models):
    monkeypatch.setattr(llm_client, "_fetch_groq_models", lambda *a, **k: models)


def _configured(monkeypatch, name):
    monkeypatch.setattr(llm_client, "_DEFAULT_GROQ_MODEL", name)


# ---------------------------------------------------------------------------
# Choosing a substitute
# ---------------------------------------------------------------------------

def test_picks_the_top_ranked_available_model():
    assert _pick_groq_model(LIVE_CATALOG, RETIRED) == "openai/gpt-oss-20b"


def test_never_picks_the_model_that_is_missing():
    """The configured name may itself be ranked; returning it is a loop."""
    assert _pick_groq_model(LIVE_CATALOG + [model(RETIRED)], RETIRED) != RETIRED


def test_speech_models_are_excluded_by_size():
    """`orpheus` is text-to-speech and its name says nothing about speech.

    Its 4000-token window does, which is why the size filter carries this case
    rather than an ever-growing list of vendor names.
    """
    usable = _usable_groq_models(LIVE_CATALOG)

    assert not [m for m in usable if "orpheus" in m or "whisper" in m]


def test_classifiers_are_excluded_by_name():
    """`gpt-oss-safeguard-20b` has a 131k window and would pass the size filter."""
    usable = _usable_groq_models(LIVE_CATALOG)

    assert "openai/gpt-oss-safeguard-20b" not in usable
    assert not [m for m in usable if "prompt-guard" in m]


def test_the_real_catalog_yields_only_chat_models():
    assert set(_usable_groq_models(LIVE_CATALOG)) == {
        "groq/compound",
        "groq/compound-mini",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.6-27b",
    }


def test_unranked_chat_model_beats_no_llm_at_all():
    """A catalog of nothing familiar still yields a usable model."""
    assert _pick_groq_model([model("some-new-model-2027")], RETIRED) == "some-new-model-2027"


def test_no_usable_model_returns_none():
    assert _pick_groq_model(
        [model("whisper-large-v3", 448), model("nomic-embed-text")], RETIRED
    ) is None


def test_unknown_context_window_is_not_treated_as_too_small():
    """A catalog that omits the field must not filter everything out."""
    assert _pick_groq_model([{"id": "mystery-model"}], RETIRED) == "mystery-model"


@pytest.mark.parametrize("bad", _GROQ_MODEL_EXCLUDE)
def test_every_exclusion_marker_is_honoured(bad):
    catalog = [model(f"vendor/{bad}-model"), model("chatty-model")]

    assert _pick_groq_model(catalog, RETIRED) == "chatty-model"


# ---------------------------------------------------------------------------
# Resolving against the live catalog
# ---------------------------------------------------------------------------

def test_retired_model_is_substituted(monkeypatch):
    """The exact aspirin-run failure, caught before a single call is made."""
    _configured(monkeypatch, RETIRED)
    _catalog(monkeypatch, LIVE_CATALOG)

    assert resolve_groq_model() in CATALOG_IDS


def test_available_model_is_left_alone(monkeypatch):
    _configured(monkeypatch, "openai/gpt-oss-20b")
    _catalog(monkeypatch, LIVE_CATALOG)

    assert resolve_groq_model() == "openai/gpt-oss-20b"


def test_unreachable_catalog_does_not_trigger_substitution(monkeypatch):
    """A metadata endpoint that is down is not evidence the model is gone.

    Substituting here would silently switch models during a network blip --
    changing which model produced the output, for no reason.
    """
    _configured(monkeypatch, RETIRED)
    _catalog(monkeypatch, None)

    assert resolve_groq_model() == RETIRED


def test_substitution_is_logged_at_error(monkeypatch, caplog):
    """INFO would be missed; this changes what produced the science."""
    _configured(monkeypatch, RETIRED)
    _catalog(monkeypatch, LIVE_CATALOG)

    with caplog.at_level("ERROR", logger="utils.llm_client"):
        resolve_groq_model()

    assert any(RETIRED in r.message for r in caplog.records)


def test_resolution_is_cached(monkeypatch):
    """One catalog fetch per process, not one per agent construction."""
    calls = []

    def counting_fetch(*args, **kwargs):
        calls.append(1)
        return LIVE_CATALOG

    _configured(monkeypatch, RETIRED)
    monkeypatch.setattr(llm_client, "_fetch_groq_models", counting_fetch)

    first = resolve_groq_model()
    second = resolve_groq_model()

    assert first == second
    assert len(calls) == 1


def test_force_refetches(monkeypatch):
    _configured(monkeypatch, RETIRED)
    _catalog(monkeypatch, LIVE_CATALOG)
    resolve_groq_model()

    _catalog(monkeypatch, [model("qwen/qwen3.6-27b")])
    assert resolve_groq_model(force=True) == "qwen/qwen3.6-27b"


def test_provider_resolution_uses_the_checked_model(monkeypatch):
    """The substitution has to reach the client, not just the log line."""
    monkeypatch.setenv("USE_GROQ", "1")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _configured(monkeypatch, RETIRED)
    _catalog(monkeypatch, LIVE_CATALOG)

    provider, model = llm_client._resolve_provider()

    assert provider == "groq"
    assert model != RETIRED


# ---------------------------------------------------------------------------
# Telling configuration failures from weather
# ---------------------------------------------------------------------------

def test_the_actual_groq_message_is_a_config_error():
    exc = Exception(
        "Error code: 404 - {'error': {'message': \"The model "
        "`llama-3.1-8b-instant` does not exist or you do not have access to it.\", "
        "'type': 'invalid_request_error', 'code': 'model_not_found'}}"
    )
    assert _is_config_error(exc) is True


def test_status_code_alone_is_enough():
    exc = Exception("nothing quotable here")
    exc.status_code = 401
    assert _is_config_error(exc) is True


@pytest.mark.parametrize("message", [
    "Connection timed out",
    "429 Too Many Requests",
    "503 Service Unavailable",
])
def test_transient_failures_are_not_config_errors(message):
    """Retryable trouble must not be reported as "your model is wrong"."""
    assert _is_config_error(Exception(message)) is False


# ---------------------------------------------------------------------------
# Counting what the fallbacks swallow
# ---------------------------------------------------------------------------

def test_health_starts_clean():
    assert _LLMHealth().snapshot() == {
        "calls": 0, "live": 0, "cached": 0, "failed": 0,
        "failure_rate": 0.0, "errors": {},
    }


def test_health_separates_live_from_cached():
    """A cached replay is a real answer, but it is not evidence the API works."""
    health = _LLMHealth()
    health.record_ok(cached=False)
    health.record_ok(cached=True)
    health.record_ok(cached=True)

    snap = health.snapshot()
    assert (snap["live"], snap["cached"], snap["calls"]) == (1, 2, 3)


def test_health_reports_the_aspirin_run_shape():
    """373 failures and nothing else: the run that looked clean."""
    health = _LLMHealth()
    for _ in range(373):
        health.record_failure(Exception("model_not_found"), "groq", RETIRED)

    snap = health.snapshot()
    assert snap["failed"] == 373
    assert snap["failure_rate"] == 1.0


def test_health_groups_identical_errors():
    health = _LLMHealth()
    for _ in range(5):
        health.record_failure(Exception("model_not_found"), "groq", RETIRED)
    health.record_failure(Exception("timeout"), "groq", RETIRED)

    errors = health.snapshot()["errors"]
    assert errors["Exception: model_not_found"] == 5
    assert errors["Exception: timeout"] == 1


def test_config_error_is_logged_once_not_once_per_call(caplog):
    """The aspirin log had 80 identical lines; one is what gets read."""
    health = _LLMHealth()

    with caplog.at_level("ERROR", logger="utils.llm_client"):
        for _ in range(50):
            health.record_failure(
                Exception("does not exist or you do not have access"), "groq", RETIRED
            )

    shouted = [r for r in caplog.records if "configuration problem" in r.message]
    assert len(shouted) == 1


def test_transient_failures_are_counted_without_shouting(caplog):
    health = _LLMHealth()

    with caplog.at_level("ERROR", logger="utils.llm_client"):
        health.record_failure(Exception("Connection reset"), "groq", RETIRED)

    assert health.snapshot()["failed"] == 1
    assert not [r for r in caplog.records if "configuration problem" in r.message]


# ---------------------------------------------------------------------------
# The gate feeds the counter
# ---------------------------------------------------------------------------

class _FailingClient:
    def invoke(self, prompt):
        raise RuntimeError("model_not_found")


class _WorkingClient:
    def invoke(self, prompt):
        return type("R", (), {"content": '[{"ok": true}]'})()


def _isolated_gate(monkeypatch, client):
    """An LLMGate wired to a stub client, with the cache stubbed out."""
    gate = llm_client.LLMGate("groq", "test-model", 0.0)
    monkeypatch.setattr(gate, "_client_or_build", lambda: client)
    monkeypatch.setattr(llm_client, "get_cached", lambda *a, **k: None)
    monkeypatch.setattr(llm_client, "set_cached", lambda *a, **k: None)
    monkeypatch.setattr(llm_client, "LLM_HEALTH", _LLMHealth())
    return gate


def test_gate_reraises_so_agent_fallbacks_still_fire(monkeypatch):
    """Counting must not swallow: the lexicon fallback is the right behaviour."""
    gate = _isolated_gate(monkeypatch, _FailingClient())

    with pytest.raises(RuntimeError):
        gate.invoke("anything")


def test_gate_counts_the_failure_it_reraises(monkeypatch):
    gate = _isolated_gate(monkeypatch, _FailingClient())

    with pytest.raises(RuntimeError):
        gate.invoke("anything")

    assert llm_client.LLM_HEALTH.snapshot()["failed"] == 1


def test_gate_counts_success(monkeypatch):
    gate = _isolated_gate(monkeypatch, _WorkingClient())

    gate.invoke("anything")

    assert llm_client.LLM_HEALTH.snapshot()["live"] == 1


# ---------------------------------------------------------------------------
# Output room for array-shaped replies
# ---------------------------------------------------------------------------

def test_extraction_purposes_ask_for_room():
    """Two AE replies were cut off mid-array by the provider default."""
    for purpose in ("safety_ae_extraction", "safety_pkpd_extraction",
                    "literature_ner", "clinical_ner"):
        assert llm_client.LLM_PURPOSES[purpose]["max_tokens"] > 2048


def test_summarisers_are_left_alone():
    """Their length is set by the prompt, not by the size of the source."""
    for purpose in ("literature_summary", "clinical_trial_summary",
                    "reasoning_explanation"):
        assert "max_tokens" not in llm_client.LLM_PURPOSES[purpose]


def test_cache_key_separates_different_caps():
    """Replaying a truncated reply under a raised cap would re-serve the bug."""
    small = llm_client.LLMGate("groq", "m", 0.0, max_tokens=1024)
    large = llm_client.LLMGate("groq", "m", 0.0, max_tokens=4096)

    assert small._cache_key("same prompt") != large._cache_key("same prompt")


def test_uncapped_cache_keys_are_unchanged():
    """Entries cached before this parameter existed must stay reachable."""
    import hashlib

    gate = llm_client.LLMGate("groq", "m", 0.0)
    expected = hashlib.sha256(b"groq|m|0.0|hello").hexdigest()

    assert gate._cache_key("hello") == expected


def test_gate_passes_the_cap_to_the_client(monkeypatch):
    captured = {}

    class _FakeChatGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module = type("m", (), {"ChatGroq": _FakeChatGroq})
    monkeypatch.setitem(__import__("sys").modules, "langchain_groq", fake_module)

    llm_client.LLMGate("groq", "m", 0.0, max_tokens=4096)._build_client()

    assert captured["max_tokens"] == 4096


def test_gate_omits_the_cap_when_unset(monkeypatch):
    """Passing max_tokens=None to a provider SDK is not the same as omitting it."""
    captured = {}

    class _FakeChatGroq:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_module = type("m", (), {"ChatGroq": _FakeChatGroq})
    monkeypatch.setitem(__import__("sys").modules, "langchain_groq", fake_module)

    llm_client.LLMGate("groq", "m", 0.0)._build_client()

    assert "max_tokens" not in captured


def test_get_llm_wires_the_cap_through(monkeypatch):
    monkeypatch.setenv("USE_GROQ", "1")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _configured(monkeypatch, "openai/gpt-oss-20b")
    _catalog(monkeypatch, LIVE_CATALOG)

    assert llm_client.get_llm("safety_ae_extraction").max_tokens > 2048
    assert llm_client.get_llm("literature_summary").max_tokens is None


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

def test_preflight_reports_no_provider(monkeypatch):
    monkeypatch.setattr(llm_client, "get_llm", lambda purpose: None)

    status = preflight_llm()

    assert status["configured"] is False
    assert status["ok"] is False


def test_preflight_never_raises(monkeypatch):
    """A dead provider must not stop a batch that can run on fallbacks."""
    gate = llm_client.LLMGate("groq", "test-model", 0.0)

    def _dead(prompt, use_cache=True):
        raise RuntimeError("does not exist or you do not have access")

    monkeypatch.setattr(gate, "invoke", _dead)
    monkeypatch.setattr(llm_client, "get_llm", lambda purpose: gate)

    status = preflight_llm()

    assert status["ok"] is False
    assert "does not exist" in status["detail"]


def test_preflight_does_not_read_the_cache(monkeypatch):
    """A cached health check answers a question nobody asked.

    Caught live: the second batch logged "Cache HIT" then "llm ready" without
    touching Groq at all. A key revoked since the first run would have sailed
    through the check that exists to catch exactly that.
    """
    gate = llm_client.LLMGate("groq", "test-model", 0.0)
    monkeypatch.setattr(gate, "_client_or_build", lambda: _WorkingClient())
    monkeypatch.setattr(llm_client, "get_llm", lambda purpose: gate)
    monkeypatch.setattr(llm_client, "set_cached", lambda *a, **k: None)
    monkeypatch.setattr(llm_client, "LLM_HEALTH", _LLMHealth())

    def _stale_cache(*args, **kwargs):
        raise AssertionError("preflight read the cache")

    monkeypatch.setattr(llm_client, "get_cached", _stale_cache)

    assert preflight_llm()["ok"] is True


def test_preflight_does_not_pollute_the_cache(monkeypatch):
    """The cache ships as the reproducibility artifact; probes are not results."""
    writes = []
    gate = llm_client.LLMGate("groq", "test-model", 0.0)
    monkeypatch.setattr(gate, "_client_or_build", lambda: _WorkingClient())
    monkeypatch.setattr(llm_client, "get_llm", lambda purpose: gate)
    monkeypatch.setattr(llm_client, "get_cached", lambda *a, **k: None)
    monkeypatch.setattr(llm_client, "set_cached",
                        lambda *a, **k: writes.append(a))
    monkeypatch.setattr(llm_client, "LLM_HEALTH", _LLMHealth())

    preflight_llm()

    assert writes == []


def test_normal_calls_still_use_the_cache(monkeypatch):
    """The bypass is for the probe only; everything else must still replay."""
    gate = _isolated_gate(monkeypatch, _WorkingClient())
    monkeypatch.setattr(llm_client, "get_cached",
                        lambda *a, **k: {"content": "from cache"})

    assert gate.invoke("anything").content == "from cache"
    assert llm_client.LLM_HEALTH.snapshot()["cached"] == 1


def test_preflight_passes_on_a_working_model(monkeypatch):
    gate = _isolated_gate(monkeypatch, _WorkingClient())
    monkeypatch.setattr(llm_client, "get_llm", lambda purpose: gate)

    status = preflight_llm()

    assert status["ok"] is True
    assert status["returns_json"] is True


def test_preflight_flags_a_model_that_ignores_the_format(monkeypatch):
    """Usable but undisciplined: it would fall back on every real call."""
    class _Chatty:
        def invoke(self, prompt):
            return type("R", (), {"content": "Sure! Here's what you asked for."})()

    gate = _isolated_gate(monkeypatch, _Chatty())
    monkeypatch.setattr(llm_client, "get_llm", lambda purpose: gate)

    status = preflight_llm()

    assert status["ok"] is True
    assert status["returns_json"] is False
