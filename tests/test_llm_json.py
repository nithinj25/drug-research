"""
Guards utils.llm_client.extract_json.

Every LLM call site in this codebase asks for JSON and gets back whatever the
model felt like emitting. Run 20260816-drugs5-evalall lost all 20 adverse-event
extractions and 6 of 7 literature NER calls to that gap, so the replies
recorded in `runs/20260816-drugs5-evalall/run.log` are the fixtures here:
if a future rewrite of the parser passes these, it survives the traffic that
actually broke the old one.

The distinction the tests keep insisting on is *unparseable* vs *empty*. A
model that says "no adverse events" is evidence; a model whose reply was cut
off at the token limit is not. Both used to arrive as `[]`.
"""
import pytest

from utils.llm_client import extract_json, extract_json_objects


# ---------------------------------------------------------------------------
# The replies that broke the old parser
# ---------------------------------------------------------------------------

def test_empty_array_followed_by_prose():
    """`Extra data: line 2 column 1 (char 3)` from the AE extractor.

    The old `re.search(r'\\[.*\\]')` is greedy, so it matched from the opening
    `[]` all the way to the bracket in the trailing sentence and handed
    `json.loads` two values.
    """
    reply = "[]\n\nNo adverse events were reported in this text [see label section 6]."
    assert extract_json(reply) == []


def test_array_followed_by_commentary():
    """`Extra data: line 9 column 1 (char 123)` -- payload, then explanation."""
    reply = (
        '[\n'
        '  {"ae_term": "headache", "meddra_term": "Headache",\n'
        '   "severity": "mild", "frequency": "12%"},\n'
        '  {"ae_term": "flushing", "meddra_term": "Flushing",\n'
        '   "severity": null, "frequency": null}\n'
        ']\n'
        '\n'
        'Note: severity for flushing was not stated [inferred].\n'
    )
    parsed = extract_json(reply)
    assert [ae["ae_term"] for ae in parsed] == ["headache", "flushing"]


def test_truncated_array_is_not_silently_empty():
    """`Unterminated string starting at:` -- the reply hit the output limit.

    `extract_json` can still complete the first *element*, which is why the
    agents call `extract_json_objects`: recovering 1 of 20 entities and
    reporting success is worse than falling back to a lexicon that reads the
    whole abstract. None is what makes the caller fall back.
    """
    reply = '[{"text": "sildenafil", "type": "drug"}, {"text": "pulmonary hypert'
    assert extract_json(reply) == {"text": "sildenafil", "type": "drug"}
    assert extract_json_objects(reply) is None


def test_prose_preamble_before_array():
    """Bare `json.loads(content)` -- the literature agent's version -- dies here."""
    reply = 'Here are the entities I found:\n[{"text": "PDE5A", "type": "protein"}]'
    assert extract_json(reply) == [{"text": "PDE5A", "type": "protein"}]


# ---------------------------------------------------------------------------
# Fences
# ---------------------------------------------------------------------------

def test_json_fence():
    assert extract_json('```json\n[{"a": 1}]\n```') == [{"a": 1}]


def test_bare_fence():
    assert extract_json('```\n[{"a": 1}]\n```') == [{"a": 1}]


def test_fence_with_preamble():
    """`content.startswith("```json")` misses this; the fence regex does not."""
    reply = 'Sure!\n\n```json\n[{"a": 1}]\n```\n\nHope that helps.'
    assert extract_json(reply) == [{"a": 1}]


# ---------------------------------------------------------------------------
# extract_json_objects: "the array I asked for" vs everything else
# ---------------------------------------------------------------------------

def test_empty_array_is_a_real_answer():
    """`[]` is the model saying it looked and found none. Not a failure.

    This is the whole reason None and `[]` are different return values: the
    caller must trust this one and must not trust a parse failure.
    """
    assert extract_json_objects("[]") == []


def test_citation_marker_is_not_a_payload():
    """`[1]` is valid JSON, which is exactly what makes it dangerous."""
    assert extract_json("The half-life is 4 hours [1].") == [1]
    assert extract_json_objects("The half-life is 4 hours [1].") is None


def test_scalars_mixed_with_objects_are_dropped():
    reply = '[{"ae_term": "nausea"}, "unknown", null, {"ae_term": "rash"}]'
    assert extract_json_objects(reply) == [{"ae_term": "nausea"}, {"ae_term": "rash"}]


def test_object_instead_of_array_is_a_failure():
    """A prompt that drifts to `{"adverse_events": [...]}` must not pass silently."""
    assert extract_json('{"adverse_events": []}') == {"adverse_events": []}
    assert extract_json_objects('{"adverse_events": []}') is None


@pytest.mark.parametrize("reply", [
    "",
    "   ",
    None,
    "No adverse events found.",
    "Value is 3 } and 5 {",
])
def test_no_json_returns_none(reply):
    assert extract_json(reply) is None
    assert extract_json_objects(reply) is None


def test_first_value_wins_when_model_repeats_itself():
    """Some replies restate the answer. The first complete value is the answer."""
    reply = '[{"ae_term": "nausea"}]\n\nOr more concisely: [{"ae_term": "n"}]'
    assert extract_json(reply) == [{"ae_term": "nausea"}]


def test_nested_brackets_survive():
    """raw_decode ends the value where JSON ends it, not at the first `]`."""
    reply = '[{"ae_term": "rash", "codes": [1, 2, 3]}] trailing'
    assert extract_json(reply) == [{"ae_term": "rash", "codes": [1, 2, 3]}]
