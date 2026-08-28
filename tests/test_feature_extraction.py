"""
Guards ml/feature_extraction.py.

Two failures this file exists to prevent:

1. **Train/serve skew.** The five agent features used to be computed inline in
   `MLScoringLayer.score`. A harvester with its own copy would drift from it,
   which is precisely how `data/meta_learner.pkl` came to be trained on
   features no pipeline run ever produces (REPORT.md §6.11). The parity tests
   assert there is one definition and both callers use it.

2. **Manufactured evidence.** A missing q-value harvested as 0.0 reads as
   "q = 1.0, no enrichment"; a missing model score harvested as 0.5 reads as a
   real prediction, because 0.5 is exactly what the ML layer returns when it
   cannot score a pair. Both must stay `None`.
"""
import ast
import json
import math
import pathlib

import pytest

from ml.feature_extraction import (
    AGENT_FEATURE_NAMES,
    EXTENDED_FEATURE_NAMES,
    FEATURE_NAMES,
    append_jsonl,
    extract_agent_features,
    extract_features,
    extract_from_candidate,
    feature_vector,
)

ML_DIR = pathlib.Path(__file__).resolve().parents[1] / "ml"


@pytest.fixture
def full_agent_results():
    """A candidate that made it through every stage."""
    return {
        "molecular": {
            "overlap_score": 0.42,
            "has_mechanistic_overlap": True,
            "n_shared_targets": 3,
            "jaccard": 0.12,
            "discovery_evidence": {
                "n_bridging_genes": 45,
                "q_value": 1e-12,
                "p_value": 1e-14,
                "fold_enrichment": 8.3,
                "specificity": 0.31,
                "n_tests": 814,
            },
        },
        "clinical": {"trial_count": 4},
        "literature": {"sentiment_score": 0.66, "papers_found": 27},
        "safety": {"safety_score": 0.81},
        "patent": {"patent_status": "clear", "hard_veto": False},
    }


# ---------------------------------------------------------------------------
# The five-feature vector the pickled model indexes positionally
# ---------------------------------------------------------------------------

def test_agent_feature_order_is_frozen():
    """data/meta_learner.pkl indexes these columns by position.

    Reordering or inserting silently remaps every feature the shipped model
    reads, which would not raise anywhere — it would just return wrong scores.
    """
    assert AGENT_FEATURE_NAMES == [
        "clinical_score", "safety_score", "literature_score",
        "molecular_score", "patent_score",
    ]


def test_agent_features_match_hand_computation(full_agent_results):
    clinical, safety, literature, molecular, patent = extract_agent_features(
        full_agent_results
    )
    assert clinical == pytest.approx(0.4)     # 4 trials / 10
    assert safety == pytest.approx(0.81)
    assert literature == pytest.approx(0.66)
    assert molecular == pytest.approx(0.42)
    assert patent == 1.0                      # no hard veto


def test_clinical_score_saturates_at_one():
    assert extract_agent_features({"clinical": {"trial_count": 250}})[0] == 1.0


def test_hard_veto_zeroes_patent_score():
    assert extract_agent_features({"patent": {"hard_veto": True}})[4] == 0.0


def test_defaults_on_empty_input():
    """The documented defaults, unchanged from the pre-extraction inline code.

    A "tidier" default here would move every score the shipped model produces,
    so these values are pinned rather than derived.
    """
    assert extract_agent_features({}) == [0.0, 0.5, 0.5, 0.0, 1.0]


def test_literature_falls_back_to_grade_score():
    assert extract_agent_features({"literature": {"grade_score": 0.3}})[2] == pytest.approx(0.3)


def test_sentiment_wins_over_grade():
    features = extract_agent_features(
        {"literature": {"sentiment_score": 0.9, "grade_score": 0.1}}
    )
    assert features[2] == pytest.approx(0.9)


def test_explicit_none_does_not_crash():
    """An agent that returns the key with a None value must not blow up.

    The pre-extraction code did `float(d.get('sentiment_score', d.get(...)))`,
    which raised on a present-but-None value.
    """
    assert extract_agent_features({"literature": {"sentiment_score": None}})[2] == 0.5
    assert extract_agent_features({"clinical": {"trial_count": None}})[0] == 0.0


def test_dataclass_agent_output_is_accepted():
    """safety_agent returns an object; master_agent usually .__dict__'s it first."""

    class SafetyReport:
        def __init__(self):
            self.safety_score = 0.77

    assert extract_agent_features({"safety": SafetyReport()})[1] == pytest.approx(0.77)


# ---------------------------------------------------------------------------
# Parity with the serving path
# ---------------------------------------------------------------------------

def test_ml_scoring_layer_imports_the_shared_definition():
    """Same function object, not a same-looking copy."""
    import ml.ml_scoring_layer as layer

    assert layer.extract_agent_features is extract_agent_features
    assert layer._AGENT_FEATURE_NAMES == AGENT_FEATURE_NAMES


def test_ml_scoring_layer_computes_no_features_of_its_own():
    """The inline feature block must stay deleted.

    Read as source: instantiating MLScoringLayer loads 156MB of embeddings, and
    what is under test is the absence of a second definition, not the scoring.
    """
    tree = ast.parse((ML_DIR / "ml_scoring_layer.py").read_text(encoding="utf-8"))
    score = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "score"
    )
    assigned = {
        target.id
        for node in ast.walk(score) if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    duplicated = assigned & set(AGENT_FEATURE_NAMES)
    assert not duplicated, (
        f"MLScoringLayer.score recomputes {sorted(duplicated)} instead of calling "
        "extract_agent_features — that is the train/serve skew this module removed"
    )


def test_legacy_expression_parity(full_agent_results):
    """The extracted function agrees with the expression it replaced."""
    results = full_agent_results
    legacy = [
        min(1.0, results.get("clinical", {}).get("trial_count", 0) / 10.0),
        float(results.get("safety", {}).get("safety_score", 0.5)),
        float(results.get("literature", {}).get(
            "sentiment_score", results.get("literature", {}).get("grade_score", 0.5))),
        float(results.get("molecular", {}).get("overlap_score", 0.0)),
        0.0 if results.get("patent", {}).get("hard_veto") else 1.0,
    ]
    assert extract_agent_features(results) == pytest.approx(legacy)


# ---------------------------------------------------------------------------
# The extended record
# ---------------------------------------------------------------------------

def test_every_feature_name_is_present_and_unique(full_agent_results):
    features = extract_features(full_agent_results, source="kg_abc")
    assert set(features) == set(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    assert set(AGENT_FEATURE_NAMES).isdisjoint(EXTENDED_FEATURE_NAMES)


def test_partial_input_yields_a_total_record():
    """A candidate rejected at the Stage 1 gate has only `molecular`."""
    features = extract_features({"molecular": {"has_mechanistic_overlap": False,
                                               "n_shared_targets": 0}})
    assert set(features) == set(FEATURE_NAMES)
    assert features["has_mechanistic_overlap"] == 0.0
    assert features["trial_count"] is None
    assert features["paper_count"] is None


def test_discovery_evidence_is_read_from_the_molecular_result(full_agent_results):
    """master_agent stashes it there; the harvester must find it without help."""
    features = extract_features(full_agent_results)
    assert features["n_bridging_genes"] == 45
    assert features["fold_enrichment"] == pytest.approx(8.3)
    assert features["n_tests"] == 814


def test_explicit_discovery_evidence_wins(full_agent_results):
    features = extract_features(
        full_agent_results, discovery_evidence={"n_bridging_genes": 7}
    )
    assert features["n_bridging_genes"] == 7


def test_neglog10_transform(full_agent_results):
    features = extract_features(full_agent_results)
    assert features["neglog10_q"] == pytest.approx(12.0)
    assert features["neglog10_p"] == pytest.approx(14.0)


def test_zero_pvalue_is_floored_not_infinite():
    """Hypergeometric tails underflow to exactly 0.0 for strong enrichments."""
    features = extract_features(
        {}, discovery_evidence={"p_value": 0.0, "q_value": 0.0}
    )
    assert features["neglog10_p"] == pytest.approx(300.0)
    assert math.isfinite(features["neglog10_q"])


def test_absent_enrichment_is_none_not_zero():
    """An Open Targets candidate has no q-value because nothing computed one.

    Harvesting 0.0 would encode "q = 1, no enrichment", which is a claim about
    the candidate rather than about the generator that proposed it.
    """
    features = extract_features({"molecular": {"overlap_score": 0.3}}, source="opentargets")
    assert features["neglog10_q"] is None
    assert features["fold_enrichment"] is None
    assert features["n_bridging_genes"] is None


def test_fallback_model_scores_are_not_harvested():
    """0.5 is the ML layer's "could not score" value, not a prediction."""
    features = extract_features(
        {}, ml_scores={"kg_score": 0.5, "hgtdr_score": 0.5, "ml_available": False}
    )
    assert features["kg_score"] is None
    assert features["hgtdr_score"] is None


def test_real_model_scores_are_harvested():
    features = extract_features(
        {}, ml_scores={"kg_score": 0.3756, "hgtdr_score": 0.61, "ml_available": True}
    )
    assert features["kg_score"] == pytest.approx(0.3756)
    assert features["hgtdr_score"] == pytest.approx(0.61)


@pytest.mark.parametrize("status,expected", [
    ("clear", (1.0, 0.0, 0.0)),
    ("blocked", (0.0, 1.0, 0.0)),
    ("unknown", (0.0, 0.0, 1.0)),
])
def test_patent_tristate_one_hot(status, expected):
    """'unknown' is a state of its own — the A4 tri-state, not a missing value."""
    features = extract_features({"patent": {"patent_status": status}})
    got = (features["patent_status_clear"], features["patent_status_blocked"],
           features["patent_status_unknown"])
    assert got == expected


def test_patent_one_hot_is_none_when_the_agent_never_ran():
    features = extract_features({})
    assert features["patent_status_clear"] is None
    assert features["patent_status_unknown"] is None


def test_source_one_hot():
    features = extract_features({}, source="kg_abc")
    assert features["source_kg_abc"] == 1.0
    assert features["source_opentargets"] == 0.0
    assert features["source_both"] == 0.0
    assert extract_features({})["source_kg_abc"] is None


# ---------------------------------------------------------------------------
# Vectors and rows
# ---------------------------------------------------------------------------

def test_feature_vector_follows_declared_order(full_agent_results):
    features = extract_features(full_agent_results, source="kg_abc")
    vector = feature_vector(features)
    assert len(vector) == len(FEATURE_NAMES)
    assert vector[:5] == pytest.approx(extract_agent_features(full_agent_results))


def test_feature_vector_fill_replaces_missing_only():
    vector = feature_vector(extract_features({}), fill=-1.0)
    assert None not in vector
    assert vector[FEATURE_NAMES.index("neglog10_q")] == -1.0
    assert vector[FEATURE_NAMES.index("safety_score")] == 0.5


def test_candidate_row_carries_outcome_alongside_features(full_agent_results):
    """Self-contained rows: a feature table you must re-join will be joined wrong."""
    row = extract_from_candidate(
        {
            "indication": "Ovarian Neoplasms",
            "source": "kg_abc",
            "tier": "tier_1_confirmed",
            "composite_score": 0.366,
            "agent_results": full_agent_results,
            "ml_scores": {"kg_score": 0.3756, "ml_available": True},
        },
        drug_name="metformin",
        run_id="run-1",
    )
    assert row["drug"] == "metformin"
    assert row["indication"] == "Ovarian Neoplasms"
    assert row["tier"] == "tier_1_confirmed"
    assert row["run_id"] == "run-1"
    assert row["features"]["source_kg_abc"] == 1.0
    assert row["features"]["kg_score"] == pytest.approx(0.3756)


def test_rejected_candidate_row_survives_missing_agents():
    row = extract_from_candidate(
        {"indication": "Osteosarcoma", "source": "kg_abc", "tier": "REJECT",
         "early_exit": True, "exit_reason": "no shared targets",
         "agent_results": {"molecular": {"has_mechanistic_overlap": False}}},
        drug_name="metformin",
    )
    assert row["early_exit"] is True
    assert set(row["features"]) == set(FEATURE_NAMES)


def test_append_jsonl_round_trips(tmp_path):
    path = tmp_path / "features.jsonl"
    append_jsonl(path, [{"a": 1}, {"a": 2}])
    append_jsonl(path, [{"a": 3}])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["a"] for r in rows] == [1, 2, 3]


def test_append_jsonl_ignores_empty(tmp_path):
    path = tmp_path / "features.jsonl"
    append_jsonl(path, [])
    assert not path.exists()
