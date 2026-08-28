"""
Composite scoring: dimension weights and the zero-evidence rule.

Regression tests for the defect where every dimension with no evidence
contributed a hardcoded 0.5 at full weight. With REGULATORY_PATH having no
feeder and MARKET_POTENTIAL losing its agent, that pinned 20% of every reported
composite to a constant — invisibly, because the placeholder looked like a score.
"""
import pytest

from agents.reasoning_agent import (
    DIMENSION_WEIGHTS,
    DimensionScore,
    DimensionType,
    EvidenceType,
    ScoringEngine,
)


def _dim(dimension, score, confidence=0.8, evidence_count=1):
    return DimensionScore(
        dimension=dimension,
        score=score,
        confidence=confidence,
        evidence_count=evidence_count,
        supporting_evidence=[],
        contradicting_evidence=[],
        key_factors=[],
        explanation="",
    )


@pytest.fixture
def engine():
    return ScoringEngine()


def test_weights_sum_to_one():
    assert sum(DIMENSION_WEIGHTS.values()) == pytest.approx(1.0)


def test_every_weighted_dimension_exists():
    for dimension in DIMENSION_WEIGHTS:
        assert isinstance(dimension, DimensionType)


def test_removed_dimensions_are_gone():
    """Market and regulatory had no real data source; they must not linger."""
    names = {d.value for d in DimensionType}
    assert "market_potential" not in names
    assert "regulatory_path" not in names
    assert "literature_crowding" in names

    evidence_sources = {e.value for e in EvidenceType}
    assert "market" not in evidence_sources
    assert "regulatory" not in evidence_sources


def test_zero_evidence_dimension_is_excluded(engine):
    """A dimension with no evidence must not pull the composite toward 0.5."""
    measured = [
        _dim(DimensionType.CLINICAL_EVIDENCE, 0.9),
        _dim(DimensionType.SAFETY_PROFILE, 0.9),
    ]
    with_empty = measured + [
        _dim(DimensionType.PATENT_FREEDOM, 0.5, confidence=0.0, evidence_count=0),
    ]

    score_measured, _ = engine.compute_composite_score(measured, [])
    score_with_empty, _ = engine.compute_composite_score(with_empty, [])

    assert score_measured == pytest.approx(score_with_empty), (
        "adding an evidence-free dimension changed the composite"
    )
    assert score_measured == pytest.approx(0.9)


def test_empty_dimensions_do_not_dilute_a_high_score(engine):
    """The concrete failure: two empty dimensions dragging a strong candidate down."""
    scores = [
        _dim(DimensionType.CLINICAL_EVIDENCE, 0.80),
        _dim(DimensionType.SAFETY_PROFILE, 0.85),
        _dim(DimensionType.PATENT_FREEDOM, 0.90),
        _dim(DimensionType.MOLECULAR_RATIONALE, 0.70),
        _dim(DimensionType.LITERATURE_CROWDING, 0.5, confidence=0.0, evidence_count=0),
    ]
    composite, _ = engine.compute_composite_score(scores, [])

    naive_total = sum(DIMENSION_WEIGHTS[d.dimension] for d in scores)
    naive = sum(DIMENSION_WEIGHTS[d.dimension] * d.score for d in scores) / naive_total

    assert composite > naive, "the empty dimension is still being averaged in"
    # (0.35*0.80 + 0.30*0.85 + 0.10*0.90 + 0.20*0.70) / 0.95
    assert composite == pytest.approx(0.765 / 0.95, abs=1e-6)


def test_confidence_averages_only_over_scored_dimensions(engine):
    scores = [
        _dim(DimensionType.CLINICAL_EVIDENCE, 0.8, confidence=0.9),
        _dim(DimensionType.SAFETY_PROFILE, 0.8, confidence=0.7),
        _dim(DimensionType.PATENT_FREEDOM, 0.5, confidence=0.0, evidence_count=0),
    ]
    _, confidence = engine.compute_composite_score(scores, [])
    assert confidence == pytest.approx(0.8)


def test_all_dimensions_empty_reports_zero_confidence(engine):
    """Nothing measured: 0.5 is acceptable only because confidence says it's empty."""
    scores = [_dim(DimensionType.CLINICAL_EVIDENCE, 0.5, confidence=0.0, evidence_count=0)]
    composite, confidence = engine.compute_composite_score(scores, [])
    assert composite == pytest.approx(0.5)
    assert confidence == 0.0


def test_violated_constraint_still_vetoes(engine):
    from agents.reasoning_agent import Constraint

    veto = Constraint(constraint_type="safety", is_violated=True,
                      description="hard stop", blocking_evidence=[])
    composite, confidence = engine.compute_composite_score(
        [_dim(DimensionType.CLINICAL_EVIDENCE, 0.99)], [veto]
    )
    assert composite == 0.0
    assert confidence == 1.0
