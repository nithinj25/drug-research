"""
Gate honesty and evidence wiring.

Covers three defects that all shared a shape — the system reporting a conclusion
it had not actually reached:

  * a failed patent search reading as freedom-to-operate
  * the molecular agent's output never reaching the reasoning engine
  * a hand-written table short-circuiting candidates it should have scored
"""
import pytest

from agents.patent_agent import EPOConnector, USPTOConnector, WIPOConnector
from agents.reasoning_agent import (
    DimensionType,
    EvidenceAggregator,
    EvidenceType,
    ScoringEngine,
)
from utils.approved_indications import INDICATION_ALIASES, ApprovedIndicationDetector


# ---------------------------------------------------------------------------
# Patent gate: clear / blocked / unknown
# ---------------------------------------------------------------------------

def test_connector_starts_not_ok():
    """A connector that never ran must not look like a successful search."""
    assert USPTOConnector().last_search_ok is False


def test_unimplemented_connectors_are_not_authoritative():
    assert EPOConnector().is_authoritative() is False
    assert WIPOConnector().is_authoritative() is False
    assert USPTOConnector().is_authoritative() is True


def test_unknown_status_emits_no_patent_evidence():
    """
    The core fix: an unanswered search is not weak evidence of freedom, it is
    no evidence. Emitting anything would let PATENT_FREEDOM score a candidate
    whose patents were never actually checked.
    """
    agg = EvidenceAggregator()
    evidence = agg.ingest_patent_evidence("metformin", "ovarian neoplasms", {
        "patent_status": "unknown",
        "fto_score": 0.9,
        "risk_assessment": "low",
        "blocking_patents": [],
    })
    assert evidence == []


def test_unknown_status_drops_the_dimension_entirely():
    agg, engine = EvidenceAggregator(), ScoringEngine()
    evidence = agg.ingest_patent_evidence("d", "i", {"patent_status": "unknown"})
    dim = engine.score_dimension(DimensionType.PATENT_FREEDOM, evidence)
    assert dim.evidence_count == 0, "must be excluded from the composite, not scored"


def test_clear_status_does_produce_evidence():
    agg = EvidenceAggregator()
    evidence = agg.ingest_patent_evidence("d", "i", {
        "patent_status": "clear", "fto_score": 0.9,
        "risk_assessment": "low", "blocking_patents": [],
    })
    assert len(evidence) >= 1
    assert all(e.source_agent == EvidenceType.PATENT for e in evidence)


def test_blocking_patent_produces_negative_evidence():
    agg = EvidenceAggregator()
    evidence = agg.ingest_patent_evidence("d", "i", {
        "patent_status": "blocked", "fto_score": 0.1, "risk_assessment": "high",
        "blocking_patents": [{"patent_id": "US123", "title": "X", "expiry": "2035-01-01"}],
    })
    assert any(e.polarity == "negative" for e in evidence)


# ---------------------------------------------------------------------------
# Molecular evidence reaches the reasoning engine
# ---------------------------------------------------------------------------

MOL_WITH_OVERLAP = {
    "has_mechanistic_overlap": True,
    "overlap_score": 0.31,
    "overlapping_targets": ["PDE5A", "NOS3"],
    "n_shared_targets": 2,
}
MOL_NO_OVERLAP = {
    "has_mechanistic_overlap": False,
    "overlap_score": 0.0,
    "overlapping_targets": [],
    "n_shared_targets": 0,
}


def test_molecular_evidence_is_actually_constructed():
    """EvidenceType.MOLECULAR previously appeared only in filters, never as data."""
    agg = EvidenceAggregator()
    evidence = agg.aggregate_all("sildenafil", "PAD", {"molecular": MOL_WITH_OVERLAP})
    assert evidence, "no molecular evidence produced"
    assert all(e.source_agent == EvidenceType.MOLECULAR for e in evidence)
    assert all(e.dimension == DimensionType.MOLECULAR_RATIONALE for e in evidence)


def test_molecular_dimension_discriminates():
    agg, engine = EvidenceAggregator(), ScoringEngine()
    with_overlap = engine.score_dimension(
        DimensionType.MOLECULAR_RATIONALE,
        agg.ingest_molecular_evidence("d", "i", MOL_WITH_OVERLAP))
    without = engine.score_dimension(
        DimensionType.MOLECULAR_RATIONALE,
        agg.ingest_molecular_evidence("d", "i", MOL_NO_OVERLAP))

    assert with_overlap.score > without.score
    assert without.evidence_count > 0, "absence of overlap is itself evidence"


def test_enrichment_statistics_become_evidence():
    agg = EvidenceAggregator()
    payload = dict(MOL_WITH_OVERLAP, discovery_evidence={
        "q_value": 2e-9, "p_value": 4e-12, "fold_enrichment": 6.4,
        "n_bridging_genes": 13, "n_tests": 169,
    })
    evidence = agg.ingest_molecular_evidence("d", "i", payload)
    enrichment = [e for e in evidence if "enrich" in e.evidence_id]
    assert len(enrichment) == 1
    assert enrichment[0].metadata["q_value"] == 2e-9
    assert enrichment[0].polarity == "positive"


def test_non_significant_enrichment_is_not_support():
    agg = EvidenceAggregator()
    payload = dict(MOL_WITH_OVERLAP, discovery_evidence={
        "q_value": 0.4, "p_value": 0.2, "fold_enrichment": 1.1,
        "n_bridging_genes": 2, "n_tests": 800,
    })
    enrichment = [e for e in agg.ingest_molecular_evidence("d", "i", payload)
                  if "enrich" in e.evidence_id]
    assert enrichment[0].polarity == "neutral"


def test_shared_target_evidence_is_capped():
    agg = EvidenceAggregator()
    payload = dict(MOL_WITH_OVERLAP, overlapping_targets=[f"GENE{i}" for i in range(40)])
    target_items = [e for e in agg.ingest_molecular_evidence("d", "i", payload)
                    if "mol_target_" in e.evidence_id]
    assert len(target_items) == 10, "a promiscuous drug must not swamp the dimension"


def test_literature_findings_no_longer_land_in_the_mechanism_dimension():
    """They were emitted there with polarity hardcoded to 'positive'."""
    agg = EvidenceAggregator()
    evidence = agg.ingest_literature_evidence("d", "i", {
        "publication_count": 12,
        "sentiment_score": 0.2,          # clearly negative corpus
        "key_findings": ["finding one", "finding two"],
    })
    findings = [e for e in evidence if "lit_find_" in e.evidence_id]
    assert findings, "fixture produced no findings"
    assert all(e.dimension != DimensionType.MOLECULAR_RATIONALE for e in findings)
    assert all(e.polarity == "negative" for e in findings), (
        "polarity must follow the corpus, not be hardcoded positive"
    )


def test_findings_without_sentiment_are_neutral():
    agg = EvidenceAggregator()
    evidence = agg.ingest_literature_evidence("d", "i", {
        "publication_count": 3, "key_findings": ["a finding"],
    })
    findings = [e for e in evidence if "lit_find_" in e.evidence_id]
    assert all(e.polarity == "neutral" for e in findings)


# ---------------------------------------------------------------------------
# Approved-indication short-circuit
# ---------------------------------------------------------------------------

def test_detector_can_be_disabled():
    off = ApprovedIndicationDetector(enabled=False)
    assert off.is_approved("sildenafil", "erectile dysfunction") is False


def test_narrowing_aliases_are_gone():
    """
    These mapped a specific disease onto a broader one, so a real repurposing
    candidate looked like an approved indication and was never scored.
    """
    for lossy in ["coronary artery disease", "heart disease", "diabetes",
                  "pulmonary hypertension"]:
        assert lossy not in INDICATION_ALIASES


def test_aspirin_coronary_artery_disease_is_evaluated():
    on = ApprovedIndicationDetector(enabled=True)
    assert on.is_approved("aspirin", "coronary artery disease") is False


def test_true_synonyms_still_resolve():
    on = ApprovedIndicationDetector(enabled=True)
    assert on.is_approved("sildenafil", "impotence") is True
    assert on.is_approved("sildenafil", "erectile dysfunction") is True
