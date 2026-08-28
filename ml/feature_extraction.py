"""
One definition of "the feature vector for a drug-disease candidate".

Why this module exists: the five agent features were computed inline inside
`MLScoringLayer.score`. Any harvester that wanted the same vector had to
restate them, and a second copy of a feature definition is exactly how
train/serve skew happens -- which is the bug class that produced the
fabricated meta-learner in the first place (REPORT.md §6.11). `MLScoringLayer`
and `scripts/run_batch.py` both import `extract_features` from here, and
`tests/test_feature_extraction.py` asserts they agree.

Two feature groups:

* `AGENT_FEATURE_NAMES` -- the five features the shipped `meta_learner.pkl`
  was fitted on, in the exact order it expects. **Do not reorder or extend
  this list**: the pickled model indexes positionally, so inserting a feature
  silently remaps every column. New features go in `EXTENDED_FEATURE_NAMES`.
* `EXTENDED_FEATURE_NAMES` -- everything the pipeline now exposes that the
  original five discard. These feed the benchmark feature table and the
  ablations, not the meta-learner.

The extended set is *not* for retraining the meta-learner. The only labels
available are the Phase C benchmark, and training on it destroys it as an
evaluation set. `META_LEARNER_TRUSTED` stays False.

Missing evidence is encoded as an explicit sentinel, never as a plausible
number. `neglog10_q` for an Open Targets candidate is `None`, not 0.0 -- a
zero there reads as "q = 1, no enrichment" when the truth is "this candidate
came from a generator that computes no q-value at all".
"""

import json
import math
from typing import Any, Dict, List, Optional

# Order is load-bearing: data/meta_learner.pkl indexes these positionally.
AGENT_FEATURE_NAMES: List[str] = [
    "clinical_score",
    "safety_score",
    "literature_score",
    "molecular_score",
    "patent_score",
]

EXTENDED_FEATURE_NAMES: List[str] = [
    "has_mechanistic_overlap",
    "n_shared_targets",
    "jaccard",
    "n_bridging_genes",
    "neglog10_q",
    "neglog10_p",
    "fold_enrichment",
    "specificity",
    "n_tests",
    "kg_score",
    "hgtdr_score",
    "trial_count",
    "paper_count",
    "patent_status_clear",
    "patent_status_blocked",
    "patent_status_unknown",
    "source_opentargets",
    "source_kg_abc",
    "source_both",
]

FEATURE_NAMES: List[str] = AGENT_FEATURE_NAMES + EXTENDED_FEATURE_NAMES

# Sources a candidate can carry, in one-hot order.
SOURCES = ("opentargets", "kg_abc", "both")

# Patent tri-state (A4). "unknown" is a real state, not a missing value: the
# gate was skipped, and a rate conditioned on it is the only honest one.
PATENT_STATES = ("clear", "blocked", "unknown")


def _as_dict(value: Any) -> Dict[str, Any]:
    """Coerce agent output to a dict; several agents return dataclasses."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return {}


def _num(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Float, or `default` when the value is absent or non-numeric.

    Booleans are rejected: `True` arriving where a score is expected almost
    always means a key collision, and silently scoring it 1.0 hides that.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _neglog10(value: Optional[float]) -> Optional[float]:
    """-log10(p), floored so p == 0.0 does not produce inf.

    p-values from the hypergeometric tail underflow to exactly 0.0 for strong
    enrichments; 1e-300 is the floor used throughout the discovery code, so the
    cap here (300) matches what the ranking already assumes.
    """
    if value is None:
        return None
    return round(-math.log10(max(float(value), 1e-300)), 4)


# ---------------------------------------------------------------------------
# The five agent features -- the exact vector MLScoringLayer feeds the model
# ---------------------------------------------------------------------------

def extract_agent_features(agent_results: Dict[str, Any]) -> List[float]:
    """The five-element vector `data/meta_learner.pkl` was fitted on.

    Kept byte-identical to the previous inline computation in
    `MLScoringLayer.score`, defaults included -- a "tidier" default here would
    change every score the shipped model produces.
    """
    clinical = _as_dict(agent_results.get("clinical"))
    safety = _as_dict(agent_results.get("safety"))
    literature = _as_dict(agent_results.get("literature"))
    molecular = _as_dict(agent_results.get("molecular"))
    patent = _as_dict(agent_results.get("patent"))

    clinical_score = min(1.0, (_num(clinical.get("trial_count"), 0.0) or 0.0) / 10.0)
    safety_score = _num(safety.get("safety_score"), 0.5)
    literature_score = _num(
        literature.get("sentiment_score"),
        _num(literature.get("grade_score"), 0.5),
    )
    molecular_score = _num(molecular.get("overlap_score"), 0.0)
    patent_score = 0.0 if patent.get("hard_veto") else 1.0

    return [
        float(clinical_score),
        float(safety_score),
        float(literature_score),
        float(molecular_score),
        float(patent_score),
    ]


# ---------------------------------------------------------------------------
# The full record
# ---------------------------------------------------------------------------

def extract_features(
    agent_results: Dict[str, Any],
    discovery_evidence: Optional[Dict[str, Any]] = None,
    ml_scores: Optional[Dict[str, Any]] = None,
    source: Optional[str] = None,
) -> Dict[str, Any]:
    """Full feature dict for one candidate.

    Args:
        agent_results: `candidate['agent_results']` from `discover_and_evaluate`.
        discovery_evidence: the enrichment statistics that proposed the
            candidate. Falls back to `agent_results['molecular']
            ['discovery_evidence']`, where `master_agent` also stashes it.
        ml_scores: `candidate['ml_scores']`. Supplies `kg_score`/`hgtdr_score`,
            which come from the models rather than the agents. Absent on a run
            with the ML layer disabled, and left `None` rather than defaulted --
            0.5 is that layer's *fallback* value and must not be manufactured
            here.
        source: which generator proposed the candidate.

    Returns a flat dict over `FEATURE_NAMES`. Every key is always present;
    values are `None` where the evidence does not exist. Partial input is
    expected -- a candidate rejected at the Stage 1 gate has only `molecular`.
    """
    agent_results = agent_results or {}
    molecular = _as_dict(agent_results.get("molecular"))
    clinical = _as_dict(agent_results.get("clinical"))
    literature = _as_dict(agent_results.get("literature"))
    patent = _as_dict(agent_results.get("patent"))
    ml = _as_dict(ml_scores)

    evidence = _as_dict(
        discovery_evidence
        if discovery_evidence is not None
        else molecular.get("discovery_evidence")
    )

    features: Dict[str, Any] = dict(
        zip(AGENT_FEATURE_NAMES, extract_agent_features(agent_results))
    )

    # -- mechanism -------------------------------------------------------
    overlap_flag = molecular.get("has_mechanistic_overlap")
    features["has_mechanistic_overlap"] = (
        None if overlap_flag is None else float(bool(overlap_flag))
    )
    features["n_shared_targets"] = _num(molecular.get("n_shared_targets"))
    features["jaccard"] = _num(molecular.get("jaccard"))

    # -- KG traversal statistics ----------------------------------------
    # None, not 0, for Open Targets candidates: they have no q-value because
    # nothing computed one, which is different from having a weak one.
    features["n_bridging_genes"] = _num(evidence.get("n_bridging_genes"))
    features["neglog10_q"] = _neglog10(_num(evidence.get("q_value")))
    features["neglog10_p"] = _neglog10(_num(evidence.get("p_value")))
    features["fold_enrichment"] = _num(evidence.get("fold_enrichment"))
    features["specificity"] = _num(evidence.get("specificity"))
    features["n_tests"] = _num(evidence.get("n_tests"))

    # -- model scores ----------------------------------------------------
    # Only recorded when a model genuinely scored the pair. `ml_available`
    # false means every model returned its 0.5 fallback, and harvesting that
    # 0.5 as a feature is how a fallback becomes evidence.
    if ml and ml.get("ml_available"):
        features["kg_score"] = _num(ml.get("kg_score"))
        features["hgtdr_score"] = _num(ml.get("hgtdr_score"))
    else:
        features["kg_score"] = None
        features["hgtdr_score"] = None

    # -- counts ----------------------------------------------------------
    features["trial_count"] = _num(clinical.get("trial_count"))
    features["paper_count"] = _num(
        literature.get("papers_found"), _num(literature.get("paper_count"))
    )

    # -- patent tri-state one-hot ---------------------------------------
    status = patent.get("patent_status")
    for state in PATENT_STATES:
        key = f"patent_status_{state}"
        features[key] = None if status is None else float(status == state)

    # -- source one-hot --------------------------------------------------
    src = source
    for state in SOURCES:
        key = f"source_{state}"
        features[key] = None if src is None else float(src == state)

    return features


def feature_vector(features: Dict[str, Any], fill: Optional[float] = None) -> List[Optional[float]]:
    """`features` as a list in `FEATURE_NAMES` order.

    `fill` replaces `None` for consumers that cannot take missing values.
    Leave it `None` for anything that can (XGBoost handles NaN natively, and
    substituting a number invents evidence).
    """
    return [
        features.get(name) if features.get(name) is not None else fill
        for name in FEATURE_NAMES
    ]


def extract_from_candidate(
    candidate: Dict[str, Any],
    drug_name: str,
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    """One JSONL row from one evaluated candidate.

    Carries the outcome fields alongside the features so the harvested file is
    self-contained: a feature table you have to re-join against the results to
    interpret is a feature table that will be joined wrongly at some point.
    """
    features = extract_features(
        candidate.get("agent_results") or {},
        discovery_evidence=candidate.get("discovery_evidence"),
        ml_scores=candidate.get("ml_scores"),
        source=candidate.get("source"),
    )
    return {
        "drug": drug_name,
        "indication": candidate.get("indication"),
        "source": candidate.get("source"),
        "run_id": run_id,
        "tier": candidate.get("tier"),
        "composite_score": candidate.get("composite_score"),
        "confidence": candidate.get("confidence"),
        "early_exit": candidate.get("early_exit", False),
        "exit_reason": candidate.get("exit_reason"),
        "features": features,
    }


def append_jsonl(path, rows: List[Dict[str, Any]]) -> None:
    """Append rows to a JSONL file, flushing each line.

    JSONL rather than a single JSON array so an interrupted harvest leaves a
    readable prefix instead of an unparseable file.
    """
    if not rows:
        return
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=str) + "\n")
        fh.flush()
