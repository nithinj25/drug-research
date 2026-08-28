"""
Phase 4: Build ground-truth drug-disease PAIRS from DRKG triples.

*** WARNING — THE FEATURE VECTORS THIS WRITES ARE SYNTHETIC ***

The drug-disease pairs and their labels are real DRKG data. The five agent
features attached to each pair are NOT: to_feature_record() draws them from
label-conditioned uniform ranges without running a single agent. A model fitted
on that output has learned to invert a distribution this script invented, not to
weigh evidence, and its predictions on real agent features are meaningless.

Because of this, data/meta_learner.pkl is excluded from every reported score —
see META_LEARNER_TRUSTED in ml/ml_scoring_layer.py and REPORT.md §6.11.

To produce a usable meta-learner, replace to_feature_record with a harvest that
runs the real agents over each pair and records their actual outputs.

Primary source (already downloaded as part of Phase 1):
  data/drkg.tsv — 5,874,261 triples from 13 databases

Positive pairs: DrugBank approved indications + Hetionet CtD
  - DRUGBANK::treats::Compound:Disease      (4,968 triples)
  - Hetionet::CtD::Compound:Disease         (  755 triples)

Negative pairs: random Compound-Disease pairs with NO treatment relation
  - Sampled 1:1 to balance the dataset

Output:
  data/ground_truth.json   — {drug, disease, label, source}  (real)
  data/training_data.json  — 5-feature vectors for XGBoost   (SYNTHETIC features)

Usage (from agent_only/):
  python scripts/build_ground_truth.py
"""

import os
import sys
import json
import random
import logging
from pathlib import Path
from typing import List, Dict, Set, Tuple

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

DATA_DIR   = AGENT_ROOT / "data"
DRKG_TSV   = DATA_DIR / "drkg.tsv"
DRKG_DIR   = DATA_DIR / "drkg"

# Relations that represent approved/high-confidence treatment
POSITIVE_RELATIONS = {
    "DRUGBANK::treats::Compound:Disease",
    "Hetionet::CtD::Compound:Disease",
}

# Relations that are clearly negative (contraindications)
# We skip these for negatives so we don't call a contraindication a true negative
SKIP_RELATIONS = {
    "DRUGBANK::contraindication::Compound:Disease",
}


# ---------------------------------------------------------------------------
# Map DRKG entity IDs back to human-readable names
# ---------------------------------------------------------------------------

# Reverse lookup: Compound::DBXXXXX -> drug name (from rotate_scorer alias dict)
def _build_reverse_drug_map() -> Dict[str, str]:
    from ml.rotate_scorer import DRUG_TO_DRKG
    return {v: k for k, v in DRUG_TO_DRKG.items()}

def _build_reverse_disease_map() -> Dict[str, str]:
    from ml.rotate_scorer import DISEASE_TO_DRKG
    return {v: k for k, v in DISEASE_TO_DRKG.items()}


# ---------------------------------------------------------------------------
# Extract ground truth from DRKG triples
# ---------------------------------------------------------------------------

def load_drkg_triples() -> Tuple[
    List[Tuple[str, str]],   # positives: (compound_entity, disease_entity)
    Set[str],                # all compound entities
    Set[str],                # all disease entities
    Set[Tuple[str, str]],    # all positive pairs (for negative exclusion)
]:
    if not DRKG_TSV.exists():
        raise FileNotFoundError(
            f"drkg.tsv not found at {DRKG_TSV}.\n"
            "Run scripts/setup_drkg.py first (it downloads and extracts it)."
        )

    positives: List[Tuple[str, str]] = []
    all_compounds: Set[str] = set()
    all_diseases:  Set[str] = set()
    positive_set:  Set[Tuple[str, str]] = set()
    skip_set:      Set[Tuple[str, str]] = set()

    logger.info(f"Scanning {DRKG_TSV} ({DRKG_TSV.stat().st_size/1e6:.0f} MB) ...")
    with open(DRKG_TSV, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            h, rel, t = parts

            # Track all compound and disease entities
            if h.startswith("Compound::DB"):
                all_compounds.add(h)
            if t.startswith("Disease::MESH:"):
                all_diseases.add(t)

            if rel in POSITIVE_RELATIONS:
                if h.startswith("Compound::DB") and t.startswith("Disease::MESH:"):
                    positives.append((h, t))
                    positive_set.add((h, t))

            if rel in SKIP_RELATIONS:
                if h.startswith("Compound::DB") and t.startswith("Disease::MESH:"):
                    skip_set.add((h, t))

    # Remove contraindications from positives (shouldn't happen but be safe)
    positives = [(h, t) for h, t in positives if (h, t) not in skip_set]
    positive_set -= skip_set

    logger.info(f"  Positives: {len(positives):,} pairs")
    logger.info(f"  Compounds: {len(all_compounds):,} unique")
    logger.info(f"  Diseases:  {len(all_diseases):,} unique")
    return positives, all_compounds, all_diseases, positive_set


def sample_negatives(
    positives: List[Tuple[str, str]],
    all_compounds: Set[str],
    all_diseases: Set[str],
    positive_set: Set[Tuple[str, str]],
    ratio: float = 1.0,
    seed: int = 42,
) -> List[Tuple[str, str]]:
    """
    Sample random compound-disease pairs that are NOT in the positive set.
    ratio=1.0 gives 1:1 positive:negative balance.
    """
    rng = random.Random(seed)
    compounds_list = sorted(all_compounds)
    diseases_list  = sorted(all_diseases)
    n_needed = int(len(positives) * ratio)
    negatives: List[Tuple[str, str]] = []

    attempts = 0
    max_attempts = n_needed * 20
    while len(negatives) < n_needed and attempts < max_attempts:
        h = rng.choice(compounds_list)
        t = rng.choice(diseases_list)
        if (h, t) not in positive_set:
            negatives.append((h, t))
        attempts += 1

    logger.info(f"  Negatives: {len(negatives):,} pairs sampled")
    return negatives


# ---------------------------------------------------------------------------
# Convert DRKG entities to human-readable names
# ---------------------------------------------------------------------------

def entity_to_name(entity: str, reverse_drug: Dict, reverse_disease: Dict) -> str:
    """Best-effort entity → human name. Falls back to entity ID if unknown."""
    if entity in reverse_drug:
        return reverse_drug[entity]
    if entity in reverse_disease:
        return reverse_disease[entity]
    # Strip prefix: "Compound::DB00203" -> "db00203", "Disease::MESH:D001943" -> "D001943"
    return entity.split("::")[-1].lower()


# ---------------------------------------------------------------------------
# Feature vector generation (5-feature mock, label-conditioned)
# ---------------------------------------------------------------------------

def to_feature_record(
    drug_name: str, disease_name: str, label: int,
    drug_entity: str, disease_entity: str, source: str
) -> Dict:
    """
    Attach a SYNTHETIC 5-feature vector to a real drug-disease pair.

    No agent is run. Each feature is sampled from a range chosen by the label, so
    positives and negatives are separable by construction and any classifier fitted
    on this reproduces the ranges below rather than learning anything about drugs.

    Kept only so the pipeline has a shape-compatible artifact to load. Anything
    trained on it is quarantined by META_LEARNER_TRUSTED (ml/ml_scoring_layer.py).
    Replace this with a real agent harvest before trusting the meta-learner.
    """
    import random as _random
    rng = _random.Random(hash(drug_entity + disease_entity) & 0x7FFFFFFF)
    if label == 1:
        clinical   = rng.uniform(0.40, 1.00)
        safety     = rng.uniform(0.60, 1.00)
        literature = rng.uniform(0.50, 0.90)
        molecular  = rng.uniform(0.20, 0.80)
        patent     = rng.uniform(0.70, 1.00)
    else:
        clinical   = rng.uniform(0.00, 0.30)
        safety     = rng.uniform(0.30, 0.70)
        literature = rng.uniform(0.10, 0.40)
        molecular  = rng.uniform(0.00, 0.15)
        patent     = rng.uniform(0.50, 1.00)
    return {
        "drug":         drug_name,
        "disease":      disease_name,
        "drug_entity":  drug_entity,
        "dis_entity":   disease_entity,
        "label":        label,
        "source":       source,
        "features":     [clinical, safety, literature, molecular, patent],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load DRKG positives ---
    print("\n[1/4] Extracting treatment pairs from DRKG ...")
    positives, all_compounds, all_diseases, positive_set = load_drkg_triples()

    # --- Sample negatives ---
    print("\n[2/4] Sampling negatives (1:1 ratio) ...")
    negatives = sample_negatives(
        positives, all_compounds, all_diseases, positive_set, ratio=1.0
    )

    # --- Build name maps ---
    print("\n[3/4] Building ground truth dataset ...")
    reverse_drug    = _build_reverse_drug_map()
    reverse_disease = _build_reverse_disease_map()

    all_pairs = []
    for h, t in positives:
        all_pairs.append({
            "drug":        entity_to_name(h, reverse_drug, reverse_disease),
            "disease":     entity_to_name(t, reverse_drug, reverse_disease),
            "drug_entity": h,
            "dis_entity":  t,
            "label":       1,
            "source":      "drkg_treatment",
        })
    for h, t in negatives:
        all_pairs.append({
            "drug":        entity_to_name(h, reverse_drug, reverse_disease),
            "disease":     entity_to_name(t, reverse_drug, reverse_disease),
            "drug_entity": h,
            "dis_entity":  t,
            "label":       0,
            "source":      "drkg_negative_sample",
        })

    pos = sum(1 for p in all_pairs if p["label"] == 1)
    neg = sum(1 for p in all_pairs if p["label"] == 0)
    print(f"  Total: {len(all_pairs):,} pairs  ({pos:,} positive, {neg:,} negative)")

    # Save ground truth
    gt_path = DATA_DIR / "ground_truth.json"
    with open(gt_path, "w") as f:
        json.dump(all_pairs, f)
    print(f"  Saved: {gt_path}")

    # --- Build feature vectors ---
    print("\n[4/4] Generating 5-feature vectors and retraining meta-learner ...")
    print("  *** WARNING: these feature vectors are SYNTHETIC (label-conditioned")
    print("      random draws, no agent is run). The resulting meta-learner is")
    print("      quarantined by META_LEARNER_TRUSTED and cannot affect any score.")
    training_records = [
        to_feature_record(
            p["drug"], p["disease"], p["label"],
            p["drug_entity"], p["dis_entity"], p["source"]
        )
        for p in all_pairs
    ]

    td_path = DATA_DIR / "training_data.json"
    with open(td_path, "w") as f:
        json.dump(training_records, f)
    print(f"  Saved: {td_path}  ({len(training_records):,} records)")

    # Retrain meta-learner
    try:
        from ml.ml_scoring_layer import MLScoringLayer
        ml = MLScoringLayer()
        ml.train_meta_learner(training_records)
        print(f"  [OK] Meta-learner retrained on {len(training_records):,} DRKG-derived pairs "
              f"with SYNTHETIC features — not usable for scoring")
    except Exception as e:
        print(f"  [FAIL] Meta-learner training error: {e}")
        sys.exit(1)

    # Spot check
    print("\n  Sample positives:")
    for p in [r for r in all_pairs if r["label"] == 1][:5]:
        print(f"    {p['drug']:<20} -> {p['disease']}")
    print("\n  Sample negatives:")
    for p in [r for r in all_pairs if r["label"] == 0][:5]:
        print(f"    {p['drug']:<20} -> {p['disease']}")

    print(f"\nDone. Run scripts/benchmark.py to evaluate.\n")


def _build_reverse_drug_map():
    from ml.rotate_scorer import DRUG_TO_DRKG
    return {v: k for k, v in DRUG_TO_DRKG.items()}

def _build_reverse_disease_map():
    from ml.rotate_scorer import DISEASE_TO_DRKG
    return {v: k for k, v in DISEASE_TO_DRKG.items()}


if __name__ == "__main__":
    main()
