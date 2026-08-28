"""
Phase 5: Benchmark the hybrid ML system.

Two evaluation protocols:

[A] KG Link Prediction (meaningful — uses real DRKG TransE scores)
    - Split DRUGBANK::treats triples 80/20 (train/test)
    - Score each test triple vs 50 random drug-disease negatives
    - Metrics: Hits@1, Hits@5, Hits@10, MRR
    - Baseline: random scoring → Hits@10 ≈ 0.10, MRR ≈ 0.05

[B] Classification AUROC/AUPRC (honest note about mock features)
    - Uses mock agent features (label-conditioned, AUROC will be high by design)
    - Reported only to validate the meta-learner wiring, NOT as a real benchmark
    - Real AUROC requires running agents on all pairs (slow, needs API keys)

Published DRKG baselines (from Ioannidis et al. 2020, Table 2):
    TransE_l2:  Hits@10 = 0.495, MRR = 0.224  (on full DRKG test split)

Usage (from agent_only/):
  python scripts/benchmark.py
"""

import os
import sys
import json
import math
import random
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set

logging.basicConfig(level=logging.WARNING, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

DATA_DIR = AGENT_ROOT / "data"
DRKG_TSV = DATA_DIR / "drkg.tsv"

POSITIVE_RELATIONS = {
    "DRUGBANK::treats::Compound:Disease",
    "Hetionet::CtD::Compound:Disease",
    "GNBR::T::Compound:Disease",
}

# Hetionet uses Disease::DOID:, DRUGBANK/GNBR use Disease::MESH:
# Compound prefix is Compound::DB (DrugBank) or Compound::MESH (GNBR)
COMPOUND_PREFIXES = ("Compound::DB", "Compound::MESH:")
DISEASE_PREFIXES  = ("Disease::MESH:", "Disease::DOID:")

# Published DRKG baselines from the paper (Ioannidis et al., 2020)
PUBLISHED_BASELINES = {
    "DRKG TransE_l2 (paper)":  {"hits_at_1": 0.207, "hits_at_5": 0.403,
                                 "hits_at_10": 0.495, "mrr": 0.224},
    "PREDICT (Gottlieb 2011)": {"auroc": 0.900, "auprc": 0.832,
                                 "hits_at_10": None, "mrr": None},
    "TxGNN (Huang 2023)":      {"auroc": 0.929, "auprc": 0.892,
                                 "hits_at_10": None, "mrr": None},
}


# ---------------------------------------------------------------------------
# Protocol A: KG Link Prediction (real scores)
# ---------------------------------------------------------------------------

def _is_compound(e: str) -> bool:
    return e.startswith(COMPOUND_PREFIXES)

def _is_disease(e: str) -> bool:
    return e.startswith(DISEASE_PREFIXES)

def load_treatment_triples() -> Tuple[List[Tuple[str, str]], Set[str], Set[str], Set[Tuple[str,str]]]:
    """Load all treatment triples from DRKG, return (positives, compounds, diseases, pos_set)."""
    if not DRKG_TSV.exists():
        raise FileNotFoundError(f"drkg.tsv not found. Run scripts/setup_drkg.py first.")

    positives = []
    all_compounds: Set[str] = set()
    all_diseases:  Set[str] = set()
    positive_set:  Set[Tuple[str, str]] = set()

    with open(DRKG_TSV, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            h, rel, t = parts
            if _is_compound(h):
                all_compounds.add(h)
            if _is_disease(t):
                all_diseases.add(t)
            if rel in POSITIVE_RELATIONS:
                if _is_compound(h) and _is_disease(t):
                    positives.append((h, t))
                    positive_set.add((h, t))

    return positives, all_compounds, all_diseases, positive_set


def _transE_score_raw(entity_emb, relation_emb, h_id: int, r_id: int, t_id: int,
                      bias: float = 10.0) -> float:
    import numpy as np
    h = entity_emb[h_id]
    r = relation_emb[r_id]
    t = entity_emb[t_id]
    dist = float(np.linalg.norm(h + r - t))
    return 1.0 / (1.0 + math.exp(dist - bias))


def load_triples_by_relation() -> Dict[str, List[Tuple[str, str]]]:
    """Load all Compound→Disease triples grouped by relation type."""
    if not DRKG_TSV.exists():
        raise FileNotFoundError(f"drkg.tsv not found. Run scripts/setup_drkg.py first.")

    by_relation: Dict[str, List[Tuple[str, str]]] = {}
    all_compounds: Set[str] = set()
    all_diseases:  Set[str] = set()

    with open(DRKG_TSV, encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            h, rel, t = parts
            if not _is_compound(h):
                continue
            if not _is_disease(t):
                continue
            all_compounds.add(h)
            all_diseases.add(t)
            if rel not in by_relation:
                by_relation[rel] = []
            by_relation[rel].append((h, t))

    by_relation["__compounds__"] = list(all_compounds)  # type: ignore
    by_relation["__diseases__"]  = list(all_diseases)   # type: ignore
    return by_relation


def run_kg_link_prediction(
    drkg,
    n_negatives_per_positive: int = 76,   # all other DOID diseases (77 total - 1)
    seed: int = 42,
) -> Dict:
    """
    Protocol A: Within-namespace discrimination test.

    IMPORTANT — CLOSED-WORLD NOTE:
      The DRKG TransE_l2 embeddings were trained on ALL 5.87M DRKG triples,
      including Hetionet::CtD. Evaluating on any DRKG triple tests recall,
      not generalisation. Expect inflated Hits@K vs published numbers.

    Setup:
      - Test set: ALL 755 Hetionet::CtD triples (Disease::DOID: namespace)
      - Negatives: other Disease::DOID: entities this drug has NO Hetionet link to
        (same namespace → avoids trivial DOID-vs-MESH domain bias)
      - Candidates ≤ 77 total DOID diseases (n-way = min(77, n_neg+1))

    Published DRKG numbers (Ioannidis 2020) use a random held-out split
    across ALL 107 relation types with true train/test separation — a much
    harder task that we cannot reproduce without retraining.
    """
    import numpy as np

    print(f"  Loading DRKG triples by relation ...")
    by_rel = load_triples_by_relation()
    by_rel.pop("__diseases__", None)
    by_rel.pop("__compounds__", None)

    hetionet = by_rel.get("Hetionet::CtD::Compound:Disease", [])
    all_positive_set = set()
    for triples in by_rel.values():
        for pair in triples:
            all_positive_set.add(tuple(pair))

    # Collect all DOID disease entities present in Hetionet CtD
    doid_diseases = sorted({t for _, t in hetionet if "DOID" in t})
    print(f"  Test pairs (Hetionet CtD): {len(hetionet)}")
    print(f"  DOID disease candidates:   {len(doid_diseases)}")

    rng = random.Random(seed)
    entity_to_id  = drkg.entity_to_id
    rel_to_id     = drkg.relation_to_id
    entity_emb    = drkg.entity_emb
    relation_emb  = drkg.relation_emb

    # IDs for the three scoring relations
    score_rel_ids = [rel_to_id[r] for r in drkg.TREATS_RELATIONS if r in rel_to_id]
    if not score_rel_ids:
        logger.error("No treatment relations found in DRKG")
        return {}

    def score_pair(h_id: int, t_id: int) -> float:
        scores = [_transE_score_raw(entity_emb, relation_emb, h_id, r_id, t_id)
                  for r_id in score_rel_ids]
        return max(scores)

    # Build per-drug true-disease sets (Hetionet CtD)
    drug_to_doid: Dict[str, Set[str]] = {}
    for h, t in hetionet:
        drug_to_doid.setdefault(h, set()).add(t)

    ranks = []
    oov   = 0
    for h_entity, t_entity in hetionet:
        h_id = entity_to_id.get(h_entity)
        t_id = entity_to_id.get(t_entity)
        if h_id is None or t_id is None:
            oov += 1
            continue

        # Negatives: DOID diseases NOT connected to this drug in Hetionet
        neg_pool = [d for d in doid_diseases
                    if d not in drug_to_doid.get(h_entity, set()) and d in entity_to_id]
        neg_sample = neg_pool[:n_negatives_per_positive]
        if not neg_sample:
            continue

        true_score = score_pair(h_id, t_id)
        neg_scores = [score_pair(h_id, entity_to_id[d]) for d in neg_sample]
        rank = 1 + sum(1 for s in neg_scores if s >= true_score)
        ranks.append(rank)

    if not ranks:
        return {}

    n_cands = len(neg_sample) + 1
    return {
        "eval_protocol":  "within-DOID-namespace (Hetionet CtD, closed-world recall)",
        "closed_world":   True,
        "citable":        False,
        "citation_warning": (
            "NOT EVIDENCE OF DISCOVERY PERFORMANCE. The embeddings were trained on "
            "the same Hetionet::CtD edges used here as the test set, so this measures "
            "recall of memorised triples. It is not comparable to the published DRKG "
            "numbers, which use a held-out split. A time-split evaluation (train on "
            "edges before a cutoff, test on pairs established after) is required "
            "before any figure here can be quoted. See REPORT.md §6.1."
        ),
        "n_evaluated":    len(ranks),
        "n_oov":          oov,
        "n_candidates":   n_cands,
        "n_way_ranking":  n_cands,
        "hits_at_1":      round(sum(1 for r in ranks if r <= 1)  / len(ranks), 4),
        "hits_at_5":      round(sum(1 for r in ranks if r <= 5)  / len(ranks), 4),
        "hits_at_10":     round(sum(1 for r in ranks if r <= 10) / len(ranks), 4),
        "mrr":            round(sum(1.0 / r for r in ranks) / len(ranks), 4),
    }


# ---------------------------------------------------------------------------
# Protocol B: Classification with pure DRKG scores
# ---------------------------------------------------------------------------

def run_classification_eval(drkg, n_samples: int = 755, seed: int = 42) -> Dict:
    """
    Protocol B: AUROC/AUPRC using raw DRKG TransE scores, cross-source.
    Positive = Hetionet::CtD triples (all 755 — independent of GNBR/DrugBank).
    Negative = random compound-disease pairs not in ANY positive relation.
    Scoring: max over all three treatment relations.

    IMPORTANT — CLOSED-WORLD, LIKE PROTOCOL A:
      The positives are DRKG triples the embeddings were trained on, so a near-1.0
      AUROC measures memorisation, not predictive skill. Random negatives make it
      easier still: they are mostly implausible pairs any embedding separates.
      These numbers are NOT comparable to PREDICT or TxGNN, which report held-out
      splits, and must not be cited as evidence of discovery performance.
    """
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
    except ImportError:
        logger.error("scikit-learn not installed")
        return {}

    by_rel = load_triples_by_relation()
    all_diseases  = set(by_rel.pop("__diseases__"))
    all_compounds = set(by_rel.pop("__compounds__"))
    all_positive_set = set()
    for triples in by_rel.values():
        for pair in triples:
            all_positive_set.add(tuple(pair))

    hetionet = by_rel.get("Hetionet::CtD::Compound:Disease", [])
    rng = random.Random(seed)
    rng.shuffle(hetionet)
    test_pos = hetionet[:n_samples]

    # Sample negatives
    compounds_list = sorted(all_compounds)
    diseases_list  = sorted(all_diseases)
    negatives = []
    attempts = 0
    while len(negatives) < len(test_pos) and attempts < len(test_pos) * 20:
        h = rng.choice(compounds_list)
        t = rng.choice(diseases_list)
        if (h, t) not in all_positive_set:
            negatives.append((h, t))
        attempts += 1

    entity_to_id = drkg.entity_to_id
    rel_to_id    = drkg.relation_to_id
    score_rel_ids = [rel_to_id[r] for r in drkg.TREATS_RELATIONS if r in rel_to_id]

    def max_score(h_id: int, t_id: int) -> float:
        return max(_transE_score_raw(drkg.entity_emb, drkg.relation_emb, h_id, r_id, t_id)
                   for r_id in score_rel_ids)

    y_true, y_score = [], []
    for h_entity, t_entity in test_pos:
        h_id = entity_to_id.get(h_entity)
        t_id = entity_to_id.get(t_entity)
        if h_id is not None and t_id is not None:
            y_true.append(1)
            y_score.append(max_score(h_id, t_id))

    for h_entity, t_entity in negatives:
        h_id = entity_to_id.get(h_entity)
        t_id = entity_to_id.get(t_entity)
        if h_id is not None and t_id is not None:
            y_true.append(0)
            y_score.append(max_score(h_id, t_id))

    if not y_true or sum(y_true) == 0:
        return {}

    return {
        "eval_protocol": "cross-source (Hetionet CtD as positives, random negatives)",
        "closed_world": True,
        "citable":      False,
        "citation_warning": (
            "NOT EVIDENCE OF DISCOVERY PERFORMANCE. Positives are training edges and "
            "negatives are random pairs, so this measures memorisation against an "
            "easy contrast. Not comparable to the PREDICT / TxGNN AUROCs listed "
            "alongside it, which use held-out splits. See REPORT.md §6.1."
        ),
        "n_pairs":  len(y_true),
        "auroc":    round(float(roc_auc_score(y_true, y_score)),  4),
        "auprc":    round(float(average_precision_score(y_true, y_score)), 4),
    }


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def print_kg_results(results: Dict, label: str = "DRKG TransE_l2 (ours)") -> None:
    print(f"\n{'='*65}")
    print("  KG Link Prediction Results (Protocol A)")
    print(f"{'='*65}")
    print(f"  {'Model':<30}  Hits@1   Hits@5  Hits@10     MRR")
    print(f"  {'-'*60}")

    # Published baseline
    b = PUBLISHED_BASELINES["DRKG TransE_l2 (paper)"]
    print(f"  {'DRKG TransE_l2 (paper)':<30}  "
          f"{b['hits_at_1']:.4f}  {b['hits_at_5']:.4f}  "
          f"{b['hits_at_10']:.4f}  {b['mrr']:.4f}  (published, full test split)")

    # Our results
    if results:
        print(f"  {label:<30}  "
              f"{results.get('hits_at_1',0):.4f}  "
              f"{results.get('hits_at_5',0):.4f}  "
              f"{results.get('hits_at_10',0):.4f}  "
              f"{results.get('mrr',0):.4f}  "
              f"(n={results.get('n_evaluated',0)}, "
              f"{results.get('n_candidates',0)}-way ranking)")
    print(f"  {'-'*60}")
    print(f"  NOT COMPARABLE to the published row above. Ours ranks "
          f"{results.get('n_candidates',0)} candidates (paper: all entities) AND "
          f"tests on training edges.")
    print(f"  Treat as a wiring sanity-check only — see REPORT.md §6.1.")


def print_classification_results(results: Dict) -> None:
    print(f"\n{'='*65}")
    print("  Classification Results (Protocol B — pure DRKG scores)")
    print(f"{'='*65}")
    print(f"  {'Model':<30}  AUROC    AUPRC")
    print(f"  {'-'*45}")

    for name, b in PUBLISHED_BASELINES.items():
        if "auroc" in b and b["auroc"] is not None:
            print(f"  {name:<30}  {b['auroc']:.4f}  {b['auprc']:.4f}  (published)")

    if results:
        print(f"  {'DRKG TransE_l2 (ours)':<30}  "
              f"{results.get('auroc',0):.4f}  "
              f"{results.get('auprc',0):.4f}  "
              f"(n={results.get('n_pairs',0)} pairs, raw TransE scores)")
    print(f"  {'-'*45}")
    print(f"  NOT COMPARABLE to the published rows: ours scores training edges")
    print(f"  against random negatives. See REPORT.md §6.1.")


# ---------------------------------------------------------------------------
# Qualitative spot-checks
# ---------------------------------------------------------------------------

SPOT_CHECKS = [
    # (drug, disease, label)  — label: + = known treatment, - = known non-treatment
    ("metformin",    "type 2 diabetes",              "+"),
    ("metformin",    "tuberculosis",                 "-"),
    ("imatinib",     "chronic myeloid leukemia",     "+"),
    ("imatinib",     "hypertension",                 "-"),
    ("thalidomide",  "multiple myeloma",             "+"),
    ("methotrexate", "rheumatoid arthritis",         "+"),
    ("sildenafil",   "erectile dysfunction",         "+"),
    ("sildenafil",   "pulmonary arterial hypertension", "?"),  # real but missing in DRKG
]

def run_spot_checks(drkg) -> None:
    print(f"\n{'='*65}")
    print("  Qualitative Spot-Checks (+known treatment, -non-treatment, ?data gap)")
    print(f"{'='*65}")
    print(f"  {'Drug':<18} {'Disease':<35} {'Score':>6}  Label")
    print(f"  {'-'*65}")
    for drug, disease, label in SPOT_CHECKS:
        score = drkg.score(drug, disease)
        in_v  = drkg.in_vocab(drug, disease)
        vocab_tag = "" if in_v else " [OOV]"
        print(f"  {drug:<18} {disease:<35} {score:.4f}  {label}{vocab_tag}")
    print()
    print("  Note: sildenafil->PAH scored low because DRKG's DrugBank data")
    print("  captured only the ED indication (Revatio approval came later).")
    print("  This is the exact use case for the full 5-agent ensemble.")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  Drug Repurposing Benchmark — Phase 5")
    print("=" * 65)

    # Load DRKG
    print("\n[1/4] Loading DRKG ...")
    try:
        from ml.rotate_scorer import DRKGScorer
        drkg = DRKGScorer()
        if not drkg.available:
            print("  DRKG not available. Run scripts/setup_drkg.py first.")
            sys.exit(1)
        print(f"  DRKG loaded: {len(drkg.entity_to_id):,} entities")
    except Exception as e:
        print(f"  DRKG load error: {e}")
        sys.exit(1)

    # Protocol A: KG link prediction
    print("\n[2/4] Protocol A: Within-DOID-namespace discrimination ...")
    kg_results = run_kg_link_prediction(drkg)
    print_kg_results(kg_results)

    # Protocol B: Classification (pure KG scores, honest)
    print("\n[3/4] Protocol B: Classification AUROC/AUPRC (raw DRKG TransE scores) ...")
    cls_results = run_classification_eval(drkg, n_samples=755)
    print_classification_results(cls_results)

    # Spot-checks
    print("\n[4/4] Qualitative spot-checks ...")
    run_spot_checks(drkg)

    # Interpretation
    print(f"\n{'='*65}")
    print("  Interpretation")
    print(f"{'='*65}")
    print("  CLOSED-WORLD NOTICE:")
    print("  The DRKG TransE_l2 embeddings were trained on ALL 5.87M triples,")
    print("  including every treatment relation evaluated here. Scores reflect")
    print("  recall of training data, not generalisation to unseen pairs.")
    print()
    print("  Published DRKG Hits@10=0.495 / MRR=0.224 used proper held-out")
    print("  splits across all 107 relation types — a harder task we cannot")
    print("  reproduce without retraining from scratch.")
    print()
    if kg_results:
        h10 = kg_results.get("hits_at_10", 0)
        mrr = kg_results.get("mrr", 0)
        n_w = kg_results.get("n_candidates", 0)
        print(f"  Protocol A ({n_w}-way, within-DOID): Hits@10={h10:.4f}, MRR={mrr:.4f}")
        print(f"    High scores expected (closed-world). Use as wiring sanity-check only.")
    if cls_results:
        auroc = cls_results.get("auroc", 0)
        auprc = cls_results.get("auprc", 0)
        print(f"  Protocol B (AUROC/AUPRC, closed-world): {auroc:.4f} / {auprc:.4f}")
        print(f"    Also closed-world. Do NOT compare against PREDICT (0.900) or")
        print(f"    TxGNN (0.929) — those are held-out splits, this is not.")
    print()
    print("  NEITHER PROTOCOL'S NUMBERS MAY BE CITED as evidence of discovery")
    print("  performance. The missing experiment is a time-split: train on edges")
    print("  known before a cutoff, test on drug-disease pairs established after.")
    print("  GNBR's ~2017 corpus vintage supplies a natural boundary.")
    print()
    print("  For production use:")
    print("    The DRKG score is one signal in the 5-agent ensemble.")
    print("    Novel repurposing candidates are pairs NOT already in DRKG.")

    # Save results
    out = {
        "_WARNING": (
            "THESE NUMBERS ARE NOT CITABLE. Both protocols are closed-world: the "
            "DRKG TransE_l2 embeddings were trained on the same treatment edges used "
            "here as test data, so the metrics measure recall of memorised triples, "
            "not discovery performance. They are NOT comparable to the "
            "published_baselines in this file, which use held-out splits. Required "
            "before any figure here can be quoted: a time-split evaluation (train on "
            "edges known before a cutoff, test on pairs established after; GNBR's "
            "~2017 corpus vintage gives a natural boundary). See REPORT.md §6.1."
        ),
        "citable": False,
        "protocol_A_kg_link_prediction": kg_results,
        "protocol_B_classification":     cls_results,
        "published_baselines":           PUBLISHED_BASELINES,
    }
    out_path = DATA_DIR / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Full results saved to {out_path}")
    print()


if __name__ == "__main__":
    main()
