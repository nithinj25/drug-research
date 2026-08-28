"""
Test the ABC (drug->gene->disease) discovery path and its merge with Open Targets.

Covers the two pieces that turn the KG from a verifier into a generator:
  1. MechanisticExplainer.discover_diseases() — enumerates candidates
  2. MasterAgent._merge_kg_candidates()      — interleaves them with Open Targets

Neither needs network or the ML stack; only data/drkg.tsv and
data/entity_maps.json (build the latter with scripts/build_entity_maps.py).

Usage (from agent_only/):
    python scripts/test_kg_discovery.py
"""

import logging
import sys
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1]
if str(AGENT_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENT_ROOT))

logging.basicConfig(level=logging.WARNING, format="%(levelname)s  %(message)s")


class _StubProfile:
    """Minimal stand-in for DrugProfilerAgent output."""

    def __init__(self, targets, approved):
        self.known_targets = [{"target_gene_symbol": s} for s in targets]
        self.approved_indications = approved


class _StubAgent:
    """_merge_kg_candidates only touches self.ml_scoring_layer."""
    ml_scoring_layer = None


def test_discovery(explainer) -> bool:
    print("\n" + "=" * 78)
    print("TEST 1: discover_diseases() generates candidates")
    print("=" * 78)

    ok = True
    for drug in ["sildenafil", "auranofin", "metformin"]:
        hits = explainer.discover_diseases(drug, min_bridging_genes=2, max_results=5)
        print(f"\n  {drug}: {len(hits)} candidates")
        if not hits:
            print("    FAIL: expected at least one candidate")
            ok = False
            continue
        for h in hits:
            genes = ", ".join(g["gene_label"].split(" (")[0] for g in h["genes"][:3])
            print(f"    p={h['p_value']:.2e}  {h['fold_enrichment']:6.1f}x  "
                  f"{h['n_bridging_genes']:2d} genes  {h['disease_name'][:38]:38} [{genes}]")

        for h in hits:
            if h["is_known"]:
                print(f"    FAIL: known indication leaked through: {h['disease_name']}")
                ok = False
            if h["p_value"] > 0.05:
                print(f"    FAIL: p-value above cutoff: {h['p_value']}")
                ok = False
    return ok


def test_novelty_filter(explainer) -> bool:
    print("\n" + "=" * 78)
    print("TEST 2: exclude_known actually removes known indications")
    print("=" * 78)

    with_known = explainer.discover_diseases(
        "metformin", min_bridging_genes=2, exclude_known=False, max_results=500)
    without = explainer.discover_diseases(
        "metformin", min_bridging_genes=2, exclude_known=True, max_results=500)

    n_known = sum(1 for h in with_known if h["is_known"])
    print(f"  exclude_known=False -> {len(with_known)} candidates ({n_known} known)")
    print(f"  exclude_known=True  -> {len(without)} candidates")

    if n_known == 0:
        print("  WARN: no known indications in range — filter not exercised")
        return True
    if len(without) >= len(with_known):
        print("  FAIL: filter removed nothing")
        return False
    if any(h["is_known"] for h in without):
        print("  FAIL: known indication survived the filter")
        return False
    print(f"  OK: {n_known} known indications removed")
    return True


def test_merge() -> bool:
    print("\n" + "=" * 78)
    print("TEST 3: _merge_kg_candidates() interleaves and dedupes")
    print("=" * 78)

    from agents.indication_discovery_agent import DiseaseCandidate
    from agents.master_agent import MasterAgent

    # One Open Targets candidate deliberately overlaps a likely KG hit so the
    # "both" path gets exercised; the rest should stay Open Targets-only.
    ot = [
        DiseaseCandidate("Osteosarcoma", "EFO_0000637", 0.71, ["CDKN1A"], {}),
        DiseaseCandidate("Alzheimer Disease", "EFO_0000249", 0.55, ["APP"], {}),
    ]
    profile = _StubProfile(["PRKAA1", "CDKN1A"], ["Type 2 Diabetes Mellitus"])

    merged = MasterAgent._merge_kg_candidates(
        _StubAgent(), "metformin", profile, ot)

    by_source = {}
    for c in merged:
        by_source.setdefault(c.source, []).append(c.disease_name)

    print(f"  merged total: {len(merged)}")
    for src, names in sorted(by_source.items()):
        print(f"    {src:12} {len(names):3d}  e.g. {', '.join(names[:3])}")

    ok = True
    if len(merged) <= len(ot):
        print("  FAIL: merge added no KG candidates")
        ok = False
    if "kg_abc" not in by_source:
        print("  FAIL: no kg_abc-sourced candidates present")
        ok = False
    ranks = [c.rank for c in merged]
    if ranks != list(range(1, len(merged) + 1)):
        print(f"  FAIL: ranks not contiguous from 1: {ranks[:10]}")
        ok = False
    for c in merged:
        if c.source == "kg_abc" and not c.discovery_evidence:
            print(f"  FAIL: kg_abc candidate missing evidence: {c.disease_name}")
            ok = False
    if ok:
        print("  OK: interleaved, ranked, evidence attached")
    return ok


def main() -> int:
    from ml.mechanistic_explainer import MechanisticExplainer, ENTITY_MAPS_JSON

    if not ENTITY_MAPS_JSON.exists():
        print(f"entity_maps.json missing — run: python scripts/build_entity_maps.py")
        return 1

    print("Loading DRKG (this takes ~30s)...")
    explainer = MechanisticExplainer()
    if not explainer.ready:
        print("FAIL: DRKG not loaded — run scripts/setup_drkg.py")
        return 1

    results = [
        ("discovery", test_discovery(explainer)),
        ("novelty filter", test_novelty_filter(explainer)),
        ("merge", test_merge()),
    ]

    print("\n" + "=" * 78)
    failed = [name for name, ok in results if not ok]
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("=" * 78)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
