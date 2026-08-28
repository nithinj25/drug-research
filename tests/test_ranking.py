"""
Candidate ranking: score transform and total order.

Regression tests for the saturating display score. `min(1, -log10(p)/10)` mapped
every candidate with p <= 1e-10 to exactly 1.000, so the strongest candidates —
the ones that matter most — were mutually unrankable and precision@k was
undefined among them.
"""
import math

import pytest

from agents.indication_discovery_agent import DiseaseCandidate
from agents.master_agent import _is_unresolved_disease_name, _squash_qvalue


def _kg(name, q, p=None, fold=1.0, n_genes=2, specificity=0.5):
    return DiseaseCandidate(
        disease_name=name,
        disease_id=f"Disease::MESH:{name[:4]}",
        mechanistic_score=round(_squash_qvalue(q), 3),
        linking_targets=[],
        target_scores={},
        source="kg_abc",
        q_value=q,
        p_value=p if p is not None else q / 10,
        fold_enrichment=fold,
        n_bridging_genes=n_genes,
        specificity=specificity,
    )


def _ot(name, score):
    return DiseaseCandidate(
        disease_name=name,
        disease_id="EFO_0000001",
        mechanistic_score=score,
        linking_targets=[],
        target_scores={},
        source="opentargets",
    )


# ---------------------------------------------------------------------------
# Score transform
# ---------------------------------------------------------------------------

def test_squash_is_bounded():
    for q in [1.0, 0.05, 1e-4, 1e-10, 1e-50, 1e-300, 0.0]:
        assert 0.0 <= _squash_qvalue(q) <= 1.0


def test_squash_is_strictly_increasing_past_the_old_ceiling():
    """The old form was flat at 1.000 for everything below 1e-10."""
    qs = [1e-10, 1e-12, 1e-20, 1e-40, 1e-80, 1e-150]
    scores = [_squash_qvalue(q) for q in qs]
    for a, b in zip(scores, scores[1:]):
        assert b > a, "score must keep separating strong candidates"


def test_squash_never_reaches_exactly_one_in_practice():
    assert _squash_qvalue(1e-100) < 1.0


def test_squash_handles_zero_without_domain_error():
    # hypergeometric_sf can underflow to exactly 0.0 for strong enrichments.
    assert _squash_qvalue(0.0) == pytest.approx(1.0, abs=1e-9)


def test_old_transform_saturated_but_new_one_does_not():
    old = lambda p: min(1.0, -math.log10(max(p, 1e-300)) / 10.0)
    assert old(1e-10) == old(1e-50) == 1.0          # the defect
    assert _squash_qvalue(1e-10) != _squash_qvalue(1e-50)


# ---------------------------------------------------------------------------
# Total order
# ---------------------------------------------------------------------------

def test_identical_display_scores_still_rank_deterministically():
    """The metformin case: four candidates that all displayed as 1.000."""
    cands = [
        _kg("Osteosarcoma", 1e-30, fold=8.2, n_genes=32),
        _kg("Liver Neoplasms", 1e-30, fold=9.9, n_genes=45),
        _kg("Ovarian Neoplasms", 1e-30, fold=8.2, n_genes=45),
    ]
    assert len({c.mechanistic_score for c in cands}) == 1, "fixture must share a display score"

    ordered = [c.disease_name for c in sorted(cands, key=lambda c: c.sort_key())]
    assert ordered == ["Liver Neoplasms", "Ovarian Neoplasms", "Osteosarcoma"]


def test_sort_is_stable_across_input_permutations():
    import itertools

    base = [
        _kg("A", 1e-20, fold=5.0, n_genes=10),
        _kg("B", 1e-20, fold=5.0, n_genes=10),
        _kg("C", 1e-5, fold=9.0, n_genes=40),
    ]
    expected = [c.disease_name for c in sorted(base, key=lambda c: c.sort_key())]
    for perm in itertools.permutations(base):
        got = [c.disease_name for c in sorted(perm, key=lambda c: c.sort_key())]
        assert got == expected


def test_lower_qvalue_ranks_first():
    cands = [_kg("weak", 0.04), _kg("strong", 1e-18)]
    assert sorted(cands, key=lambda c: c.sort_key())[0].disease_name == "strong"


def test_name_is_the_final_tiebreak():
    a = _kg("Zebra disease", 1e-9, fold=3.0, n_genes=5, specificity=0.5)
    b = _kg("Alpha disease", 1e-9, fold=3.0, n_genes=5, specificity=0.5)
    a.p_value = b.p_value = 1e-11
    assert sorted([a, b], key=lambda c: c.sort_key())[0].disease_name == "Alpha disease"


def test_opentargets_candidates_rank_among_themselves():
    cands = [_ot("low", 0.30), _ot("high", 0.85), _ot("mid", 0.55)]
    ordered = [c.disease_name for c in sorted(cands, key=lambda c: c.sort_key())]
    assert ordered == ["high", "mid", "low"]


def test_kg_and_ot_candidates_do_not_interleave_by_score():
    """
    The two scales are not comparable, so sort_key must keep them in separate
    bands rather than implying a fused ranking that does not exist.
    """
    mixed = [_ot("ot-strong", 0.99), _kg("kg-weak", 0.049)]
    ordered = [c.disease_name for c in sorted(mixed, key=lambda c: c.sort_key())]
    assert ordered == ["kg-weak", "ot-strong"]


# ---------------------------------------------------------------------------
# Unresolved identifier filter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", [
    "MESH:D003550", "DOID:1234", "doid:9", "OMIM:114480",
    "UMLS:C0002395", "EFO_0000637", "MONDO_0005148", " DOID:44 ",
])
def test_bare_identifiers_are_rejected(name):
    assert _is_unresolved_disease_name(name)


@pytest.mark.parametrize("name", [
    "Ovarian Neoplasms", "Peripheral arterial disease", "Mesheritis",
    "Doidkinson syndrome", "Type 2 diabetes",
])
def test_real_disease_names_are_kept(name):
    assert not _is_unresolved_disease_name(name)


def test_empty_name_is_not_a_crash():
    assert not _is_unresolved_disease_name("")
