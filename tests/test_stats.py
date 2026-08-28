"""
Statistics used by ABC candidate discovery.

These two functions decide which candidates exist at all, so an error here is
invisible downstream: every number the pipeline reports would be wrong in a way
no integration test would catch.
"""
import math
import random

import pytest

from ml.mechanistic_explainer import benjamini_hochberg, hypergeometric_sf


# ---------------------------------------------------------------------------
# Benjamini-Hochberg
# ---------------------------------------------------------------------------

def _reference_bh(pvalues):
    """Independent step-up implementation, written from the definition."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    out = [0.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, pvalues[i] * m / rank)
        out[i] = min(1.0, prev)
    return out


def test_bh_empty():
    assert benjamini_hochberg([]) == []


def test_bh_single_test_is_identity():
    # With one test there is nothing to correct for.
    assert benjamini_hochberg([0.037]) == [0.037]


def test_bh_matches_worked_example():
    # Benjamini & Hochberg (1995) Table 1.
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344,
         0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.000]
    q = benjamini_hochberg(p)
    assert q[0] == pytest.approx(0.0015, abs=1e-4)
    assert q[3] == pytest.approx(0.0356, abs=1e-4)
    assert q[-1] == pytest.approx(1.0)


def test_bh_preserves_input_order():
    p = [0.5, 0.001, 0.2]
    q = benjamini_hochberg(p)
    # The smallest p must get the smallest q, in its original position.
    assert q[1] < q[2] <= q[0]


def test_bh_is_monotone_and_bounded():
    rng = random.Random(11)
    for _ in range(200):
        m = rng.randint(1, 150)
        p = [rng.random() ** rng.choice([1, 3, 8]) for _ in range(m)]
        q = benjamini_hochberg(p)
        assert all(0.0 <= v <= 1.0 for v in q)
        assert all(qi >= pi - 1e-12 for pi, qi in zip(p, q)), "q must never be below p"
        ordered = sorted(zip(p, q))
        for a, b in zip(ordered, ordered[1:]):
            assert b[1] >= a[1] - 1e-12, "q must be non-decreasing in p"


def test_bh_matches_independent_reference():
    rng = random.Random(7)
    for _ in range(200):
        m = rng.randint(1, 200)
        p = [rng.random() ** rng.choice([1, 3, 8]) for _ in range(m)]
        assert benjamini_hochberg(p) == pytest.approx(_reference_bh(p), abs=1e-12)


def test_bh_matches_statsmodels():
    multipletests = pytest.importorskip(
        "statsmodels.stats.multitest", reason="statsmodels not installed"
    ).multipletests
    rng = random.Random(3)
    for _ in range(50):
        p = [rng.random() ** rng.choice([1, 4]) for _ in range(rng.randint(2, 120))]
        expected = list(multipletests(p, method="fdr_bh")[1])
        assert benjamini_hochberg(p) == pytest.approx(expected, abs=1e-12)


def test_bh_actually_reduces_discoveries():
    """The whole point: uncorrected p <= 0.05 over many tests over-reports."""
    rng = random.Random(42)
    # 814 tests, matching the observed metformin traversal, all from the null.
    p = [rng.random() for _ in range(814)]
    raw = sum(1 for v in p if v <= 0.05)
    corrected = sum(1 for v in benjamini_hochberg(p) if v <= 0.05)
    assert raw > 20, "sanity: uncorrected testing accepts ~5% of pure noise"
    assert corrected == 0, "BH should reject essentially all pure-null discoveries"


# ---------------------------------------------------------------------------
# Hypergeometric survival function
# ---------------------------------------------------------------------------

def test_hypergeom_degenerate_inputs():
    assert hypergeometric_sf(k=0, N=100, K=10, n=5) == 1.0
    assert hypergeometric_sf(k=-1, N=100, K=10, n=5) == 1.0
    assert hypergeometric_sf(k=2, N=100, K=0, n=5) == 1.0
    assert hypergeometric_sf(k=2, N=100, K=10, n=0) == 1.0
    assert hypergeometric_sf(k=2, N=10, K=50, n=5) == 1.0   # K > N
    assert hypergeometric_sf(k=2, N=10, K=5, n=50) == 1.0   # n > N


def test_hypergeom_is_a_probability():
    for args in [(1, 100, 10, 5), (3, 20000, 150, 50), (10, 20000, 500, 200), (2, 50, 25, 10)]:
        v = hypergeometric_sf(*args)
        assert 0.0 <= v <= 1.0


def test_hypergeom_k_equal_one_is_complement_of_no_overlap():
    # P(X >= 1) = 1 - C(N-K, n)/C(N, n)
    N, K, n = 200, 20, 10
    expected = 1.0 - math.exp(
        math.lgamma(N - K + 1) - math.lgamma(n + 1) - math.lgamma(N - K - n + 1)
        - (math.lgamma(N + 1) - math.lgamma(n + 1) - math.lgamma(N - n + 1))
    )
    assert hypergeometric_sf(1, N, K, n) == pytest.approx(expected, rel=1e-9)


def test_hypergeom_decreasing_in_k():
    """More overlap must never be less surprising."""
    prev = 1.0
    for k in range(1, 10):
        v = hypergeometric_sf(k, N=20000, K=300, n=100)
        assert v <= prev + 1e-15
        prev = v


def test_hypergeom_large_disease_is_less_surprising():
    """
    The reason this test exists at all: raw overlap counts favour diseases with
    huge gene sets. The same overlap against a bigger K must be less significant.
    """
    small = hypergeometric_sf(k=5, N=20000, K=50, n=100)
    large = hypergeometric_sf(k=5, N=20000, K=3000, n=100)
    assert small < large


def test_hypergeom_matches_scipy():
    hypergeom = pytest.importorskip("scipy.stats", reason="scipy not installed").hypergeom
    for k, N, K, n in [(3, 20000, 150, 50), (1, 20000, 3000, 10),
                       (10, 20000, 500, 200), (2, 100, 10, 5), (7, 500, 60, 40)]:
        assert hypergeometric_sf(k, N, K, n) == pytest.approx(
            float(hypergeom.sf(k - 1, N, K, n)), rel=1e-9, abs=1e-15
        )
