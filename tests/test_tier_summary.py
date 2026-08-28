"""
Guards the end-of-pipeline tier report in agents/master_agent.py.

The report is the only place most readers ever see the outcome of a run, and
it used to be capable of lying by omission: seven hardcoded tier strings were
counted and anything else was dropped. Run 20260816-drugs5-evalall printed

    Candidates evaluated: 22 of 22 discovered
    ...
    Rejected (Gate 1): 12

for metformin -- ten fully-evaluated candidates on no line at all, because
ReasoningAgent's post-evaluation verdict is `reject` and the Gate-1 verdict is
`REJECT`. The property worth holding is arithmetic, not vocabulary: the
buckets must sum to the number evaluated, whatever tiers the pipeline invents
next.
"""
import pytest

from agents.master_agent import summarize_tiers


def _total(rows):
    return sum(count for _, count in rows)


def test_metformin_shape_reconciles():
    """The exact 12/10 split that went unreported."""
    candidates = [{"tier": "REJECT"}] * 12 + [{"tier": "reject"}] * 10
    rows = summarize_tiers(candidates)

    assert _total(rows) == 22
    assert dict(rows)["Rejected (Gate 1)"] == 12
    assert dict(rows)["Rejected (evaluated, below threshold)"] == 10


def test_case_is_not_collapsed():
    """`REJECT` and `reject` are different outcomes; merging them hides Gate 1.

    A tempting "fix" is to lowercase before counting. That would make the
    arithmetic work while destroying the distinction between "never evaluated,
    no shared target" and "evaluated against every agent and found wanting" --
    which is the number that says whether the gate is doing anything.
    """
    rows = dict(summarize_tiers([{"tier": "REJECT"}, {"tier": "reject"}]))
    assert rows["Rejected (Gate 1)"] == 1
    assert rows["Rejected (evaluated, below threshold)"] == 1


def test_sildenafil_shape_still_balances():
    """The drug that always balanced must keep balancing."""
    candidates = (
        [{"tier": "tier_1_confirmed"}] * 7
        + [{"tier": "tier_2_plausible"}] * 4
        + [{"tier": "REJECT"}] * 20
    )
    rows = summarize_tiers(candidates)
    assert _total(rows) == 31
    assert dict(rows)["Tier 1 (Confirmed)"] == 7


def test_errored_candidates_are_reported():
    """master_agent sets tier ERROR when an evaluation raises. It has a line now."""
    rows = dict(summarize_tiers([{"tier": "ERROR"}, {"tier": "REJECT"}]))
    assert rows["Errored"] == 1


def test_unknown_tier_surfaces_rather_than_vanishing():
    """A tier nobody told the report about still has to appear somewhere."""
    rows = summarize_tiers([{"tier": "tier_9_hypothetical"}, {"tier": "REJECT"}])
    assert _total(rows) == 2
    assert ("Other (tier_9_hypothetical)", 1) in rows


@pytest.mark.parametrize("candidate", [{}, {"tier": None}, {"tier": ""}])
def test_missing_tier_counts_as_unknown(candidate):
    """A candidate with no tier is a bug, but it must not be an invisible one."""
    rows = summarize_tiers([candidate])
    assert _total(rows) == 1
    assert ("Other (UNKNOWN)", 1) in rows


def test_empty_run():
    rows = summarize_tiers([])
    assert _total(rows) == 0
    assert all(count == 0 for _, count in rows)


def test_known_tiers_print_even_at_zero():
    """Zeros are load-bearing: "Tier 1: 0" reads differently from no line."""
    labels = [label for label, _ in summarize_tiers([])]
    assert "Tier 1 (Confirmed)" in labels
    assert "Blocked (Patent)" in labels
