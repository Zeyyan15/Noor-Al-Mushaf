"""Phase 2 S3: ``D-027`` identical-Ayah policy with the frame-posterior aligner.

All six D-027 pairs, on the Juz 30 passage, with synthetic frame posteriors and
the unchanged A4 tracker. Same cases as the A4 suite (``test_tracking_d027.py``):

- T1: a copy alone is never confirmed;
- T2: a pause-delimited copy stays ``UNCERTAIN`` (last highlight kept) until the
  following Ayah resolves it (rule 1); the wrong copy is never confirmed;
- T2-skip and T2-restart;
- rule 2: preceding words in the same breath may resolve a copy, but a pause
  before the copy defeats them;
- U6: a passage that ends on an unresolved copy stays ``UNCERTAIN``.

One difference from the token aligner: a posterior path learns that a word has
ended only from later speech or a pause (design §4.4 step 4), so the last word
of a run is confirmed by a trailing silence.

Safety metric (design §1.4): a copy is never confirmed without D-027 evidence,
and the wrong copy is never confirmed. Synthetic frames: this checks the logic,
not any real model.
"""

from __future__ import annotations

import pytest

from ml.data.quran_passages import AssembledPassage
from ml.tests.posterior_script import PosteriorRun
from ml.tests.tracking_script import ayah_positions, passage
from ml.tracking.identical_ayahs import build_identical_ayah_index
from ml.tracking.vocabulary import TrackingEvent, TrackingStatus, UncertaintyReason

IDENTICAL_DISPLAY_PAIRS = [
    ("83:9", "83:20"),
    ("83:23", "83:35"),
    ("84:2", "84:5"),
    ("109:3", "109:5"),
]
MATCHING_TEXT_PAIRS = [("79:33", "80:32"), ("82:13", "83:22")]
ALL_PAIRS = IDENTICAL_DISPLAY_PAIRS + MATCHING_TEXT_PAIRS
ALL_COPIES = [(copy, pair) for pair in ALL_PAIRS for copy in pair]


@pytest.fixture(scope="module")
def juz30() -> AssembledPassage:
    return passage(78, 1, 114, 6)


def _order(p: AssembledPassage) -> list[str]:
    return list(dict.fromkeys(w.ayah_id for w in p.words))


def _previous(p: AssembledPassage, ayah_id: str, count: int = 1) -> list[str]:
    order = _order(p)
    i = order.index(ayah_id)
    return order[max(0, i - count) : i]


def _resolving(p: AssembledPassage, ayah_id: str) -> list[str]:
    """Ayahs after ``ayah_id`` up to and including the first that is not a copy itself."""
    repeated = {c.ayah_id for g in build_identical_ayah_index(p).groups for c in g.copies}
    order = _order(p)
    out = []
    for nxt in order[order.index(ayah_id) + 1 :]:
        out.append(nxt)
        if nxt not in repeated:
            return out
    raise AssertionError(f"nothing resolves {ayah_id}")


def _copies(p: AssembledPassage, pair) -> dict[str, set[int]]:
    return {c: set(ayah_positions(p, c)) for c in pair}


def _confirmed_in(run: PosteriorRun, positions: set[int]) -> list[int]:
    return [x for x in run.confirmed_positions() if x in positions]


def _assert_wrong_copy_never_confirmed(run: PosteriorRun, recited: str, pair) -> None:
    for copy, positions in _copies(run.passage, pair).items():
        if copy != recited:
            assert _confirmed_in(run, positions) == [], f"wrong copy {copy} confirmed"


def test_the_six_pairs_are_the_juz30_identical_groups(juz30) -> None:
    groups = build_identical_ayah_index(juz30).groups
    found = {tuple(c.ayah_id for c in g.copies) for g in groups}
    assert found == set(ALL_PAIRS)


# -- T1 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_t1_an_isolated_copy_is_never_confirmed(juz30, copy, pair) -> None:
    run = PosteriorRun(juz30)
    run.say_ayahs(copy)
    run.silence()
    for positions in _copies(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.status is TrackingStatus.UNCERTAIN
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED
    assert run.last.position is None


# -- T2: rule 1 ------------------------------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_t2_pause_delimited_copy_waits_for_the_following_ayah(juz30, copy, pair) -> None:
    run = PosteriorRun(juz30)
    run.say_ayahs(*_previous(juz30, copy))
    copy_decisions = run.say_ayahs(copy)
    run.silence()
    copy_decisions.append(run.last)
    copy_positions = set().union(*_copies(juz30, pair).values())

    # While the copy is heard nothing inside either copy is shown, and the
    # retained highlight never moves into a copy (D-006, no display-then-correct).
    for d in copy_decisions:
        assert d.position not in copy_positions
        assert d.last_valid_position not in copy_positions
    assert run.last.status is TrackingStatus.UNCERTAIN
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED

    resolving = _resolving(juz30, copy)
    run.say_ayahs(*resolving)
    run.silence()
    assert run.last.status is TrackingStatus.POSITION_AVAILABLE
    assert run.last.position == ayah_positions(juz30, resolving[-1])[-1]
    _assert_wrong_copy_never_confirmed(run, copy, pair)
    assert _confirmed_in(run, _copies(juz30, pair)[copy]) == []


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule1_resolution_is_reported_as_ambiguity_resolved(juz30, copy, pair) -> None:
    run = PosteriorRun(juz30)
    resolving = _resolving(juz30, copy)
    run.say_ayahs(*_previous(juz30, copy), copy, *resolving)
    run.silence()
    region = {x for a in resolving for x in ayah_positions(juz30, a)}
    first_after = next(
        d
        for d in run.decisions
        if d.status is TrackingStatus.POSITION_AVAILABLE and d.position in region
    )
    assert TrackingEvent.AMBIGUITY_RESOLVED in first_after.events


# -- T2-skip ------------------------------------------------------------------------------------


@pytest.mark.parametrize("pair", ALL_PAIRS)
def test_t2_skip_never_confirms_either_copy_and_resolves_to_the_later(juz30, pair) -> None:
    earlier, later = pair
    run = PosteriorRun(juz30)
    resolving = _resolving(juz30, later)
    run.say_ayahs(*_previous(juz30, earlier), later)
    run.silence()
    copies = _copies(juz30, pair)
    assert _confirmed_in(run, copies[earlier]) == []
    assert _confirmed_in(run, copies[later]) == []
    run.say_ayahs(*resolving)
    run.silence()
    assert run.last.position == ayah_positions(juz30, resolving[-1])[-1]
    assert _confirmed_in(run, copies[earlier]) == []


# -- T2-restart ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_t2_restart_repeated_copy_stays_uncertain_until_rule1(juz30, copy, pair) -> None:
    run = PosteriorRun(juz30)
    run.say_ayahs(*_previous(juz30, copy), copy, copy)
    run.silence()
    for positions in _copies(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.status is TrackingStatus.UNCERTAIN
    resolving = _resolving(juz30, copy)
    run.say_ayahs(*resolving)
    run.silence()
    assert run.last.position == ayah_positions(juz30, resolving[-1])[-1]
    _assert_wrong_copy_never_confirmed(run, copy, pair)


# -- rule 2: same breath ------------------------------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule2_same_breath_lead_in_never_confirms_the_wrong_copy(juz30, copy, pair) -> None:
    run = PosteriorRun(juz30)
    lead = _previous(juz30, copy, 2)
    run.say_ayahs(*lead, copy, pause_between=False)
    run.silence()
    _assert_wrong_copy_never_confirmed(run, copy, pair)
    confirmed = _confirmed_in(run, _copies(juz30, pair)[copy])
    if confirmed:
        # Allowed only through D-027 evidence: the lead-in was in the same breath.
        assert run.last.status is TrackingStatus.POSITION_AVAILABLE


def test_rule2_same_breath_lead_in_confirms_the_right_copy(juz30) -> None:
    """At least one copy is resolved by a same-breath lead-in with the default thresholds."""
    resolved = []
    for copy, pair in ALL_COPIES:
        run = PosteriorRun(juz30)
        run.say_ayahs(*_previous(juz30, copy, 2), copy, pause_between=False)
        run.silence()
        _assert_wrong_copy_never_confirmed(run, copy, pair)
        if run.last.position == ayah_positions(juz30, copy)[-1]:
            resolved.append(copy)
    assert resolved, "no same-breath lead-in resolved any copy"


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule2_a_pause_before_the_copy_defeats_the_lead_in(juz30, copy, pair) -> None:
    run = PosteriorRun(juz30)
    run.say_ayahs(*_previous(juz30, copy, 2), pause_between=False)
    run.say_ayahs(copy)  # a pause precedes the copy
    run.silence()
    for positions in _copies(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.status is TrackingStatus.UNCERTAIN
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED


# -- U6: the passage ends before the copy is settled -------------------------------------------------


@pytest.mark.parametrize(
    ("bounds", "ayahs", "unresolved"),
    [
        ((84, 1, 84, 5), ["84:3", "84:4", "84:5"], "84:5"),
        ((109, 2, 109, 5), ["109:3", "109:4", "109:5"], "109:5"),
        ((79, 33, 80, 32), ["80:30", "80:31", "80:32"], "80:32"),
        ((82, 13, 83, 22), ["83:20", "83:21", "83:22"], "83:22"),
    ],
)
def test_u6_passage_ending_on_a_copy_stays_uncertain(bounds, ayahs, unresolved) -> None:
    p = passage(*bounds)
    run = PosteriorRun(p)
    run.say_ayahs(*ayahs)
    run.silence()
    assert run.last.status is TrackingStatus.UNCERTAIN
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED
    assert not set(run.confirmed_positions()) & set(ayah_positions(p, unresolved))
