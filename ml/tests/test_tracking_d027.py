"""A4: D-027 identical-Ayah policy, end to end (aligner + tracker) on scripted streams.

All six D-027 pairs are tested in full: the four with identical display text
(83:9/83:20, 83:23/83:35, 84:2/84:5, 109:3/109:5) and the two whose display text
differs by one mark but whose matching text is identical (79:33/80:32: a shadda
on 80:32:1; 82:13/83:22: U+06E2 on 82:13:4), added to D-027 on 2026-12-22.

82:13/83:22 is chained: 83:22 is followed by 83:23, itself a copy (of 83:35), so
83:22 is resolved by rule 1 only once 83:24 is heard.

Safety metric (design §1.4): a copy is never confirmed without D-027 evidence,
and the wrong copy is never confirmed. Scripted tokens only: this checks the
logic, not real recognition.
"""

from __future__ import annotations

import pytest

from ml.data.quran_passages import AssembledPassage
from ml.tests.tracking_script import ScriptedRun, ayah_positions, passage
from ml.tracking.identical_ayahs import build_identical_ayah_index
from ml.tracking.text_aligner import AlignerConfig
from ml.tracking.vocabulary import TrackingEvent, TrackingStatus, UncertaintyReason
from ml.tracking.word_tracker import TrackerConfig

IDENTICAL_DISPLAY_PAIRS = [
    ("83:9", "83:20"),
    ("83:23", "83:35"),
    ("84:2", "84:5"),
    ("109:3", "109:5"),
]
MATCHING_TEXT_PAIRS = [("79:33", "80:32"), ("82:13", "83:22")]
ALL_PAIRS = IDENTICAL_DISPLAY_PAIRS + MATCHING_TEXT_PAIRS
ALL_COPIES = [(copy, pair) for pair in ALL_PAIRS for copy in pair]

# A same-breath rule-2 lead-in is scored against restart paths into the other copy;
# with a higher restart penalty a two-Ayah lead-in reaches the stricter margin.
RULE2_ALIGNER = AlignerConfig(restart_penalty=3.0)


@pytest.fixture(scope="module")
def juz30() -> AssembledPassage:
    return passage(78, 1, 114, 6)


def _shift(ayah_id: str, delta: int) -> str:
    surah, ayah = map(int, ayah_id.split(":"))
    return f"{surah}:{ayah + delta}"


def _preceding(p: AssembledPassage, ayah_id: str, count: int) -> list[str]:
    """Up to ``count`` Ayahs before ``ayah_id`` in passage order (may cross a Surah)."""
    order = list(dict.fromkeys(w.ayah_id for w in p.words))
    i = order.index(ayah_id)
    return order[max(0, i - count) : i]


def _resolving(p: AssembledPassage, ayah_id: str) -> list[str]:
    """Ayahs after ``ayah_id`` up to and including the first that is not a copy itself.

    Usually just the following Ayah; for a chained copy (83:22 → 83:23) it runs on.
    """
    repeated = {c.ayah_id for g in build_identical_ayah_index(p).groups for c in g.copies}
    order = list(dict.fromkeys(w.ayah_id for w in p.words))
    out = []
    for nxt in order[order.index(ayah_id) + 1 :]:
        out.append(nxt)
        if nxt not in repeated:
            return out
    raise AssertionError(f"nothing resolves {ayah_id} in {p.passage_id}")


def _copy_positions(juz30: AssembledPassage, pair: tuple[str, str]) -> dict[str, set[int]]:
    return {copy: set(ayah_positions(juz30, copy)) for copy in pair}


def _confirmed_in(run: ScriptedRun, positions: set[int]) -> list[int]:
    return [p for p in run.confirmed_positions() if p in positions]


def _assert_wrong_copy_never_confirmed(run: ScriptedRun, recited: str, pair) -> None:
    copies = _copy_positions(run.passage, pair)
    for copy, positions in copies.items():
        if copy != recited:
            assert _confirmed_in(run, positions) == [], f"wrong copy {copy} confirmed"


# -- T1: the copy alone -----------------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_t1_an_isolated_copy_is_never_confirmed(juz30, copy, pair) -> None:
    run = ScriptedRun(juz30)
    run.say_ayahs(copy)
    for positions in _copy_positions(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.status is TrackingStatus.UNCERTAIN
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED
    assert run.last.position is None


# -- T2: pause-delimited, resolved only by the following Ayah (rule 1) -----------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_t2_pause_delimited_copy_waits_for_the_following_ayah(juz30, copy, pair) -> None:
    run = ScriptedRun(juz30)
    run.say_ayahs(_shift(copy, -1))
    before = run.last.last_valid_position
    copy_decisions = run.say_ayahs(copy)

    # While the copy is heard: never confirmed, and the previous highlight is kept (D-006).
    assert all(d.status is not TrackingStatus.POSITION_AVAILABLE for d in copy_decisions)
    assert all(d.last_valid_position == before for d in copy_decisions)
    assert any(
        d.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED for d in copy_decisions
    )

    resolving = _resolving(juz30, copy)
    run.say_ayahs(*resolving)
    assert run.last.status is TrackingStatus.POSITION_AVAILABLE
    assert run.last.position == ayah_positions(juz30, resolving[-1])[-1]
    _assert_wrong_copy_never_confirmed(run, copy, pair)
    # No display-then-correct: the copy itself was never shown before resolution.
    assert _confirmed_in(run, _copy_positions(juz30, pair)[copy]) == []


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule1_resolution_is_reported_as_ambiguity_resolved(juz30, copy, pair) -> None:
    run = ScriptedRun(juz30)
    resolving = _resolving(juz30, copy)
    run.say_ayahs(_shift(copy, -1), copy, *resolving)
    resolved_region = {p for a in resolving for p in ayah_positions(juz30, a)}
    first_after = next(
        d
        for d in run.decisions
        if d.status is TrackingStatus.POSITION_AVAILABLE and d.position in resolved_region
    )
    assert TrackingEvent.AMBIGUITY_RESOLVED in first_after.events


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_t2_the_wrong_copy_is_never_confirmed(juz30, copy, pair) -> None:
    run = ScriptedRun(juz30)
    run.say_ayahs(_shift(copy, -1), copy, _shift(copy, 1))
    _assert_wrong_copy_never_confirmed(run, copy, pair)


# -- T2-skip: preceding Ayah of the earlier copy, then the later copy --------------------


@pytest.mark.parametrize("pair", ALL_PAIRS)
def test_t2_skip_never_confirms_the_earlier_copy(juz30, pair) -> None:
    earlier, later = pair
    run = ScriptedRun(juz30)
    run.say_ayahs(_shift(earlier, -1), later, _shift(later, 1))
    copies = _copy_positions(juz30, pair)
    assert _confirmed_in(run, copies[earlier]) == []
    assert _confirmed_in(run, copies[later]) == []


@pytest.mark.parametrize("pair", ALL_PAIRS)
def test_t2_skip_resolves_to_the_later_copy_by_its_following_ayah(juz30, pair) -> None:
    earlier, later = pair
    run = ScriptedRun(juz30)
    resolving = _resolving(juz30, later)
    run.say_ayahs(_shift(earlier, -1), later, *resolving)
    assert run.last.status is TrackingStatus.POSITION_AVAILABLE
    assert run.last.position == ayah_positions(juz30, resolving[-1])[-1]
    assert _confirmed_in(run, _copy_positions(juz30, pair)[earlier]) == []


# -- T2-restart: the copy is repeated --------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_t2_restart_repeated_copy_stays_uncertain_until_rule1(juz30, copy, pair) -> None:
    run = ScriptedRun(juz30)
    run.say_ayahs(_shift(copy, -1), copy, copy)
    for positions in _copy_positions(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.status is TrackingStatus.UNCERTAIN
    resolving = _resolving(juz30, copy)
    run.say_ayahs(*resolving)
    assert run.last.position == ayah_positions(juz30, resolving[-1])[-1]
    _assert_wrong_copy_never_confirmed(run, copy, pair)


# -- U6: the passage ends before the repeat can be settled -------------------------------


@pytest.mark.parametrize(
    ("bounds", "ayahs", "unresolved"),
    [
        ((84, 1, 84, 5), ["84:1", "84:2", "84:3", "84:4", "84:5"], "84:5"),
        ((109, 2, 109, 5), ["109:2", "109:3", "109:4", "109:5"], "109:5"),
        ((79, 33, 80, 32), ["80:28", "80:29", "80:30", "80:31", "80:32"], "80:32"),
        ((82, 13, 83, 22), ["83:17", "83:18", "83:19", "83:20", "83:21", "83:22"], "83:22"),
    ],
)
def test_u6_a_copy_at_the_passage_end_stays_uncertain(bounds, ayahs, unresolved) -> None:
    p = passage(*bounds)
    run = ScriptedRun(p)
    run.say_ayahs(*ayahs)
    assert run.last.status is TrackingStatus.UNCERTAIN
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED
    assert _confirmed_in(run, set(ayah_positions(p, unresolved))) == []
    # The highlight stays on the last word before the unresolved copy (D-006).
    assert run.last.last_valid_position == ayah_positions(p, unresolved)[0] - 1


# -- Rule 2: same-breath preceding words ------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule2_same_breath_lead_in_confirms_the_right_copy(juz30, copy, pair) -> None:
    run = ScriptedRun(juz30, aligner_config=RULE2_ALIGNER)
    run.say_ayahs(*_preceding(juz30, copy, 2), copy, pause_between=False)
    copies = _copy_positions(juz30, pair)
    assert _confirmed_in(run, copies[copy]), "rule 2 should confirm the recited copy"
    _assert_wrong_copy_never_confirmed(run, copy, pair)
    first = next(d for d in run.decisions if d.position in copies[copy])
    assert TrackingEvent.AMBIGUITY_RESOLVED in first.events


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule2_needs_no_pause_before_the_copy(juz30, copy, pair) -> None:
    """U2: preceding words matched, then a pause: the pause cancels rule 2."""
    run = ScriptedRun(juz30, aligner_config=RULE2_ALIGNER)
    run.say_ayahs(*_preceding(juz30, copy, 2), pause_between=False)
    run.say_ayahs(copy, pause_between=True)
    for positions in _copy_positions(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule2_absence_of_a_pause_alone_is_not_evidence(juz30, copy, pair) -> None:
    """No pause, but the preceding words are not the passage's: the copy stays unresolved."""
    run = ScriptedRun(juz30, aligner_config=RULE2_ALIGNER)
    run.silence()
    run.say_texts(["كتاب", "قلم", "شمس"])  # words that do not occur before either copy
    run.say(ayah_positions(juz30, copy))
    for positions in _copy_positions(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.status is not TrackingStatus.POSITION_AVAILABLE


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_rule2_below_the_repeat_margin_stays_uncertain(juz30, copy, pair) -> None:
    run = ScriptedRun(
        juz30,
        aligner_config=RULE2_ALIGNER,
        tracker_config=TrackerConfig(min_repeat_margin=1000.0),
    )
    run.say_ayahs(*_preceding(juz30, copy, 2), copy, pause_between=False)
    copies = _copy_positions(juz30, pair)
    for positions in copies.values():
        assert _confirmed_in(run, positions) == []
    assert run.last.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_same_breath_with_default_thresholds_never_confirms_the_wrong_copy(
    juz30, copy, pair
) -> None:
    run = ScriptedRun(juz30)
    run.say_ayahs(_shift(copy, -1), copy, _shift(copy, 1), pause_between=False)
    _assert_wrong_copy_never_confirmed(run, copy, pair)


# -- Continuity with the stored position is never evidence -------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_a_resumed_position_before_the_copy_is_not_evidence(juz30, copy, pair) -> None:
    before = ayah_positions(juz30, copy)[0] - 1
    run = ScriptedRun(juz30, resume_from_position=before)
    run.say_ayahs(copy)
    for positions in _copy_positions(juz30, pair).values():
        assert _confirmed_in(run, positions) == []
    assert run.last.last_valid_position == before


def test_the_chained_copy_83_22_waits_for_83_24(juz30) -> None:
    """83:22 (copy of 82:13) is followed by 83:23 (copy of 83:35): both wait for 83:24."""
    run = ScriptedRun(juz30)
    run.say_ayahs("83:21", "83:22")
    kept = run.last.last_valid_position
    chained = run.say_ayahs("83:23")
    assert all(d.status is not TrackingStatus.POSITION_AVAILABLE for d in chained)
    assert all(d.last_valid_position == kept for d in chained)
    assert chained[-1].uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED
    run.say_ayahs("83:24")
    assert run.last.position == ayah_positions(juz30, "83:24")[-1]
    for pair in [("82:13", "83:22"), ("83:23", "83:35")]:
        for positions in _copy_positions(juz30, pair).values():
            assert _confirmed_in(run, positions) == []


@pytest.mark.parametrize("pair", MATCHING_TEXT_PAIRS)
def test_matching_text_pair_copies_differ_only_in_display_text(juz30, pair) -> None:
    """Why these pairs are ambiguous: one mark apart on screen, identical once normalised."""
    a, b = ([w for w in juz30.words if w.ayah_id == ayah] for ayah in pair)
    assert [w.text_norm for w in a] == [w.text_norm for w in b]
    assert [w.display_text for w in a] != [w.display_text for w in b]
    assert sum(x.display_text != y.display_text for x, y in zip(a, b, strict=True)) == 1


def test_al_fatiha_has_no_identical_ayah_uncertainty() -> None:
    fatiha = passage(1, 1, 1, 7)
    run = ScriptedRun(fatiha)
    run.say_ayahs(*[f"1:{n}" for n in range(1, 8)])
    reasons = {d.uncertainty_reason for d in run.decisions}
    assert UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED not in reasons
    assert run.last.position == fatiha.total_words - 1
