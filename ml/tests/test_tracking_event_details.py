"""F-04: word details on SKIP_DETECTED, LOW_MATCH_WORD and RESTART events.

Scripted tokens only (``tracking_script``): no audio and no recognition model.
These tests show that the tracker names the right passage words for the events
it already raised, and that adding the details changed no decision. They say
nothing about how well real recitation can be recognised, and the events are
position events, never pronunciation or Tajweed judgements (``D-007``).
"""

from __future__ import annotations

import dataclasses

import pytest

from ml.tests.tracking_script import ScriptedRun, ayah_positions, passage
from ml.tracking.contracts import (
    DETAILED_EVENTS,
    ContractViolation,
    TrackingDecision,
    TrackingEventDetail,
    check_decision_against_passage,
)
from ml.tracking.identical_ayahs import build_identical_ayah_index
from ml.tracking.text_aligner import AlignerConfig
from ml.tracking.vocabulary import TrackingEvent, TrackingStatus, UncertaintyReason

FATIHA = passage(1, 1, 1, 7)
JUZ30 = passage(78, 1, 114, 6)
PAIRS = [
    ("83:9", "83:20"),
    ("83:23", "83:35"),
    ("84:2", "84:5"),
    ("109:3", "109:5"),
    ("79:33", "80:32"),
    ("82:13", "83:22"),
]


def detail(decision: TrackingDecision, event: TrackingEvent) -> TrackingEventDetail:
    found = [d for d in decision.event_details if d.event is event]
    assert len(found) == 1, decision
    return found[0]


def assert_details_consistent(run: ScriptedRun) -> None:
    """Every detailed event has exactly one detail, with word IDs from the frozen map."""
    for d in run.decisions:
        assert check_decision_against_passage(d, run.passage) == []
        detailed = [e for e in d.events if e in DETAILED_EVENTS]
        assert sorted(x.event for x in d.event_details) == sorted(detailed), d
        if d.status is not TrackingStatus.POSITION_AVAILABLE:
            assert d.event_details == ()
        for x in d.event_details:
            for position, word_id in zip(x.positions, x.word_ids, strict=True):
                assert run.passage.position_to_word_id[position] == word_id


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------


def test_detail_accepts_each_detailed_event() -> None:
    TrackingEventDetail(TrackingEvent.SKIP_DETECTED, (3, 4), ("1:2:1", "1:2:2"))
    TrackingEventDetail(TrackingEvent.LOW_MATCH_WORD, (10,), ("1:4:1",))
    TrackingEventDetail(TrackingEvent.RESTART, (2,), ("1:1:3",), 9, "1:3:2")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"event": TrackingEvent.AMBIGUITY_RESOLVED, "positions": (1,), "word_ids": ("1:1:2",)},
        {"event": TrackingEvent.SKIP_DETECTED, "positions": (), "word_ids": ()},
        {"event": TrackingEvent.SKIP_DETECTED, "positions": (4, 3), "word_ids": ("a", "b")},
        {"event": TrackingEvent.SKIP_DETECTED, "positions": (3, 3), "word_ids": ("a", "a")},
        {"event": TrackingEvent.SKIP_DETECTED, "positions": (3, 4), "word_ids": ("1:2:1",)},
        {"event": TrackingEvent.SKIP_DETECTED, "positions": (-1,), "word_ids": ("x",)},
        {"event": TrackingEvent.SKIP_DETECTED, "positions": (3,), "word_ids": ("",)},
        {"event": TrackingEvent.RESTART, "positions": (2,), "word_ids": ("1:1:3",)},
        {
            "event": TrackingEvent.RESTART,
            "positions": (9,),
            "word_ids": ("1:3:2",),
            "from_position": 2,
            "from_word_id": "1:1:3",
        },
        {
            "event": TrackingEvent.RESTART,
            "positions": (1, 2),
            "word_ids": ("1:1:2", "1:1:3"),
            "from_position": 9,
            "from_word_id": "1:3:2",
        },
        {
            "event": TrackingEvent.LOW_MATCH_WORD,
            "positions": (10,),
            "word_ids": ("1:4:1",),
            "from_position": 9,
            "from_word_id": "1:3:2",
        },
        {
            "event": TrackingEvent.RESTART,
            "positions": (2,),
            "word_ids": ("1:1:3",),
            "from_position": 9,
            "from_word_id": None,
        },
    ],
)
def test_detail_rejects_malformed_values(kwargs) -> None:
    with pytest.raises(ContractViolation):
        TrackingEventDetail(**kwargs)


def _confirmed(**extra) -> TrackingDecision:
    return TrackingDecision(
        sequence_number=1,
        status=TrackingStatus.POSITION_AVAILABLE,
        position=11,
        word_id="1:4:2",
        last_valid_position=11,
        last_valid_word_id="1:4:2",
        **extra,
    )


def test_decision_requires_the_event_for_each_detail() -> None:
    skip = TrackingEventDetail(TrackingEvent.SKIP_DETECTED, (10,), ("1:4:1",))
    _confirmed(events=(TrackingEvent.SKIP_DETECTED,), event_details=(skip,))
    with pytest.raises(ContractViolation):
        _confirmed(events=(), event_details=(skip,))
    with pytest.raises(ContractViolation):
        _confirmed(events=(TrackingEvent.SKIP_DETECTED,), event_details=(skip, skip))


def test_details_never_come_without_a_confirmed_position() -> None:
    skip = TrackingEventDetail(TrackingEvent.SKIP_DETECTED, (10,), ("1:4:1",))
    with pytest.raises(ContractViolation):
        TrackingDecision(
            sequence_number=1,
            status=TrackingStatus.UNCERTAIN,
            position=None,
            word_id=None,
            last_valid_position=9,
            last_valid_word_id="1:3:2",
            uncertainty_reason=UncertaintyReason.LOW_CONFIDENCE,
            events=(TrackingEvent.SKIP_DETECTED,),
            event_details=(skip,),
        )


def test_passage_check_catches_wrong_or_outside_detail_words() -> None:
    wrong = TrackingEventDetail(TrackingEvent.SKIP_DETECTED, (10,), ("1:4:2",))
    decision = _confirmed(events=(TrackingEvent.SKIP_DETECTED,), event_details=(wrong,))
    assert check_decision_against_passage(decision, FATIHA)
    outside = TrackingEventDetail(TrackingEvent.SKIP_DETECTED, (999,), ("1:4:1",))
    decision = _confirmed(events=(TrackingEvent.SKIP_DETECTED,), event_details=(outside,))
    assert check_decision_against_passage(decision, FATIHA)
    bad_from = TrackingEventDetail(TrackingEvent.RESTART, (2,), ("1:1:3",), 12, "1:1:1")
    decision = _confirmed(events=(TrackingEvent.RESTART,), event_details=(bad_from,))
    assert check_decision_against_passage(decision, FATIHA)


# ---------------------------------------------------------------------------
# Tracker output
# ---------------------------------------------------------------------------


def test_skip_names_the_skipped_word() -> None:
    run = ScriptedRun(FATIHA)
    run.say([*range(0, 14), 15, 16])
    skipped = [d for d in run.decisions if TrackingEvent.SKIP_DETECTED in d.events]
    assert len(skipped) == 1
    x = detail(skipped[0], TrackingEvent.SKIP_DETECTED)
    assert x.positions == (14,) and x.word_ids == ("1:5:2",)
    assert 14 not in run.confirmed_positions()
    assert_details_consistent(run)


def test_skip_of_several_words_names_each_of_them() -> None:
    run = ScriptedRun(JUZ30)
    ayah = ayah_positions(JUZ30, "113:3")
    first = ayah_positions(JUZ30, "113:1")[0]
    run.say(range(first, ayah[0]))
    run.say([ayah[0], *ayah[3:]])
    hits = [d for d in run.decisions if TrackingEvent.SKIP_DETECTED in d.events]
    assert hits, run.decisions
    x = detail(hits[0], TrackingEvent.SKIP_DETECTED)
    assert x.positions == tuple(ayah[1:3])
    assert x.word_ids == tuple(JUZ30.position_to_word_id[p] for p in ayah[1:3])
    assert_details_consistent(run)


def test_low_match_names_the_expected_word_not_what_was_said() -> None:
    run = ScriptedRun(FATIHA)
    run.say(range(0, 10))
    run.say_texts(["قلم"])
    run.say(range(11, 14))
    hits = [d for d in run.decisions if TrackingEvent.LOW_MATCH_WORD in d.events]
    assert len(hits) == 1
    x = detail(hits[0], TrackingEvent.LOW_MATCH_WORD)
    assert x.positions == (10,) and x.word_ids == ("1:4:1",)
    assert "قلم" not in repr(x)  # the recognised text is never carried
    assert_details_consistent(run)


def test_restart_names_where_it_came_from_and_where_it_went() -> None:
    run = ScriptedRun(FATIHA)
    run.say(range(0, 20))
    run.silence()
    run.say(ayah_positions(FATIHA, "1:6"))
    hits = [d for d in run.decisions if TrackingEvent.RESTART in d.events]
    assert hits
    x = detail(hits[0], TrackingEvent.RESTART)
    assert x.from_position == 19 and x.from_word_id == "1:6:3"
    assert x.positions == (hits[0].position,)
    assert x.word_ids == (hits[0].word_id,)
    assert x.positions[0] < x.from_position
    assert_details_consistent(run)


def test_clean_recitation_has_no_details() -> None:
    run = ScriptedRun(FATIHA)
    run.say_ayahs(*[f"1:{a}" for a in range(1, 8)])
    assert all(d.event_details == () for d in run.decisions)
    assert_details_consistent(run)


def test_uncertain_and_off_passage_decisions_never_carry_details() -> None:
    run = ScriptedRun(FATIHA)
    run.say(range(0, 6))
    run.say_texts(["كتاب", "قلم", "شمس", "قمر"])
    run.say(range(6, 10), confidence=0.05)
    assert any(d.status is TrackingStatus.OFF_PASSAGE for d in run.decisions)
    assert_details_consistent(run)


# ---------------------------------------------------------------------------
# No change to decisions, and D-027
# ---------------------------------------------------------------------------


def _without_details(decisions: list[TrackingDecision]) -> list[TrackingDecision]:
    return [dataclasses.replace(d, event_details=()) for d in decisions]


def test_details_change_no_status_position_or_event() -> None:
    """The same run with and without details gives identical decisions otherwise."""
    run = ScriptedRun(FATIHA)
    run.say(range(0, 10))
    run.say_texts(["قلم"])
    run.say([11, 12, 13, 15, 16])
    run.silence()
    run.say(ayah_positions(FATIHA, "1:5"))
    stripped = _without_details(run.decisions)
    for full, plain in zip(run.decisions, stripped, strict=True):
        assert (full.status, full.position, full.word_id, full.events) == (
            plain.status,
            plain.position,
            plain.word_id,
            plain.events,
        )
        assert full.last_valid_position == plain.last_valid_position
        assert full.uncertainty_reason == plain.uncertainty_reason


@pytest.mark.parametrize("pair", PAIRS, ids=lambda p: f"{p[0]}-{p[1]}")
@pytest.mark.parametrize("which", [0, 1])
def test_d027_copies_get_no_detail_while_unresolved(pair, which) -> None:
    """An unresolved repeated Ayah stays UNCERTAIN with no detail; when resolved, every
    detail names the recited copy's own words, never the other copy."""
    copy = pair[which]
    other = pair[1 - which]
    index = build_identical_ayah_index(JUZ30)
    assert index.copy_at(ayah_positions(JUZ30, copy)[0]) is not None
    run = ScriptedRun(JUZ30, aligner_config=AlignerConfig(restart_penalty=3.0))
    order = list(dict.fromkeys(w.ayah_id for w in JUZ30.words))
    i = order.index(copy)
    run.say_ayahs(*order[max(0, i - 2) : i])
    copy_decisions = run.say_ayahs(copy)
    run.say_ayahs(*order[i + 1 : i + 3])
    other_positions = set(ayah_positions(JUZ30, other))
    for d in copy_decisions:
        if d.status is TrackingStatus.UNCERTAIN:
            assert d.event_details == ()
    for d in run.decisions:
        if d.status is TrackingStatus.POSITION_AVAILABLE:
            assert d.position not in other_positions, f"wrong copy {other} confirmed"
        for x in d.event_details:
            if x.event is not TrackingEvent.RESTART:
                assert not set(x.positions) & other_positions
    assert_details_consistent(run)
