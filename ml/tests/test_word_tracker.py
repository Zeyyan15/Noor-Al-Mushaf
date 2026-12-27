"""A4: word tracker (``ml/tracking/word_tracker.py``).

Two kinds of test:
- hand-built ``AlignmentHypotheses``, to pin each threshold and status rule exactly;
- scripted token streams through the real aligner, for end-to-end behaviour.

No audio and no recognition model: passing shows the tracking logic follows
D-006/D-007/D-027/D-033, not that real recitation is recognised. Thresholds are
untuned placeholders; tests use them only as configured values.
"""

from __future__ import annotations

import pytest

from ml.data.quran_passages import AssembledPassage
from ml.tests.tracking_script import ScriptedRun, ayah_positions, passage, result
from ml.tracking.contracts import (
    AlignmentCandidate,
    AlignmentHypotheses,
    ContractViolation,
    TrackingSession,
    WordTracker,
    check_decision_against_passage,
)
from ml.tracking.text_aligner import ALIGNER_COMPONENT
from ml.tracking.vocabulary import (
    AudioActivity,
    ErrorCode,
    EvidenceKind,
    TrackingEvent,
    TrackingStatus,
    UncertaintyReason,
)
from ml.tracking.word_tracker import PassageWordTracker, TrackerConfig

E = EvidenceKind


@pytest.fixture(scope="module")
def fatiha() -> AssembledPassage:
    return passage(1, 1, 1, 7)


@pytest.fixture(scope="module")
def juz30() -> AssembledPassage:
    return passage(78, 1, 114, 6)


def cand(end, score, covered=None, evidence=(), skipped=(), restart_from=None):
    covered = tuple(covered) if covered is not None else (end,)
    return AlignmentCandidate(
        end_position=end,
        score=score,
        covered_positions=covered,
        evidence=frozenset(evidence),
        start_position=min(covered + tuple(skipped)),
        skipped_positions=tuple(skipped),
        restart_from_position=restart_from,
    )


def hyp(seq, *candidates, off=None, activity=AudioActivity.SPEECH):
    candidates = tuple(sorted(candidates, key=lambda c: -c.score))
    ends = {c.end_position for c in candidates}
    margin = None
    if len(ends) >= 2:
        best = candidates[0]
        margin = best.score - max(
            c.score for c in candidates if c.end_position != best.end_position
        )
    if candidates and off is None:
        off = 0.0
    return AlignmentHypotheses(
        sequence_number=seq,
        aligner=ALIGNER_COMPONENT,
        audio_activity=activity,
        candidates=candidates,
        margin_to_runner_up=margin,
        off_passage_score=off,
    )


def seq_path(end, score=None, start=0):
    covered = range(start, end + 1)
    return cand(
        end, score if score is not None else float(len(covered)), covered, [E.CONTINUOUS_PATH]
    )


# ---------------------------------------------------------------------------
# Interface and configuration
# ---------------------------------------------------------------------------


def test_tracker_satisfies_the_protocols(fatiha) -> None:
    tracker = PassageWordTracker()
    assert isinstance(tracker, WordTracker)
    assert tracker.component.component_id == "passage-word-tracker"
    session = tracker.start(fatiha)
    assert isinstance(session, TrackingSession)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_score": -1.0},
        {"min_repeat_margin": 1.0},  # not stricter than min_margin (D-027)
        {"skip_min_score": 1.0},
        {"skip_min_margin": 0.5},
        {"jump_min_score": 1.0},
        {"jump_words": 0},
        {"resync_words": 0},
        {"off_passage_updates": 0},
        {"off_passage_ratio": 0.0},
        {"off_passage_ratio": 1.5},
    ],
)
def test_config_is_validated(kwargs) -> None:
    with pytest.raises(ContractViolation):
        TrackerConfig(**kwargs)


@pytest.mark.parametrize("bad", [-1, 29, True, 1.0])
def test_resume_position_must_be_inside_the_passage(fatiha, bad) -> None:
    with pytest.raises(ContractViolation):
        PassageWordTracker().start(fatiha, resume_from_position=bad)


# ---------------------------------------------------------------------------
# Initial state, WAITING and the anchor
# ---------------------------------------------------------------------------


def test_a_new_session_is_waiting_with_no_highlight(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    assert s.current_status is TrackingStatus.WAITING
    assert s.last_valid_position is None
    anchor = s.anchor()
    assert anchor.last_valid_position is None
    assert not anchor.recitation_started
    assert not anchor.pause_boundary


def test_no_evaluated_words_gives_waiting(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    d = s.update(hyp(1, activity=AudioActivity.NO_SPEECH))
    assert d.status is TrackingStatus.WAITING
    assert d.position is None and d.last_valid_position is None
    assert not s.anchor().recitation_started


def test_speech_marks_recitation_started(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    s.update(hyp(1, activity=AudioActivity.SPEECH))
    assert s.anchor().recitation_started


def test_a_resumed_position_is_kept_but_is_not_evidence(fatiha) -> None:
    s = PassageWordTracker().start(fatiha, resume_from_position=10)
    assert s.last_valid_position == 10
    assert s.anchor().last_valid_position == 10
    # A weak candidate right after the resumed position is still not confirmed.
    d = s.update(hyp(1, cand(11, 1.0)))
    assert d.status is TrackingStatus.UNCERTAIN
    assert d.last_valid_position == 10
    assert d.last_valid_word_id == fatiha.position_to_word_id[10]


# ---------------------------------------------------------------------------
# Confirmation thresholds (hand-built hypotheses)
# ---------------------------------------------------------------------------


def test_a_strong_clear_candidate_is_confirmed(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    d = s.update(hyp(1, seq_path(3), cand(20, 0.5)))
    assert d.status is TrackingStatus.POSITION_AVAILABLE
    assert d.position == 3 == d.last_valid_position
    assert d.word_id == fatiha.position_to_word_id[3]
    assert d.score_calibrated is False
    assert check_decision_against_passage(d, fatiha) == []


def test_below_min_score_is_low_confidence(fatiha) -> None:
    s = PassageWordTracker(TrackerConfig(min_score=5.0, skip_min_score=5.0, jump_min_score=5.0))
    s = s.start(fatiha)
    d = s.update(hyp(1, seq_path(3)))  # score 4
    assert d.status is TrackingStatus.UNCERTAIN
    assert d.uncertainty_reason is UncertaintyReason.LOW_CONFIDENCE
    assert d.score == 4.0


def test_below_min_margin_is_low_margin(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    d = s.update(hyp(1, seq_path(3), cand(9, 3.5)))
    assert d.uncertainty_reason is UncertaintyReason.LOW_MARGIN
    assert d.position is None


def test_no_candidate_with_evaluated_words_is_uncertain_no_candidate(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    d = s.update(hyp(1, off=0.25))
    assert d.status is TrackingStatus.UNCERTAIN
    assert d.uncertainty_reason is UncertaintyReason.NO_CANDIDATE
    assert d.score is None


def test_a_skip_needs_the_stricter_thresholds(fatiha) -> None:
    skip = cand(6, 2.2, (0, 1, 2, 3, 6), [E.SKIP], skipped=(4, 5))
    s = PassageWordTracker().start(fatiha)
    d = s.update(hyp(1, skip))
    assert d.uncertainty_reason is UncertaintyReason.LOW_CONFIDENCE  # 2.2 < skip_min_score

    strong_skip = cand(6, 5.0, (0, 1, 2, 3, 6), [E.SKIP], skipped=(4, 5))
    s = PassageWordTracker().start(fatiha)
    d = s.update(hyp(1, strong_skip, cand(12, 3.8)))  # margin 1.2 < skip_min_margin
    assert d.uncertainty_reason is UncertaintyReason.LOW_MARGIN

    s = PassageWordTracker().start(fatiha)
    d = s.update(hyp(1, strong_skip))
    assert d.status is TrackingStatus.POSITION_AVAILABLE
    assert TrackingEvent.SKIP_DETECTED in d.events


def test_a_large_jump_needs_jump_min_score(juz30) -> None:
    s = PassageWordTracker().start(juz30, resume_from_position=10)
    far = cand(500, 2.5, (499, 500), [E.CONTINUOUS_PATH])
    d = s.update(hyp(1, far))
    assert d.uncertainty_reason is UncertaintyReason.LOW_CONFIDENCE
    assert d.last_valid_position == 10
    d = s.update(hyp(2, cand(500, 3.5, (498, 499, 500), [E.CONTINUOUS_PATH])))
    assert d.position == 500


def test_a_low_match_word_needs_resync_words_after_it(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    # Position 4 passed with a poor match; only one matched word after it.
    d = s.update(hyp(1, cand(5, 4.0, (0, 1, 2, 3, 5))))
    assert d.uncertainty_reason is UncertaintyReason.LOW_CONFIDENCE
    d = s.update(hyp(2, cand(6, 5.0, (0, 1, 2, 3, 5, 6))))
    assert d.status is TrackingStatus.POSITION_AVAILABLE
    assert TrackingEvent.LOW_MATCH_WORD in d.events


def test_out_of_passage_hypotheses_are_rejected(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    with pytest.raises(ContractViolation):
        s.update(hyp(1, cand(29, 5.0)))


def test_update_needs_hypotheses(fatiha) -> None:
    with pytest.raises(ContractViolation):
        PassageWordTracker().start(fatiha).update("not hypotheses")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# D-006: only POSITION_AVAILABLE moves the highlight
# ---------------------------------------------------------------------------


def test_every_non_position_status_keeps_the_last_valid_highlight(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    s.update(hyp(1, seq_path(5)))
    kept = fatiha.position_to_word_id[5]
    decisions = [
        s.update(hyp(2, cand(6, 0.5))),  # UNCERTAIN
        s.update(hyp(3, activity=AudioActivity.NO_SPEECH)),  # WAITING
        s.record_failure(4, TrackingStatus.INVALID_AUDIO, ErrorCode.MALFORMED_AUDIO),
        s.record_failure(5, TrackingStatus.PROCESSING_ERROR, ErrorCode.PROVIDER_TIMEOUT),
        s.update(hyp(6, off=1.0)),
        s.update(hyp(7, off=1.0)),  # OFF_PASSAGE
    ]
    statuses = [d.status for d in decisions]
    assert statuses == [
        TrackingStatus.UNCERTAIN,
        TrackingStatus.WAITING,
        TrackingStatus.INVALID_AUDIO,
        TrackingStatus.PROCESSING_ERROR,
        TrackingStatus.UNCERTAIN,
        TrackingStatus.OFF_PASSAGE,
    ]
    for d in decisions:
        assert d.position is None and d.word_id is None
        assert d.last_valid_position == 5 and d.last_valid_word_id == kept
    assert s.last_valid_position == 5


def test_failures_carry_their_error_code(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    d = s.record_failure(1, TrackingStatus.INVALID_AUDIO, ErrorCode.EMPTY_AUDIO)
    assert d.error_code is ErrorCode.EMPTY_AUDIO
    assert s.current_status is TrackingStatus.INVALID_AUDIO
    with pytest.raises(ContractViolation):
        s.record_failure(2, TrackingStatus.UNCERTAIN, ErrorCode.EMPTY_AUDIO)


def test_recovery_after_a_failure(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    s.record_failure(1, TrackingStatus.PROCESSING_ERROR, ErrorCode.RECOGNITION_FAILED)
    d = s.update(hyp(2, seq_path(3)))
    assert d.status is TrackingStatus.POSITION_AVAILABLE
    assert s.current_status is TrackingStatus.POSITION_AVAILABLE


def test_a_confirmed_restart_moves_the_highlight_back_with_an_event(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    s.update(hyp(1, seq_path(10)))
    d = s.update(hyp(2, cand(4, 5.0, (0, 1, 2, 3, 4, 8, 9, 10), [E.RESTART], restart_from=10)))
    assert d.position == 4
    assert TrackingEvent.RESTART in d.events


# ---------------------------------------------------------------------------
# OFF_PASSAGE
# ---------------------------------------------------------------------------


def test_off_passage_needs_sustained_off_speech(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    assert s.update(hyp(1, off=1.0)).status is TrackingStatus.UNCERTAIN
    assert s.update(hyp(2, off=1.0)).status is TrackingStatus.OFF_PASSAGE


def test_on_passage_speech_breaks_the_off_passage_streak(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    s.update(hyp(1, off=1.0))
    s.update(hyp(2, off=0.25))
    assert s.update(hyp(3, off=1.0)).status is TrackingStatus.UNCERTAIN
    s.update(hyp(4, seq_path(3)))
    assert s.update(hyp(5, off=1.0)).status is TrackingStatus.UNCERTAIN


# ---------------------------------------------------------------------------
# PAUSED (D-033): only pause() produces it
# ---------------------------------------------------------------------------


def test_pause_and_resume(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    s.update(hyp(1, seq_path(3)))
    s.pause()
    assert s.current_status is TrackingStatus.PAUSED
    assert s.last_valid_position == 3
    with pytest.raises(ContractViolation):
        s.pause()
    with pytest.raises(ContractViolation):
        s.update(hyp(2, seq_path(4)))
    s.resume()
    assert s.current_status is TrackingStatus.WAITING
    assert s.anchor().pause_boundary
    with pytest.raises(ContractViolation):
        s.resume()
    d = s.update(hyp(3, seq_path(4)))
    assert d.position == 4
    assert not s.anchor().pause_boundary


def test_paused_is_never_a_decision_status(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(range(0, 10))
    run.silence()
    run.say_texts(["قلم"])
    assert TrackingStatus.PAUSED not in {d.status for d in run.decisions}


# ---------------------------------------------------------------------------
# Sequence numbers
# ---------------------------------------------------------------------------


def test_sequence_numbers_must_increase_across_updates_and_failures(fatiha) -> None:
    s = PassageWordTracker().start(fatiha)
    s.update(hyp(3, seq_path(2)))
    with pytest.raises(ContractViolation):
        s.update(hyp(3, seq_path(3)))
    with pytest.raises(ContractViolation):
        s.record_failure(2, TrackingStatus.INVALID_AUDIO, ErrorCode.EMPTY_AUDIO)
    s.record_failure(4, TrackingStatus.INVALID_AUDIO, ErrorCode.EMPTY_AUDIO)


# ---------------------------------------------------------------------------
# End to end with the text aligner (scripted tokens)
# ---------------------------------------------------------------------------


def test_reciting_al_fatiha_in_order_tracks_every_word_to_the_end(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(range(fatiha.total_words))
    confirmed = run.confirmed_positions()
    assert confirmed == sorted(confirmed)  # never moves backwards
    assert confirmed[-1] == fatiha.total_words - 1
    # After the first few words, each word is confirmed as it is completed.
    assert confirmed[-20:] == list(range(fatiha.total_words - 20, fatiha.total_words))
    for d in run.decisions:
        assert check_decision_against_passage(d, fatiha) == []


def test_the_first_word_alone_is_not_enough(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say([0])
    assert run.last.status is TrackingStatus.UNCERTAIN
    assert run.last.last_valid_position is None


def test_several_words_per_chunk(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(range(fatiha.total_words), per_update=4)
    assert run.last.position == fatiha.total_words - 1


def test_repeated_words_are_confirmed_at_their_own_positions(fatiha) -> None:
    # "ٱلرَّحْمَٰنِ ٱلرَّحِيمِ" occurs in 1:1 and 1:3.
    run = ScriptedRun(fatiha)
    run.say(range(0, 10))
    assert run.last.word_id == "1:3:2"
    assert run.last.position == 9  # not 1:1:4 (position 3), the same text


def test_a_skipped_word_is_reported(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(list(range(0, 10)) + list(range(11, 17)))
    confirmed = [d for d in run.decisions if d.status is TrackingStatus.POSITION_AVAILABLE]
    assert confirmed[-1].position == 16
    skip = next(d for d in confirmed if TrackingEvent.SKIP_DETECTED in d.events)
    assert skip.position == 11
    assert 10 not in run.confirmed_positions()


def test_a_substituted_word_is_passed_after_resync(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(range(0, 10))
    sub = run.say_texts(["قلم"])[0]
    assert sub.status is not TrackingStatus.POSITION_AVAILABLE
    assert sub.last_valid_position == 9
    run.say(range(11, 14))
    assert run.last.position == 13
    assert any(TrackingEvent.LOW_MATCH_WORD in d.events for d in run.decisions)


def test_restarting_an_ayah_moves_back(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(range(0, 20))
    run.silence()
    start = ayah_positions(fatiha, "1:6")[0]
    run.say(ayah_positions(fatiha, "1:6"))
    back = [d for d in run.decisions[21:] if d.status is TrackingStatus.POSITION_AVAILABLE]
    assert back, "the restarted Ayah should be tracked again"
    assert back[-1].position == ayah_positions(fatiha, "1:6")[-1]
    assert back[0].position >= start
    assert any(TrackingEvent.RESTART in d.events for d in back)


def test_off_passage_speech_becomes_off_passage_and_keeps_the_highlight(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(range(0, 8))
    run.say_texts(["كتاب", "قلم", "شمس", "قمر", "نجم", "بحر", "جبل", "ريح"])
    assert run.last.status is TrackingStatus.OFF_PASSAGE
    assert run.last.last_valid_position == 7


def test_low_token_confidence_is_not_confirmed(fatiha) -> None:
    run = ScriptedRun(fatiha)
    run.say(range(0, 6), confidence=0.1)
    assert run.confirmed_positions() == []
    assert run.last.status is TrackingStatus.UNCERTAIN


def test_passage_end_and_surah_boundaries_in_juz30(juz30) -> None:
    run = ScriptedRun(juz30)
    end_78 = ayah_positions(juz30, "78:40")
    run.say(range(end_78[0] - 6, end_78[-1] + 1))
    run.say(ayah_positions(juz30, "79:1"))
    assert run.last.word_id.startswith("79:1:")
    run2 = ScriptedRun(juz30)
    run2.say(range(juz30.total_words - 10, juz30.total_words))
    assert run2.last.position == juz30.total_words - 1
    assert run2.last.word_id == "114:6:3"


def test_tracking_never_changes_the_passage(fatiha) -> None:
    before = [(w.word_id, w.display_text) for w in fatiha.words]
    run = ScriptedRun(fatiha)
    run.say(range(fatiha.total_words))
    assert [(w.word_id, w.display_text) for w in fatiha.words] == before


def test_failed_recognition_is_routed_to_record_failure_not_the_aligner(fatiha) -> None:
    from ml.tracking.vocabulary import RecognitionStatus

    run = ScriptedRun(fatiha)
    run.say(range(0, 5))
    with pytest.raises(ContractViolation):
        run.aligner.update(result(99, status=RecognitionStatus.ERROR), run.tracker.anchor())
    d = run.tracker.record_failure(
        99, TrackingStatus.PROCESSING_ERROR, ErrorCode.RECOGNITION_FAILED
    )
    assert d.last_valid_position == 4
