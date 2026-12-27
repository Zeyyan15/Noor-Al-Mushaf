"""Phase 2 S3: frame-posterior aligner (``ml/acoustic/posterior_aligner.py``).

Synthetic frame posteriors only (``ml/tests/posterior_script.py``); no audio
and no model. Decisions come from the unchanged A4 ``PassageWordTracker``.
These tests check the alignment logic, not the accuracy of any real model.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import math

import numpy as np
import pytest

import ml.acoustic.posterior_aligner as module
from ml.acoustic.letter_units import LETTERS_DIACRITICS_V1, LETTERS_V1, word_unit_ids
from ml.acoustic.posterior_aligner import (
    POSTERIOR_ALIGNER_COMPONENT,
    PosteriorAligner,
    PosteriorAlignerConfig,
)
from ml.tests.posterior_script import (
    FRAME_SHIFT_MS,
    FrameBuilder,
    PosteriorRun,
    frame_row,
    posteriors_result,
)
from ml.tests.tracking_script import ayah_positions, passage, result
from ml.tracking.contracts import (
    AlignmentAnchor,
    ContractViolation,
    FramePosteriors,
    PassageAligner,
    ProviderCapabilities,
    RecognitionResult,
    RecognitionTimings,
    check_hypotheses_within_passage,
)
from ml.tracking.vocabulary import (
    AudioActivity,
    ErrorCode,
    ProviderKind,
    RecognitionStatus,
    TrackingEvent,
    TrackingStatus,
    UncertaintyReason,
    UnitType,
)

ANCHOR = AlignmentAnchor(last_valid_position=None, recitation_started=False)
NOISE = "\u0638\u063a\u0636\u062b\u0638\u063a\u0636"  # ظغضثظغض: not a passage word


@pytest.fixture(scope="module")
def fatiha():
    return passage(1, 1, 1, 7)


@pytest.fixture(scope="module")
def juz30():
    return passage(78, 1, 114, 6)


def _assert_hypotheses_in_passage(run: PosteriorRun) -> None:
    for h in run.hypotheses:
        assert check_hypotheses_within_passage(h, run.passage) == []
        assert h.aligner == POSTERIOR_ALIGNER_COMPONENT


# -- contract ----------------------------------------------------------------------------


def test_implements_the_existing_passage_aligner_protocol(fatiha) -> None:
    aligner = PosteriorAligner()
    assert isinstance(aligner, PassageAligner)
    assert aligner.component.component_id == "ctc-posterior-aligner"
    session = aligner.start(fatiha)
    assert hasattr(session, "update") and hasattr(session, "close")


def test_accepts_only_posteriors_over_its_inventory() -> None:
    aligner = PosteriorAligner()

    def caps(**kw):
        base = dict(
            unit_type=UnitType.CHAR,
            emits_tokens=False,
            emits_token_timing=False,
            emits_confidence=False,
            emits_frame_posteriors=True,
            unit_inventory_id="ar-letters-v1",
        )
        base.update(kw)
        return ProviderCapabilities(**base)

    assert aligner.accepts(caps())
    assert not aligner.accepts(caps(unit_inventory_id="ar-letters-diacritics-v1"))
    assert not aligner.accepts(
        caps(emits_frame_posteriors=False, emits_tokens=True, unit_inventory_id=None)
    )
    assert PosteriorAligner(inventory=LETTERS_DIACRITICS_V1).accepts(
        caps(unit_inventory_id="ar-letters-diacritics-v1")
    )


def test_module_imports_no_model_framework_or_backend() -> None:
    tree = ast.parse(inspect.getsource(module))
    imported = {
        (node.module or "").split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert imported <= {"__future__", "math", "time", "collections", "dataclasses", "numpy", "ml"}


@pytest.mark.parametrize(
    "field_name",
    ["max_window_frames", "max_candidates", "pause_ms", "rival_tries", "off_passage_frames"],
)
def test_config_rejects_non_positive_sizes(field_name) -> None:
    with pytest.raises(ContractViolation):
        PosteriorAlignerConfig(**{field_name: 0})


def test_config_rejects_bad_values() -> None:
    with pytest.raises(ContractViolation):
        PosteriorAlignerConfig(max_restart_words=2, max_back_words=5)
    with pytest.raises(ContractViolation):
        PosteriorAlignerConfig(skip_log_penalty=-1)
    with pytest.raises(ContractViolation):
        PosteriorAlignerConfig(word_match_credit=0)
    with pytest.raises(ContractViolation):
        PosteriorAlignerConfig(credit_gap_scale=math.inf)


# -- input checks -----------------------------------------------------------------------------


def _frames(n: int, *, inventory=LETTERS_V1, start_ms: int = 0, shift: float = FRAME_SHIFT_MS):
    return FramePosteriors(
        unit_inventory_id=inventory.inventory_id,
        unit_inventory=inventory.units,
        blank_index=inventory.blank_index,
        frame_shift_ms=shift,
        start_ms=start_ms,
        log_probs=np.vstack(
            [frame_row(inventory.blank_index, inventory, 0.9) for _ in range(n)]
        ).astype(np.float32),
    )


def _with_frames(seq: int, frames: FramePosteriors) -> RecognitionResult:
    return RecognitionResult(
        provider_id="synthetic",
        provider_kind=ProviderKind.SCRIPTED,
        provider_version="t",
        sequence_number=seq,
        status=RecognitionStatus.OK,
        timings=RecognitionTimings(inference_ms=0.0),
        frame_posteriors=frames,
    )


def test_wrong_inventory_is_rejected(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    with pytest.raises(ContractViolation, match="inventory"):
        session.update(_with_frames(1, _frames(3, inventory=LETTERS_DIACRITICS_V1)), ANCHOR)


def test_relabelled_inventory_is_rejected(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    good = _frames(2)
    labels = list(good.unit_inventory)
    labels[2], labels[3] = labels[3], labels[2]
    bad = dataclasses.replace(good, unit_inventory=tuple(labels))
    with pytest.raises(ContractViolation, match="labels"):
        session.update(_with_frames(1, bad), ANCHOR)


def test_frame_shift_must_stay_constant(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    session.update(_with_frames(1, _frames(2)), ANCHOR)
    with pytest.raises(ContractViolation, match="frame_shift"):
        session.update(_with_frames(2, _frames(2, start_ms=40, shift=10.0)), ANCHOR)


def test_overlapping_frames_are_rejected(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    session.update(_with_frames(1, _frames(10)), ANCHOR)
    with pytest.raises(ContractViolation, match="overlapping"):
        session.update(_with_frames(2, _frames(5, start_ms=100)), ANCHOR)


def test_sequence_numbers_must_increase(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    session.update(_with_frames(5, _frames(2)), ANCHOR)
    with pytest.raises(ContractViolation, match="sequence"):
        session.update(_with_frames(5, _frames(2, start_ms=40)), ANCHOR)


def test_failed_results_are_not_aligned(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    failed = RecognitionResult(
        provider_id="synthetic",
        provider_kind=ProviderKind.SCRIPTED,
        provider_version="t",
        sequence_number=1,
        status=RecognitionStatus.ERROR,
        timings=RecognitionTimings(inference_ms=0.0),
        error_code=ErrorCode.RECOGNITION_FAILED,
    )
    with pytest.raises(ContractViolation, match="record_failure"):
        session.update(failed, ANCHOR)


def test_closed_session_refuses_updates_and_drops_frames(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    session.update(_with_frames(1, _frames(4)), ANCHOR)
    session.close()
    assert len(session._bp) == 0 and len(session._rows) == 0
    with pytest.raises(ContractViolation, match="closed"):
        session.update(_with_frames(2, _frames(2, start_ms=80)), ANCHOR)


# -- empty and insufficient input ---------------------------------------------------------------


def test_result_without_posteriors_waits(fatiha) -> None:
    run = PosteriorRun(fatiha)
    decision = run.send(result(1))
    assert decision.status is TrackingStatus.WAITING
    assert run.hypotheses[-1].candidates == ()
    assert run.hypotheses[-1].audio_activity is AudioActivity.UNKNOWN


def test_no_speech_result_waits(fatiha) -> None:
    run = PosteriorRun(fatiha)
    decision = run.send(result(1, status=RecognitionStatus.NO_SPEECH))
    assert decision.status is TrackingStatus.WAITING
    assert run.hypotheses[-1].audio_activity is AudioActivity.NO_SPEECH


def test_silence_frames_wait(fatiha) -> None:
    run = PosteriorRun(fatiha)
    decision = run.silence()
    assert decision.status is TrackingStatus.WAITING
    assert decision.position is None
    assert run.hypotheses[-1].audio_activity is AudioActivity.NO_SPEECH


def test_a_word_still_being_heard_is_not_evaluated(fatiha) -> None:
    run = PosteriorRun(fatiha)
    decision = run.say([0])[0]
    assert decision.status is TrackingStatus.WAITING  # its end is not known yet


def test_a_single_word_is_insufficient(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say([0])
    decision = run.silence()
    assert decision.status is TrackingStatus.UNCERTAIN
    assert decision.uncertainty_reason is UncertaintyReason.LOW_CONFIDENCE
    assert decision.last_valid_position is None


# -- sequential and incremental alignment --------------------------------------------------------


def test_sequential_reading_confirms_each_word_in_order(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(fatiha.total_words))
    run.silence()
    confirmed = run.confirmed_positions()
    assert confirmed == sorted(confirmed)
    assert confirmed[-1] == fatiha.total_words - 1
    assert set(range(3, fatiha.total_words)) <= set(confirmed)
    _assert_hypotheses_in_passage(run)


def test_the_last_word_waits_for_a_pause(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(fatiha.total_words))
    last = fatiha.total_words - 1
    assert last not in run.confirmed_positions()
    decision = run.silence()
    assert decision.status is TrackingStatus.POSITION_AVAILABLE
    assert decision.position == last
    assert decision.word_id == fatiha.position_to_word_id[last]


@pytest.mark.parametrize("per_update", [2, 3, 7])
def test_several_words_per_update_give_the_same_end(fatiha, per_update) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(fatiha.total_words), per_update=per_update)
    run.silence()
    assert run.last.position == fatiha.total_words - 1
    assert run.confirmed_positions() == sorted(run.confirmed_positions())


def test_a_word_split_across_updates_is_aligned_once_complete(fatiha) -> None:
    run = PosteriorRun(fatiha)
    builder = run.builder
    run.say(range(0, 6))
    rows = builder.word(fatiha.words[6].display_text)
    half = len(rows) // 2
    run.send_rows(rows[:half])
    run.send_rows(rows[half:])
    run.say([7])
    assert run.last.position == 6


def test_word_ids_come_from_the_frozen_passage(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(fatiha.total_words))
    run.silence()
    for d in run.decisions:
        if d.status is TrackingStatus.POSITION_AVAILABLE:
            assert d.word_id == fatiha.position_to_word_id[d.position]


def test_diacritic_inventory_tracks_too(fatiha) -> None:
    run = PosteriorRun(fatiha, builder=FrameBuilder(LETTERS_DIACRITICS_V1))
    run.say(range(fatiha.total_words))
    run.silence()
    assert run.last.position == fatiha.total_words - 1


def test_frames_without_separator_still_track(fatiha) -> None:
    run = PosteriorRun(fatiha, builder=FrameBuilder(separator=False))
    run.say(range(fatiha.total_words))
    run.silence()
    assert run.last.position == fatiha.total_words - 1


def test_longer_frames_per_unit_track(fatiha) -> None:
    run = PosteriorRun(fatiha, builder=FrameBuilder(frames_per_unit=3))
    run.say(range(fatiha.total_words))
    run.silence()
    assert run.last.position == fatiha.total_words - 1


def test_reading_continues_past_the_frame_window(fatiha) -> None:
    run = PosteriorRun(fatiha, aligner_config=PosteriorAlignerConfig(max_window_frames=60))
    run.say(range(fatiha.total_words))
    run.silence()
    assert len(run.aligner._bp) == 60
    assert run.last.position == fatiha.total_words - 1
    assert run.confirmed_positions() == sorted(run.confirmed_positions())


# -- repeated words, Ayah and Surah boundaries -----------------------------------------------------


def test_repeated_words_are_placed_at_their_own_positions(fatiha) -> None:
    # الرحمن الرحيم: 1:1:3-4 and 1:3:1-2. Reading on from 1:2 must confirm 1:3's copy.
    first = fatiha.word_id_to_position["1:3:1"]
    run = PosteriorRun(fatiha)
    run.say(range(0, first + 3))
    assert run.last.position == first + 1
    assert run.last.word_id == "1:3:2"
    early = [fatiha.word_id_to_position["1:1:3"], fatiha.word_id_to_position["1:1:4"]]
    after_1_2 = [
        d.position
        for d in run.decisions
        if d.status is TrackingStatus.POSITION_AVAILABLE and d.position >= first
    ]
    assert not set(after_1_2) & set(early)


def test_tracking_crosses_ayah_and_surah_boundaries(juz30) -> None:
    run = PosteriorRun(juz30)
    run.say_ayahs("112:3", "112:4", "113:1", "113:2")
    run.silence()
    assert run.last.status is TrackingStatus.POSITION_AVAILABLE
    assert run.last.position == ayah_positions(juz30, "113:2")[-1]
    assert run.last.word_id.startswith("113:2:")


def test_passage_start_and_end(juz30) -> None:
    run = PosteriorRun(juz30)
    run.say_ayahs("114:4", "114:5", "114:6")
    run.silence()
    assert run.last.position == juz30.total_words - 1
    assert run.last.word_id.startswith("114:6:")


# -- skips, restarts and wrong words -----------------------------------------------------------------


def test_a_skipped_word_is_jumped_with_a_skip_event(fatiha) -> None:
    skipped = fatiha.word_id_to_position["1:5:2"]
    run = PosteriorRun(fatiha)
    run.say([p for p in range(0, skipped + 6) if p != skipped])
    assert skipped not in run.confirmed_positions()
    assert run.last.position == skipped + 4
    assert any(TrackingEvent.SKIP_DETECTED in d.events for d in run.decisions)


def test_too_long_a_skip_is_never_confirmed_on_its_first_word(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(0, 8))
    before = run.last.last_valid_position
    run.say([20])  # jump of 12 words, beyond max_skip_words
    run.silence()
    assert run.last.position != 20
    assert run.last.last_valid_position in (before, 7, None) or run.last.last_valid_position < 20


def test_restart_moves_the_highlight_back(fatiha) -> None:
    ayah2 = ayah_positions(fatiha, "1:2")
    run = PosteriorRun(fatiha)
    run.say(range(0, ayah2[-1] + 1))
    run.silence()
    assert run.last.position == ayah2[-1]
    run.say(ayah2)
    run.silence()
    assert run.last.position == ayah2[-1]
    moved_back = [
        d
        for d in run.decisions
        if d.status is TrackingStatus.POSITION_AVAILABLE and TrackingEvent.RESTART in d.events
    ]
    assert moved_back
    assert all(ayah2[0] <= d.position <= ayah2[-1] for d in moved_back)


def test_a_wrong_word_is_not_confirmed_and_tracking_resyncs(fatiha) -> None:
    wrong = fatiha.word_id_to_position["1:6:2"]
    run = PosteriorRun(fatiha)
    run.say(range(0, wrong))
    run.say_texts([NOISE])
    run.say(range(wrong + 1, fatiha.total_words))
    run.silence()
    assert wrong not in run.confirmed_positions()
    assert run.last.position == fatiha.total_words - 1


def test_low_confidence_frames_are_not_confirmed(fatiha) -> None:
    """The reference letter is only the second most likely unit in every frame."""
    run = PosteriorRun(fatiha)
    run.say(range(0, 6))
    confirmed_before = run.last.last_valid_position
    inv = run.builder.inventory
    rows = []
    for pos in (6, 7, 8):
        ids = word_unit_ids(fatiha.words[pos].display_text)
        for unit in ids:
            row = np.full(inv.size, math.log(0.05 / (inv.size - 2)), dtype=np.float32)
            row[unit] = math.log(0.3)
            row[(unit + 7) % (inv.size - 2) + 2] = math.log(0.65)
            rows.append(row)
            rows.append(frame_row(inv.blank_index, inv, 0.9))
        rows.extend(run.builder.blank(2))
    run.send_rows(rows)
    run.silence()
    assert not set(run.confirmed_positions()) & {6, 7, 8}
    assert run.last.last_valid_position == confirmed_before or (
        run.last.last_valid_position is not None and run.last.last_valid_position < 6
    )


# -- off-passage speech and keep-last-valid ---------------------------------------------------------


def test_off_passage_speech_keeps_the_last_highlight(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(0, 10))
    last_valid = run.last.last_valid_position
    assert last_valid is not None
    statuses = [d.status for d in run.say_texts([NOISE] * 4)]
    assert TrackingStatus.POSITION_AVAILABLE not in statuses[1:]
    assert TrackingStatus.OFF_PASSAGE in statuses or TrackingStatus.UNCERTAIN in statuses
    assert run.last.last_valid_position == last_valid
    assert run.hypotheses[-1].off_passage_score is not None
    assert run.hypotheses[-1].off_passage_score > 0.5


def test_sustained_off_passage_speech_reports_off_passage(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(0, 10))
    run.say_texts([NOISE] * 6)
    assert run.last.status is TrackingStatus.OFF_PASSAGE
    assert run.last.position is None
    assert run.last.last_valid_position is not None


def test_only_position_available_moves_the_highlight(fatiha) -> None:
    run = PosteriorRun(fatiha)
    run.say(range(0, 12))
    run.say_texts([NOISE] * 3)
    run.silence()
    run.say(range(12, 18))
    previous = None
    for d in run.decisions:
        if d.status is not TrackingStatus.POSITION_AVAILABLE:
            assert d.position is None
            assert d.last_valid_position == previous
        previous = d.last_valid_position


def test_a_time_gap_between_chunks_counts_as_a_pause(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    session.update(_with_frames(1, _frames(4)), ANCHOR)
    session.update(_with_frames(2, _frames(4, start_ms=80 + 1000)), ANCHOR)
    assert 4 in session._pause_marks


def test_pause_boundary_from_the_anchor_is_recorded(fatiha) -> None:
    session = PosteriorAligner().start(fatiha)
    session.update(_with_frames(1, _frames(4)), ANCHOR)
    anchor = AlignmentAnchor(last_valid_position=None, recitation_started=True, pause_boundary=True)
    session.update(_with_frames(2, _frames(4, start_ms=80)), anchor)
    assert 4 in session._pause_marks


def test_results_are_reproducible(fatiha) -> None:
    def run_once():
        run = PosteriorRun(fatiha)
        run.say(range(fatiha.total_words), per_update=2)
        run.silence()
        return [(d.status, d.position, d.uncertainty_reason) for d in run.decisions]

    assert run_once() == run_once()


def test_posteriors_result_helper_builds_valid_results() -> None:
    builder = FrameBuilder()
    rows = builder.word("\u0628\u0633\u0645")
    rec = posteriors_result(1, rows, 0)
    assert rec.frame_posteriors is not None
    assert rec.frame_posteriors.num_frames == len(rows)
