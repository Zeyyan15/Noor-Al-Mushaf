"""Tests for the A1 recognition/alignment/tracking contracts (no models, no audio files)."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
import pytest

from ml.data.quran_passages import AssembledPassage, assemble_passage
from ml.tracking import contracts as c
from ml.tracking.vocabulary import (
    HIGHLIGHT_MOVING_STATUSES,
    INVALID_AUDIO_CODES,
    PROCESSED_CHUNK_STATUSES,
    PROCESSING_ERROR_CODES,
    AudioActivity,
    ErrorCode,
    EvidenceKind,
    ProviderKind,
    RecognitionStatus,
    TrackingStatus,
    UncertaintyReason,
    UnitType,
)

TRACKING_DIR = Path(__file__).resolve().parents[1] / "tracking"
ALLOWED_IMPORT_ROOTS = {
    "__future__",
    "collections",
    "dataclasses",
    "enum",
    "math",
    "numbers",
    "typing",
    "uuid",
    "time",  # A4: measuring alignment_ms
    "numpy",
    "ml",
}
ALLOWED_ML_MODULES = {
    "ml.data.quran_passages",
    "ml.tracking.vocabulary",
    "ml.tracking.contracts",
    # A4 (architecture §6: aligners may use the frozen matching normaliser).
    "ml.preprocessing.arabic_text",
    "ml.tracking.text_matching",
    "ml.tracking.identical_ayahs",
    "ml.tracking.text_aligner",
    "ml.tracking.word_tracker",
}


@pytest.fixture(scope="module")
def fatiha() -> AssembledPassage:
    return assemble_passage(1, 1, 1, 7)


def _timings() -> c.RecognitionTimings:
    return c.RecognitionTimings(inference_ms=1.0)


def _caps(**overrides: object) -> c.ProviderCapabilities:
    values: dict[str, object] = {
        "unit_type": UnitType.CHAR,
        "emits_tokens": True,
        "emits_token_timing": False,
        "emits_confidence": False,
        "emits_frame_posteriors": False,
    }
    values.update(overrides)
    return c.ProviderCapabilities(**values)  # type: ignore[arg-type]


def _info(kind: ProviderKind = ProviderKind.SCRIPTED, **caps: object) -> c.ProviderInfo:
    licence = None if kind is ProviderKind.SCRIPTED else "ACOUSTIC_MODEL_EXPERIMENT_DESIGN §3.5.x"
    return c.ProviderInfo("test-provider", "0.0.1", kind, _caps(**caps), licence_ref=licence)


def _posteriors(
    frames: int = 3, inventory: tuple[str, ...] = ("<b>", "|", "ا")
) -> c.FramePosteriors:
    return c.FramePosteriors(
        unit_inventory_id="letters-v0-test",
        unit_inventory=inventory,
        blank_index=0,
        frame_shift_ms=20.0,
        start_ms=0,
        log_probs=np.zeros((frames, len(inventory)), dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Architecture boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_path", sorted(TRACKING_DIR.glob("*.py")), ids=lambda p: p.name)
def test_tracking_modules_import_no_model_web_or_backend_code(module_path: Path) -> None:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            root = name.split(".")[0]
            assert root in ALLOWED_IMPORT_ROOTS, f"{module_path.name} imports {name}"
            if root == "ml":
                assert name in ALLOWED_ML_MODULES, f"{module_path.name} imports {name}"


def test_provider_process_receives_no_reference_text() -> None:
    params = list(inspect.signature(c.RecognitionProvider.process).parameters)
    assert params == ["self", "handle", "chunk"]


def test_aligner_and_tracker_interfaces_take_only_contract_types() -> None:
    assert list(inspect.signature(c.PassageAligner.start).parameters) == ["self", "passage"]
    assert list(inspect.signature(c.AlignmentSession.update).parameters) == [
        "self",
        "result",
        "anchor",
    ]
    assert list(inspect.signature(c.TrackingSession.update).parameters) == [
        "self",
        "hypotheses",
    ]


def test_protocols_are_structural_and_runtime_checkable() -> None:
    class _Handle:
        def __init__(self, session_id: UUID) -> None:
            self._session_id = session_id

        @property
        def session_id(self) -> UUID:
            return self._session_id

    class _ShapeOnlyProvider:
        """Interface-shape double only; not the A7 scripted provider."""

        @property
        def info(self) -> c.ProviderInfo:
            return _info()

        def load(self) -> None:
            return None

        def health(self) -> c.ProviderHealth:
            return c.ProviderHealth(ready=True)

        def open_stream(self, session_id: UUID) -> _Handle:
            return _Handle(session_id)

        def process(self, handle: _Handle, chunk: c.AudioChunk) -> c.RecognitionResult:
            return c.RecognitionResult(
                "test-provider",
                ProviderKind.SCRIPTED,
                "0.0.1",
                chunk.sequence_number,
                RecognitionStatus.NO_SPEECH,
                _timings(),
            )

        def close_stream(self, handle: _Handle) -> None:
            return None

    provider = _ShapeOnlyProvider()
    assert isinstance(provider, c.RecognitionProvider)
    assert isinstance(provider.open_stream(uuid4()), c.StreamHandle)
    assert not isinstance(object(), c.RecognitionProvider)


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------


def test_status_vocabulary_is_the_agreed_set() -> None:
    assert [s.value for s in TrackingStatus] == [
        "WAITING",
        "POSITION_AVAILABLE",
        "UNCERTAIN",
        "PAUSED",
        "OFF_PASSAGE",
        "INVALID_AUDIO",
        "PROCESSING_ERROR",
    ]
    assert "UNPROCESSED" not in TrackingStatus.__members__
    assert HIGHLIGHT_MOVING_STATUSES == {TrackingStatus.POSITION_AVAILABLE}
    assert not INVALID_AUDIO_CODES & PROCESSING_ERROR_CODES


def test_processed_chunks_never_report_failure_or_deliberate_pause() -> None:
    assert PROCESSED_CHUNK_STATUSES == {
        TrackingStatus.POSITION_AVAILABLE,
        TrackingStatus.UNCERTAIN,
        TrackingStatus.WAITING,
        TrackingStatus.OFF_PASSAGE,
    }
    for status in (
        TrackingStatus.INVALID_AUDIO,
        TrackingStatus.PROCESSING_ERROR,
        TrackingStatus.PAUSED,
    ):
        assert status not in PROCESSED_CHUNK_STATUSES


def test_tracker_supports_deliberate_pause_and_resume() -> None:
    for name in ("pause", "resume"):
        assert list(inspect.signature(getattr(c.TrackingSession, name)).parameters) == ["self"]
    assert "current_status" in dir(c.TrackingSession)


# ---------------------------------------------------------------------------
# AudioChunk
# ---------------------------------------------------------------------------


def test_audio_chunk_valid_and_repr_hides_audio() -> None:
    chunk = c.AudioChunk(uuid4(), 0, 0, b"\x01\x02" * 8000)
    assert chunk.num_samples == 8000
    assert chunk.duration_ms == 500.0
    assert chunk.stream_end_ms == 500.0
    assert "samples" not in repr(chunk)
    assert "\\x01" not in repr(chunk)


@pytest.mark.parametrize(
    ("samples", "rate", "channels", "code"),
    [
        (b"", 16000, 1, ErrorCode.EMPTY_AUDIO),
        (b"\x00\x00\x00", 16000, 1, ErrorCode.MALFORMED_AUDIO),
        (b"\x00\x00", 44100, 1, ErrorCode.UNSUPPORTED_AUDIO_FORMAT),
        (b"\x00\x00", 16000, 2, ErrorCode.UNSUPPORTED_AUDIO_FORMAT),
    ],
)
def test_audio_chunk_invalid_audio_maps_to_error_code(
    samples: bytes, rate: int, channels: int, code: ErrorCode
) -> None:
    with pytest.raises(c.InvalidAudioError) as info:
        c.AudioChunk(uuid4(), 0, 0, samples, sample_rate_hz=rate, channels=channels)
    assert info.value.error_code is code


def test_audio_chunk_rejects_bad_sequence_numbers() -> None:
    with pytest.raises(c.ContractViolation):
        c.AudioChunk(uuid4(), -1, 0, b"\x00\x00")
    with pytest.raises(c.ContractViolation):
        c.AudioChunk(uuid4(), True, 0, b"\x00\x00")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Provider output
# ---------------------------------------------------------------------------


def test_token_rules() -> None:
    c.Token("ب", UnitType.CHAR, 0, 40, 0.5)
    c.Token("بسم", UnitType.WORD)
    with pytest.raises(c.ContractViolation):
        c.Token("ب", UnitType.CHAR, start_ms=10)
    with pytest.raises(c.ContractViolation):
        c.Token("ب", UnitType.CHAR, 50, 40)
    with pytest.raises(c.ContractViolation):
        c.Token("ب", UnitType.CHAR, confidence=1.5)
    with pytest.raises(c.ContractViolation):
        c.Token("", UnitType.CHAR)


def test_frame_posteriors_shape_dtype_and_read_only() -> None:
    source = np.zeros((4, 3), dtype=np.float32)
    posteriors = c.FramePosteriors("inv", ("<b>", "|", "ا"), 0, 20.0, 100, source)
    assert posteriors.num_frames == 4
    assert posteriors.end_ms == 180.0
    assert not posteriors.log_probs.flags.writeable
    assert source.flags.writeable, "the caller's array must not be modified"
    assert "log_probs" not in repr(posteriors)
    with pytest.raises(c.ContractViolation):
        c.FramePosteriors("inv", ("<b>", "|"), 0, 20.0, 0, source)
    with pytest.raises(c.ContractViolation):
        c.FramePosteriors("inv", ("<b>", "|", "ا"), 0, 20.0, 0, source.astype(np.float64))
    with pytest.raises(c.ContractViolation):
        c.FramePosteriors("inv", ("<b>", "|", "ا"), 5, 20.0, 0, source)


def test_posterior_only_result_is_valid_for_future_ctc_providers() -> None:
    result = c.RecognitionResult(
        "ctc",
        ProviderKind.TRAINED_ACOUSTIC,
        "1",
        3,
        RecognitionStatus.OK,
        _timings(),
        frame_posteriors=_posteriors(),
    )
    assert result.tokens == ()
    info = c.ProviderInfo(
        "ctc",
        "1",
        ProviderKind.TRAINED_ACOUSTIC,
        _caps(emits_tokens=False, emits_frame_posteriors=True, unit_inventory_id="letters-v0-test"),
        licence_ref="register entry",
    )
    assert c.check_result_conforms(result, info) == []


def test_failed_results_carry_codes_and_no_output() -> None:
    c.RecognitionResult(
        "p",
        ProviderKind.SCRIPTED,
        "1",
        0,
        RecognitionStatus.ERROR,
        _timings(),
        error_code=ErrorCode.PROVIDER_TIMEOUT,
    )
    with pytest.raises(c.ContractViolation):
        c.RecognitionResult("p", ProviderKind.SCRIPTED, "1", 0, RecognitionStatus.ERROR, _timings())
    with pytest.raises(c.ContractViolation):
        c.RecognitionResult(
            "p",
            ProviderKind.SCRIPTED,
            "1",
            0,
            RecognitionStatus.ERROR,
            _timings(),
            tokens=(c.Token("ب", UnitType.CHAR),),
            error_code=ErrorCode.RECOGNITION_FAILED,
        )
    with pytest.raises(c.ContractViolation):
        c.RecognitionResult(
            "p",
            ProviderKind.SCRIPTED,
            "1",
            0,
            RecognitionStatus.INVALID_AUDIO,
            _timings(),
            error_code=ErrorCode.PROVIDER_TIMEOUT,
        )
    with pytest.raises(c.ContractViolation):
        c.RecognitionResult(
            "p",
            ProviderKind.SCRIPTED,
            "1",
            0,
            RecognitionStatus.OK,
            _timings(),
            error_code=ErrorCode.RECOGNITION_FAILED,
        )


def test_real_providers_need_a_licence_reference() -> None:
    _info(ProviderKind.SCRIPTED)
    with pytest.raises(c.ContractViolation):
        c.ProviderInfo("tmp", "1", ProviderKind.TEMPORARY_BASELINE, _caps())
    with pytest.raises(c.ContractViolation):
        c.ProviderInfo("trained", "1", ProviderKind.TRAINED_ACOUSTIC, _caps(), licence_ref=" ")


def test_capability_declarations_must_be_consistent() -> None:
    with pytest.raises(c.ContractViolation):
        _caps(emits_tokens=False)
    with pytest.raises(c.ContractViolation):
        _caps(
            emits_tokens=False,
            emits_frame_posteriors=True,
            emits_confidence=True,
            unit_inventory_id="x",
        )
    with pytest.raises(c.ContractViolation):
        _caps(emits_frame_posteriors=True)


def test_conformance_check_flags_undeclared_output() -> None:
    info = _info()
    result = c.RecognitionResult(
        "test-provider",
        ProviderKind.SCRIPTED,
        "0.0.1",
        0,
        RecognitionStatus.OK,
        _timings(),
        tokens=(c.Token("بسم", UnitType.WORD, 0, 100, 0.9),),
        frame_posteriors=_posteriors(),
    )
    violations = c.check_result_conforms(result, info)
    assert any("unit_type" in v for v in violations)
    assert any("timing" in v for v in violations)
    assert any("confidence" in v for v in violations)
    assert any("frame_posteriors" in v for v in violations)


def test_provider_health_rules() -> None:
    c.ProviderHealth(ready=False, error_code=ErrorCode.PROVIDER_UNAVAILABLE)
    with pytest.raises(c.ContractViolation):
        c.ProviderHealth(ready=False)
    with pytest.raises(c.ContractViolation):
        c.ProviderHealth(ready=True, error_code=ErrorCode.PROVIDER_UNAVAILABLE)


# ---------------------------------------------------------------------------
# Alignment
# ---------------------------------------------------------------------------


def _candidate(end: int, score: float, **extra: object) -> c.AlignmentCandidate:
    values: dict[str, object] = {
        "end_position": end,
        "score": score,
        "covered_positions": (end,),
        "evidence": frozenset({EvidenceKind.CONTINUOUS_PATH}),
    }
    values.update(extra)
    return c.AlignmentCandidate(**values)  # type: ignore[arg-type]


def test_alignment_candidate_invariants() -> None:
    _candidate(
        5,
        -1.0,
        covered_positions=(3, 5),
        skipped_positions=(4,),
        evidence=frozenset({EvidenceKind.SKIP}),
    )
    _candidate(2, -1.0, restart_from_position=6, evidence=frozenset({EvidenceKind.RESTART}))
    with pytest.raises(c.ContractViolation):
        _candidate(5, -1.0, covered_positions=(4,))
    with pytest.raises(c.ContractViolation):
        _candidate(5, -1.0, covered_positions=(5, 3))
    with pytest.raises(c.ContractViolation):
        _candidate(5, -1.0, skipped_positions=(4,))
    with pytest.raises(c.ContractViolation):
        _candidate(5, -1.0, evidence=frozenset({EvidenceKind.RESTART}))
    with pytest.raises(c.ContractViolation):
        _candidate(5, float("nan"))


def test_hypotheses_ordering_and_margin_rules(fatiha: AssembledPassage) -> None:
    aligner = c.ComponentInfo("text-token-aligner", "0")
    good = c.AlignmentHypotheses(
        0, aligner, AudioActivity.SPEECH, (_candidate(4, -1.0), _candidate(9, -2.0)), 1.0
    )
    assert c.check_hypotheses_within_passage(good, fatiha) == []
    with pytest.raises(c.ContractViolation):
        c.AlignmentHypotheses(
            0, aligner, AudioActivity.SPEECH, (_candidate(4, -2.0), _candidate(9, -1.0)), 1.0
        )
    with pytest.raises(c.ContractViolation):
        c.AlignmentHypotheses(0, aligner, AudioActivity.SPEECH, (_candidate(4, -1.0),), 1.0)
    outside = c.AlignmentHypotheses(
        0, aligner, AudioActivity.SPEECH, (_candidate(fatiha.total_words, -1.0),), None
    )
    assert c.check_hypotheses_within_passage(outside, fatiha)


def test_anchor_is_window_context_only() -> None:
    anchor = c.AlignmentAnchor(last_valid_position=None, recitation_started=False)
    assert anchor.last_valid_position is None
    assert anchor.pause_boundary is False
    after_pause = c.AlignmentAnchor(5, recitation_started=True, pause_boundary=True)
    assert after_pause.pause_boundary is True
    with pytest.raises(c.ContractViolation):
        c.AlignmentAnchor(last_valid_position=-1, recitation_started=True)


# ---------------------------------------------------------------------------
# Tracking decisions
# ---------------------------------------------------------------------------


def test_position_available_sets_last_valid(fatiha: AssembledPassage) -> None:
    decision = c.TrackingDecision(
        7, TrackingStatus.POSITION_AVAILABLE, 0, "1:1:1", 0, "1:1:1", score=0.4
    )
    assert c.check_decision_against_passage(decision, fatiha) == []
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(7, TrackingStatus.POSITION_AVAILABLE, 1, "1:1:2", 0, "1:1:1")


@pytest.mark.parametrize(
    ("status", "reason", "code"),
    [
        (TrackingStatus.WAITING, None, None),
        (TrackingStatus.UNCERTAIN, UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED, None),
        (TrackingStatus.PAUSED, None, None),
        (TrackingStatus.OFF_PASSAGE, None, None),
        (TrackingStatus.INVALID_AUDIO, None, ErrorCode.EMPTY_AUDIO),
        (TrackingStatus.PROCESSING_ERROR, None, ErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_non_confirming_statuses_retain_last_valid_and_carry_no_position(
    status: TrackingStatus, reason: UncertaintyReason | None, code: ErrorCode | None
) -> None:
    kept = c.TrackingDecision(
        1, status, None, None, 3, "1:2:1", uncertainty_reason=reason, error_code=code
    )
    assert kept.last_valid_position == 3
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(
            1, status, 3, "1:2:1", 3, "1:2:1", uncertainty_reason=reason, error_code=code
        )


def test_status_specific_fields_are_enforced() -> None:
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(1, TrackingStatus.UNCERTAIN, None, None, None, None)
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(
            1,
            TrackingStatus.PAUSED,
            None,
            None,
            None,
            None,
            uncertainty_reason=UncertaintyReason.LOW_MARGIN,
        )
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(
            1,
            TrackingStatus.PROCESSING_ERROR,
            None,
            None,
            None,
            None,
            error_code=ErrorCode.EMPTY_AUDIO,
        )
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(1, TrackingStatus.INVALID_AUDIO, None, None, None, None)
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(1, TrackingStatus.WAITING, None, None, 2, None)
    with pytest.raises(c.ContractViolation):
        c.TrackingDecision(
            1,
            TrackingStatus.POSITION_AVAILABLE,
            0,
            "1:1:1",
            0,
            "1:1:1",
            score=1.5,
            score_calibrated=True,
        )


def test_word_ids_must_match_the_frozen_passage_map(fatiha: AssembledPassage) -> None:
    wrong = c.TrackingDecision(2, TrackingStatus.PAUSED, None, None, 0, "1:1:2")
    assert c.check_decision_against_passage(wrong, fatiha)
    outside = c.TrackingDecision(2, TrackingStatus.PAUSED, None, None, 29, "1:7:10")
    assert c.check_decision_against_passage(outside, fatiha)
    last = fatiha.total_words - 1
    ok = c.TrackingDecision(2, TrackingStatus.PAUSED, None, None, last, "1:7:9")
    assert c.check_decision_against_passage(ok, fatiha) == []
