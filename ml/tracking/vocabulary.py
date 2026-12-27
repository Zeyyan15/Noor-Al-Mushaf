"""Shared status vocabulary for recognition, alignment, tracking and the REST API.

Implementation Phase 1, milestone A1 (``docs/PHASE1_ARCHITECTURE.md`` §4).

Every enum value here is a binding wire value. The frontend mirrors the
API-visible enums in ``frontend/src/api/contracts.ts``; a backend test checks
that both lists are identical.

API-visible enums: ``TrackingStatus``, ``SessionState``, ``ProviderKind``,
``ErrorCode``, ``TrackingEvent``, ``UncertaintyReason``.

Internal-only enums (never sent to the frontend): ``RecognitionStatus``,
``AudioActivity``, ``EvidenceKind``, ``UnitType``.
"""

from __future__ import annotations

from enum import StrEnum


class TrackingStatus(StrEnum):
    """Status of one tracking decision, shared by tracker, API and UI.

    Only ``POSITION_AVAILABLE`` moves the highlight. Every other status keeps
    the last valid highlight (``D-006``). The SRS Algorithm 1 value
    ``UNPROCESSED`` is not part of this vocabulary: it is the local initial
    value of one processing call and is never returned.

    ``WAITING``: the system is waiting for audio or for an operation to proceed
    (session start, after resume, or no recitation speech in the newest audio;
    SRS CIR-05). ``PAUSED``: the user has deliberately paused recitation
    (API-11); it is never inferred from silence (``D-033``).
    """

    WAITING = "WAITING"
    POSITION_AVAILABLE = "POSITION_AVAILABLE"
    UNCERTAIN = "UNCERTAIN"
    PAUSED = "PAUSED"
    OFF_PASSAGE = "OFF_PASSAGE"
    INVALID_AUDIO = "INVALID_AUDIO"
    PROCESSING_ERROR = "PROCESSING_ERROR"


class SessionState(StrEnum):
    """Lifecycle state of a recitation session (separate from ``TrackingStatus``)."""

    CREATED = "CREATED"
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    EXPIRED = "EXPIRED"


class ProviderKind(StrEnum):
    """The three kinds of recognition (``D-031``; plan §3.5)."""

    SCRIPTED = "SCRIPTED"
    TEMPORARY_BASELINE = "TEMPORARY_BASELINE"
    TRAINED_ACOUSTIC = "TRAINED_ACOUSTIC"


class UnitType(StrEnum):
    """Unit of a recognition token or of a frame-posterior inventory."""

    CHAR = "char"
    WORD = "word"
    PHONEME = "phoneme"
    SUBWORD = "subword"


class RecognitionStatus(StrEnum):
    """Provider-level result status (internal; mapped to ``TrackingStatus``)."""

    OK = "OK"
    NO_SPEECH = "NO_SPEECH"
    INVALID_AUDIO = "INVALID_AUDIO"
    ERROR = "ERROR"


class AudioActivity(StrEnum):
    """Speech activity of the newest audio, as seen by the aligner (internal)."""

    SPEECH = "SPEECH"
    NO_SPEECH = "NO_SPEECH"
    UNKNOWN = "UNKNOWN"


class EvidenceKind(StrEnum):
    """Kinds of audio evidence behind an alignment candidate (internal).

    ``FOLLOWING_AYAH`` and ``SAME_BREATH_PRECEDING`` are the only two routes by
    which an identical-Ayah ambiguity may be resolved (``D-027`` rules 1 and 2).
    ``SAME_BREATH_PRECEDING`` may be set only when the preceding words are in
    the current audio, independently matched, and lead into the repeat with no
    pause (``D-027`` conditions 1-2). Continuity with a stored position is
    never an evidence kind.
    """

    CONTINUOUS_PATH = "CONTINUOUS_PATH"
    FOLLOWING_AYAH = "FOLLOWING_AYAH"
    SAME_BREATH_PRECEDING = "SAME_BREATH_PRECEDING"
    RESTART = "RESTART"
    SKIP = "SKIP"


class TrackingEvent(StrEnum):
    """Events attached to a tracking decision (logged; optional UI hints)."""

    RESTART = "RESTART"
    SKIP_DETECTED = "SKIP_DETECTED"
    LOW_MATCH_WORD = "LOW_MATCH_WORD"
    AMBIGUITY_RESOLVED = "AMBIGUITY_RESOLVED"


class UncertaintyReason(StrEnum):
    """Why a decision is ``UNCERTAIN`` (required exactly when status is ``UNCERTAIN``)."""

    NO_CANDIDATE = "NO_CANDIDATE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    LOW_MARGIN = "LOW_MARGIN"
    IDENTICAL_AYAH_UNRESOLVED = "IDENTICAL_AYAH_UNRESOLVED"


class ErrorCode(StrEnum):
    """Machine-readable error codes for tracking decisions and API error bodies."""

    # Application status INVALID_AUDIO (HTTP 400/415/422 with an ErrorBody).
    EMPTY_AUDIO = "EMPTY_AUDIO"
    MALFORMED_AUDIO = "MALFORMED_AUDIO"
    UNSUPPORTED_AUDIO_FORMAT = "UNSUPPORTED_AUDIO_FORMAT"
    UNUSABLE_AUDIO = "UNUSABLE_AUDIO"
    # Application status PROCESSING_ERROR (HTTP 500/503 with an ErrorBody).
    PREPROCESSING_FAILED = "PREPROCESSING_FAILED"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    PROVIDER_TIMEOUT = "PROVIDER_TIMEOUT"
    RECOGNITION_FAILED = "RECOGNITION_FAILED"
    ALIGNMENT_FAILED = "ALIGNMENT_FAILED"
    TRACKING_FAILED = "TRACKING_FAILED"
    # Request-level errors (HTTP 4xx/5xx with an ErrorBody).
    VALIDATION_ERROR = "VALIDATION_ERROR"
    INVALID_PASSAGE_ID = "INVALID_PASSAGE_ID"
    INVALID_PASSAGE_RANGE = "INVALID_PASSAGE_RANGE"
    OUT_OF_MVP_SCOPE = "OUT_OF_MVP_SCOPE"
    PASSAGE_NOT_FOUND = "PASSAGE_NOT_FOUND"
    SESSION_NOT_FOUND = "SESSION_NOT_FOUND"
    SESSION_NOT_ACTIVE = "SESSION_NOT_ACTIVE"
    SESSION_PAUSED = "SESSION_PAUSED"
    SEQUENCE_GAP = "SEQUENCE_GAP"
    DUPLICATE_SEQUENCE = "DUPLICATE_SEQUENCE"
    MISSING_HEADER = "MISSING_HEADER"
    INVALID_HEADER = "INVALID_HEADER"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    POSITION_NOT_VALIDATED = "POSITION_NOT_VALIDATED"
    # D-037 (A10 follow-up): no such route / method not supported on the route.
    ROUTE_NOT_FOUND = "ROUTE_NOT_FOUND"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"
    # D-039 (A11): opt-in saved progress and preferences.
    ANONYMOUS_TOKEN_INVALID = "ANONYMOUS_TOKEN_INVALID"
    PROGRESS_DISABLED = "PROGRESS_DISABLED"
    STORAGE_UNAVAILABLE = "STORAGE_UNAVAILABLE"
    INTERNAL_ERROR = "INTERNAL_ERROR"


INVALID_AUDIO_CODES: frozenset[ErrorCode] = frozenset(
    {
        ErrorCode.EMPTY_AUDIO,
        ErrorCode.MALFORMED_AUDIO,
        ErrorCode.UNSUPPORTED_AUDIO_FORMAT,
        ErrorCode.UNUSABLE_AUDIO,
    }
)
"""Error codes allowed with ``TrackingStatus.INVALID_AUDIO`` / ``RecognitionStatus.INVALID_AUDIO``."""

PROCESSING_ERROR_CODES: frozenset[ErrorCode] = frozenset(
    {
        ErrorCode.PREPROCESSING_FAILED,
        ErrorCode.PROVIDER_UNAVAILABLE,
        ErrorCode.PROVIDER_TIMEOUT,
        ErrorCode.RECOGNITION_FAILED,
        ErrorCode.ALIGNMENT_FAILED,
        ErrorCode.TRACKING_FAILED,
    }
)
"""Error codes allowed with ``TrackingStatus.PROCESSING_ERROR`` / ``RecognitionStatus.ERROR``."""

HIGHLIGHT_MOVING_STATUSES: frozenset[TrackingStatus] = frozenset(
    {TrackingStatus.POSITION_AVAILABLE}
)
"""The only statuses that may move the highlight. All others retain it (``D-006``)."""

PROCESSED_CHUNK_STATUSES: frozenset[TrackingStatus] = frozenset(
    {
        TrackingStatus.POSITION_AVAILABLE,
        TrackingStatus.UNCERTAIN,
        TrackingStatus.WAITING,
        TrackingStatus.OFF_PASSAGE,
    }
)
"""Statuses a successfully processed chunk may report (API-03 HTTP 200).

``INVALID_AUDIO`` and ``PROCESSING_ERROR`` are reported with an HTTP error
(``D-033``), so success is never reported when processing failed. ``PAUSED``
cannot result from a chunk: audio sent while paused is refused (409).
"""
