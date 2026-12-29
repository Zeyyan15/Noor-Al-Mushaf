"""In-memory recitation sessions and the audio-chunk pipeline (Implementation Phase 1, A6).

Implements API-02/03/04/05/11/12 behind ``backend/app/api/v1/recitation.py``,
following ``docs/PHASE1_ARCHITECTURE.md`` §4 (check order) and §5.

Pipeline for one chunk::

    L16 big-endian body -> pcm_s16le (once) -> AudioChunk -> RecognitionProvider
        -> PassageAligner session -> WordTracker session -> TrackingUpdate

Privacy rules (D-005, plan §3.7), enforced here and tested:
- Session state lives in this process's memory only; nothing is written to
  disk or a database, and nothing is sent anywhere except the configured
  in-process provider.
- A chunk's bytes exist only as local variables of one request. Sessions keep
  no audio: only sequence/stream counters and the tracker's text-level state.
- Logs carry error-code names and exception class names only, never audio,
  sample values, provider messages or exception text.
- Error messages are fixed strings chosen here, never provider-supplied text.
- Stopping, expiring or failing a session closes its provider stream and drops
  the aligner and tracker.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, field, replace
from uuid import UUID

from backend.app.api.v1.contract import check_audio_content_type
from backend.app.api.v1.schemas import (
    PROVIDER_DISCLOSURE_LABELS,
    AudioFormatSpec,
    EndSessionResponse,
    ProviderDescriptor,
    RecitationErrorContext,
    ServerTimings,
    SessionResponse,
    TrackingEventDetail,
    TrackingUpdate,
)
from backend.app.core.recitation_config import RecitationLimits
from backend.app.services.audio_wire import l16_big_endian_to_pcm_s16le
from backend.app.services.heard_letters import greedy_letters
from backend.app.services.quran_content import QuranContentService
from ml.analysis.omission_check import OmissionCheckConfig, OmissionVerifier
from ml.analysis.tajweed_live import (
    NOT_ASSESSED_RULES,
    LiveSettings,
    LiveTajweedAnalyzer,
    rule_scope,
)
from ml.data.quran_passages import AssembledPassage
from ml.tracking.contracts import (
    BYTES_PER_SAMPLE,
    REQUIRED_SAMPLE_RATE_HZ,
    AlignmentSession,
    AudioChunk,
    InvalidAudioError,
    PassageAligner,
    ProviderUnavailableError,
    RecognitionProvider,
    RecognitionResult,
    StreamHandle,
    TrackingDecision,
    TrackingSession,
    WordTracker,
    check_result_conforms,
)
from ml.tracking.text_aligner import TextTokenAligner
from ml.tracking.vocabulary import (
    INVALID_AUDIO_CODES,
    PROCESSED_CHUNK_STATUSES,
    PROCESSING_ERROR_CODES,
    ErrorCode,
    RecognitionStatus,
    SessionState,
    TrackingEvent,
    TrackingStatus,
)
from ml.tracking.word_tracker import PassageWordTracker

logger = logging.getLogger(__name__)

SEQUENCE_HEADER = "X-Sequence-Number"
STREAM_START_HEADER = "X-Stream-Start-Ms"
CAPTURE_START_HEADER = "X-Capture-Start-Ts"

_INT_HEADER = re.compile(r"^[0-9]{1,12}$")
_MAX_FLOAT_HEADER_LENGTH = 32
_LIVE_STATES = frozenset({SessionState.CREATED, SessionState.ACTIVE})

# API-02 503 causes, sent in ErrorBody.details["reason"] (D-035). The A1 contract
# has no "server busy" code, so 503 PROVIDER_UNAVAILABLE carries a reason that
# lets the client tell a full server apart from a missing or failed provider.
REASON_KEY = "reason"
REASON_SESSION_CAPACITY = "SESSION_CAPACITY"
REASON_PROVIDER_NOT_CONFIGURED = "PROVIDER_NOT_CONFIGURED"
REASON_PROVIDER_NOT_READY = "PROVIDER_NOT_READY"
SESSION_CAPACITY_MESSAGE = (
    "The server is busy: all recitation sessions are in use. Please try again in a few minutes."
)

# Fixed, safe messages (ErrorBody.message): no audio, paths or provider text.
_FAILURE_MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.MALFORMED_AUDIO: "The audio body is not whole 16-bit samples",
    ErrorCode.EMPTY_AUDIO: "The audio chunk is empty",
    ErrorCode.UNUSABLE_AUDIO: "The audio chunk could not be used",
    ErrorCode.UNSUPPORTED_AUDIO_FORMAT: "The audio format is not supported",
    ErrorCode.PROVIDER_UNAVAILABLE: "The recognition provider is unavailable",
    ErrorCode.PROVIDER_TIMEOUT: "The recognition provider did not answer in time",
    ErrorCode.PREPROCESSING_FAILED: "The audio chunk could not be prepared",
    ErrorCode.RECOGNITION_FAILED: "Recognition failed for this chunk",
    ErrorCode.ALIGNMENT_FAILED: "Alignment failed for this chunk",
    ErrorCode.TRACKING_FAILED: "Position tracking failed for this chunk",
}


class RecitationError(Exception):
    """A contract error for a recitation endpoint (rendered as ``ErrorBody``)."""

    def __init__(
        self,
        error_code: ErrorCode,
        message: str,
        *,
        recitation: RecitationErrorContext | None = None,
        details: dict[str, str | int | None] | None = None,
    ) -> None:
        super().__init__(error_code.value)
        self.error_code = error_code
        self.message = message
        self.recitation = recitation
        self.details = details


@dataclass(frozen=True, slots=True)
class ChunkHeaders:
    sequence_number: int
    stream_start_ms: int
    capture_start_ts: float | None


@dataclass(eq=False)
class _Session:
    session_id: UUID
    passage: AssembledPassage
    created_at: float
    last_activity: float
    tracker: TrackingSession | None
    aligner: AlignmentSession | None
    stream: StreamHandle | None
    state: SessionState = SessionState.CREATED
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_sequence: int | None = None
    boundary_updates: int = 0  # extra internal alignment updates, never HTTP chunk IDs
    min_next_stream_ms: int = 0
    accepted_chunks: int = 0
    ended_at: float | None = None
    final_last_valid: int | None = None
    final_status: TrackingStatus = TrackingStatus.WAITING
    # A11 (D-039), read-only record: the highlight-only start position given at
    # creation. It is not confirmed by this session, so it is never saved as progress.
    seeded_position: int | None = None
    # Tajweed prototype: only for providers that emit frame posteriors (never TEST MODE).
    tajweed: LiveTajweedAnalyzer | None = None
    # Issue 2 P3 (D-062): whole-Ayah omission check; only for frame-posterior providers.
    omission: OmissionVerifier | None = None

    @property
    def live(self) -> bool:
        return self.state in _LIVE_STATES

    @property
    def last_valid_position(self) -> int | None:
        return self.tracker.last_valid_position if self.tracker else self.final_last_valid

    @property
    def latest_status(self) -> TrackingStatus:
        return self.tracker.current_status if self.tracker else self.final_status

    @property
    def paused(self) -> bool:
        return self.latest_status is TrackingStatus.PAUSED

    def word_id(self, position: int | None) -> str | None:
        return None if position is None else self.passage.position_to_word_id[position]


def parse_chunk_headers(headers: Mapping[str, str]) -> ChunkHeaders:
    """Step 3: required ``X-Sequence-Number`` / ``X-Stream-Start-Ms``, optional timestamp."""

    def required_int(name: str) -> int:
        raw = headers.get(name)
        if raw is None:
            raise RecitationError(ErrorCode.MISSING_HEADER, f"The {name} header is required")
        if not _INT_HEADER.match(raw.strip()):
            raise RecitationError(
                ErrorCode.INVALID_HEADER, f"The {name} header must be a non-negative integer"
            )
        return int(raw.strip())

    sequence = required_int(SEQUENCE_HEADER)
    stream_start = required_int(STREAM_START_HEADER)
    capture: float | None = None
    raw_capture = headers.get(CAPTURE_START_HEADER)
    if raw_capture is not None:
        try:
            if len(raw_capture) > _MAX_FLOAT_HEADER_LENGTH:
                raise ValueError
            capture = float(raw_capture)
        except ValueError:
            capture = math.nan
        if not math.isfinite(capture) or capture < 0:
            raise RecitationError(
                ErrorCode.INVALID_HEADER,
                f"The {CAPTURE_START_HEADER} header must be a non-negative number",
            )
    return ChunkHeaders(sequence, stream_start, capture)


class RecitationService:
    """Owns every live session. Thread-safe; one instance per backend process."""

    def __init__(
        self,
        *,
        provider: RecognitionProvider | None,
        limits: RecitationLimits,
        timeout_ms: int,
        content: QuranContentService,
        aligner: PassageAligner | None = None,
        tracker: WordTracker | None = None,
        clock: Callable[[], float] = time.monotonic,
        tajweed: LiveSettings | None = None,
        omission: OmissionCheckConfig | None = None,
    ) -> None:
        self.provider = provider
        self.limits = limits
        self.timeout_s = timeout_ms / 1000.0
        self.content = content
        self.aligner: PassageAligner = aligner or TextTokenAligner()
        self.tracker: WordTracker = tracker or PassageWordTracker()
        self.clock = clock
        self._sessions: dict[UUID, _Session] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=max(2, limits.max_concurrent_sessions * 2),
            thread_name_prefix="recognition",
        )
        self.tajweed_settings = tajweed
        self.omission_config = (
            omission
            if provider is not None
            and provider.info.capabilities.emits_frame_posteriors
            and hasattr(self.aligner, "inventory")
            else None
        )
        self._tajweed_executor: ThreadPoolExecutor | None = None
        if (
            tajweed is not None
            and provider is not None
            and provider.info.capabilities.emits_frame_posteriors
        ):
            # One worker for every session: Tajweed analysis never competes with recognition.
            self._tajweed_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tajweed")
        self._descriptor: ProviderDescriptor | None = None
        if provider is not None:
            info = provider.info
            if not self.aligner.accepts(info.capabilities):
                raise ValueError("The configured aligner cannot use this provider's output")
            self._descriptor = ProviderDescriptor(
                provider_id=info.provider_id,
                kind=info.kind,
                version=info.version,
                disclosure_label=PROVIDER_DISCLOSURE_LABELS[info.kind],
            )

    # -- session lookup and expiry -----------------------------------------------------

    def _sweep(self, now: float) -> None:
        """Expire idle or over-age sessions; forget old ended ones. Caller holds ``_lock``."""
        limits = self.limits
        for session in list(self._sessions.values()):
            if session.live:
                too_old = now - session.created_at >= limits.max_session_age_seconds
                idle = now - session.last_activity >= limits.inactivity_timeout_seconds
                if (too_old or idle) and session.lock.acquire(blocking=False):
                    try:
                        self._close(session, SessionState.EXPIRED, now)
                    finally:
                        session.lock.release()
            elif now - (session.ended_at or now) >= limits.ended_session_retention_seconds:
                del self._sessions[session.session_id]
        ended = sorted(
            (s for s in self._sessions.values() if not s.live), key=lambda s: s.ended_at or 0.0
        )
        for session in ended[: max(0, len(ended) - limits.max_retained_ended_sessions)]:
            del self._sessions[session.session_id]

    def _lookup(self, session_id: str) -> _Session:
        """Step 1: an unknown or malformed ID is 404 (no session can have it)."""
        try:
            key = UUID(session_id)
        except (ValueError, TypeError, AttributeError):
            raise RecitationError(ErrorCode.SESSION_NOT_FOUND, "No such session") from None
        with self._lock:
            self._sweep(self.clock())
            session = self._sessions.get(key)
        if session is None:
            raise RecitationError(ErrorCode.SESSION_NOT_FOUND, "No such session")
        return session

    @staticmethod
    def _require_live(session: _Session) -> None:
        if not session.live:
            raise RecitationError(
                ErrorCode.SESSION_NOT_ACTIVE,
                f"The session is {session.state.value.lower()}; start a new session",
            )

    def _close(self, session: _Session, state: SessionState, now: float) -> None:
        """End a session and release everything it holds. Caller holds ``session.lock``."""
        if session.live:
            session.final_last_valid = session.last_valid_position
            session.final_status = session.latest_status
            session.ended_at = now
            aligner, stream = session.aligner, session.stream
            session.tracker = session.aligner = session.stream = None
            session.omission = None  # drops its buffered frame scores
            if session.tajweed is not None:
                session.tajweed.close()  # drops its audio; results stay readable
            if aligner is not None:
                try:
                    aligner.close()
                except Exception as exc:  # never let cleanup fail the request
                    logger.warning("Aligner close failed: %s", type(exc).__name__)
            if stream is not None:
                self._close_stream(stream)
        session.state = state

    def _close_stream(self, stream: StreamHandle) -> None:
        if self.provider is None:
            return
        try:
            self.provider.close_stream(stream)
        except Exception as exc:
            logger.warning("Provider close_stream failed: %s", type(exc).__name__)

    def _response(self, session: _Session) -> SessionResponse:
        assert self._descriptor is not None
        position = session.last_valid_position
        return SessionResponse(
            session_id=session.session_id,
            passage_id=session.passage.passage_id,
            state=session.state,
            provider=self._descriptor,
            audio_format=AudioFormatSpec(),
            latest_status=session.latest_status,
            last_valid_position=position,
            last_valid_word_id=session.word_id(position),
            last_sequence_number=session.last_sequence,
        )

    # -- API-02, 04, 05, 11, 12 --------------------------------------------------------

    def create_session(
        self, passage_id: str, resume_from_position: int | None = None
    ) -> SessionResponse:
        passage = self.content.get_assembled_passage(passage_id)  # ContentError: 404/422
        if resume_from_position is not None and resume_from_position >= passage.total_words:
            raise RecitationError(
                ErrorCode.VALIDATION_ERROR, "resume_from_position is outside the passage"
            )
        provider = self.provider
        if provider is None:
            raise RecitationError(
                ErrorCode.PROVIDER_UNAVAILABLE,
                "No recognition provider is configured on this server",
                details={REASON_KEY: REASON_PROVIDER_NOT_CONFIGURED},
            )
        with self._lock:
            now = self.clock()
            self._sweep(now)
            live = sum(1 for s in self._sessions.values() if s.live)
            if live >= self.limits.max_concurrent_sessions:
                raise RecitationError(
                    ErrorCode.PROVIDER_UNAVAILABLE,
                    SESSION_CAPACITY_MESSAGE,
                    details={REASON_KEY: REASON_SESSION_CAPACITY},
                )
            session_id = uuid.uuid4()
            try:
                health = provider.health()
                if not health.ready:
                    raise ProviderUnavailableError("not ready")
                stream = provider.open_stream(session_id)
            except Exception as exc:
                logger.warning("Provider unavailable at session start: %s", type(exc).__name__)
                raise RecitationError(
                    ErrorCode.PROVIDER_UNAVAILABLE,
                    _FAILURE_MESSAGES[ErrorCode.PROVIDER_UNAVAILABLE],
                    details={REASON_KEY: REASON_PROVIDER_NOT_READY},
                ) from None
            try:
                aligner = self.aligner.start(passage)
                tracker = self.tracker.start(passage, resume_from_position=resume_from_position)
            except Exception:
                self._close_stream(stream)
                raise
            session = _Session(
                session_id=session_id,
                passage=passage,
                created_at=now,
                last_activity=now,
                tracker=tracker,
                aligner=aligner,
                stream=stream,
                seeded_position=resume_from_position,
            )
            if self._tajweed_executor is not None and self.tajweed_settings is not None:
                session.tajweed = LiveTajweedAnalyzer(
                    [(w.word_id, w.passage_word_index, w.display_text) for w in passage.words],
                    self.tajweed_settings,
                    self._tajweed_executor,
                )
            if self.omission_config is not None:
                session.omission = OmissionVerifier(
                    passage,
                    self.aligner.inventory,  # type: ignore[attr-defined]
                    self.omission_config,
                    getattr(self.aligner, "word_variants", None),
                )
            self._sessions[session_id] = session
        return self._response(session)

    def get_session(self, session_id: str) -> SessionResponse:
        return self._response(self._lookup(session_id))

    def confirmed_position(self, session_id: str) -> tuple[str, int | None, str | None]:
        """A11 (D-038 rule 6), read-only: the session's server-confirmed position.

        Returns ``(passage_id, position, word_id)``. The last valid position moves
        only on ``POSITION_AVAILABLE`` (D-006); a position that is still the
        unconfirmed ``resume_from_position`` seed is reported as ``None``. Works for
        ended sessions while they are retained. Changes no session state.
        """
        session = self._lookup(session_id)
        with session.lock:
            position = session.last_valid_position
            if position is not None and position == session.seeded_position:
                position = None
            return session.passage.passage_id, position, session.word_id(position)

    def _finish_speech(self, session: _Session) -> str | None:
        """Drain delayed frames before pausing or discarding the session's audio."""
        finish = getattr(self.provider, "finish", None)
        stream = session.stream
        if (not callable(finish) or not stream or session.paused or session.last_sequence is None
                or session.tracker is None or session.aligner is None):
            return None
        try:
            future = self._executor.submit(finish, stream, session.last_sequence + session.boundary_updates + 1)
            try:
                result = future.result(timeout=self.timeout_s)
            except FutureTimeoutError:
                session.stream = None
                future.add_done_callback(lambda _: self._close_stream(stream))
                return None
            if result is not None:
                session.boundary_updates += 1
                candidates = session.aligner.update(result, session.tracker.anchor())
                session.tracker.update(candidates)
                return greedy_letters(result.preview_frames)
        except Exception as exc:
            logger.warning("Unable to finish speech: %s", type(exc).__name__)
        return None

    def pause(self, session_id: str) -> SessionResponse:
        """Deliberate pause (API-11). Pausing a paused session is a no-op (safe retry)."""
        session = self._lookup(session_id)
        with session.lock:
            self._require_live(session)
            assert session.tracker is not None
            tail = self._finish_speech(session)
            if not session.paused:
                session.tracker.pause()
            session.last_activity = self.clock()
            return self._response(session).model_copy(update={"tail_text": tail})

    def resume(self, session_id: str) -> SessionResponse:
        """End a deliberate pause (API-12). Resuming an unpaused session is a no-op."""
        session = self._lookup(session_id)
        with session.lock:
            self._require_live(session)
            assert session.tracker is not None
            if session.paused:
                session.tracker.resume()
            session.last_activity = self.clock()
            return self._response(session)

    def end(self, session_id: str) -> EndSessionResponse:
        """API-05. Idempotent: ending an ended or expired session reports it ended."""
        session = self._lookup(session_id)
        with session.lock:
            tail = self._finish_speech(session)
            self._close(session, SessionState.ENDED, self.clock())
            position = session.last_valid_position
            return EndSessionResponse(
                session_id=session.session_id,
                state=SessionState.ENDED,
                last_valid_position=position,
                last_valid_word_id=session.word_id(position),
                audio_state_discarded=True,
                tail_text=tail,
            )

    # -- API-03 ------------------------------------------------------------------------

    def check_chunk_request(
        self,
        session_id: str,
        headers: Mapping[str, str],
        content_type: str | None,
        content_length: str | None,
    ) -> ChunkHeaders:
        """Steps 1-5 that need no body. None of them consumes the sequence number."""
        session = self._lookup(session_id)  # 1
        self._require_live(session)  # 2
        if session.paused:
            raise RecitationError(
                ErrorCode.SESSION_PAUSED, "The session is paused; resume it before sending audio"
            )
        parsed = parse_chunk_headers(headers)  # 3
        try:
            check_audio_content_type(content_type)  # 4
        except InvalidAudioError as exc:
            raise RecitationError(exc.error_code, str(exc)) from None
        if content_length is not None:  # 5 (declared size; the body read enforces it too)
            if not _INT_HEADER.match(content_length.strip()):
                raise RecitationError(ErrorCode.INVALID_HEADER, "Content-Length is not valid")
            if int(content_length) > self.limits.max_chunk_bytes:
                raise self.payload_too_large()
        return parsed

    def payload_too_large(self) -> RecitationError:
        return RecitationError(
            ErrorCode.PAYLOAD_TOO_LARGE,
            f"An audio chunk may hold at most {self.limits.max_chunk_samples} samples",
            details={"max_bytes": self.limits.max_chunk_bytes},
        )

    def process_chunk(
        self, session_id: str, headers: ChunkHeaders, body: bytes, received_at: float
    ) -> TrackingUpdate:
        """Steps 1-2 again (state may have changed), then 6-12, under the session lock.

        ``received_at`` is ``time.perf_counter()`` taken when the request arrived.
        """
        session = self._lookup(session_id)
        with session.lock:
            self._require_live(session)
            if session.paused:
                raise RecitationError(
                    ErrorCode.SESSION_PAUSED,
                    "The session is paused; resume it before sending audio",
                )
            seq = headers.sequence_number
            expected = 0 if session.last_sequence is None else session.last_sequence + 1
            if seq != expected:  # 6
                code = ErrorCode.DUPLICATE_SEQUENCE if seq < expected else ErrorCode.SEQUENCE_GAP
                message = (
                    "This chunk was already received"
                    if seq < expected
                    else "Chunks are missing before this one"
                )
                raise RecitationError(code, message, details={"expected_sequence_number": expected})
            if headers.stream_start_ms < session.min_next_stream_ms:
                raise RecitationError(
                    ErrorCode.INVALID_HEADER,
                    f"{STREAM_START_HEADER} overlaps the previous chunk",
                    details={"min_stream_start_ms": session.min_next_stream_ms},
                )
            # The sequence number is accepted (consumed) from here on.
            session.last_sequence = seq
            session.accepted_chunks += 1
            session.state = SessionState.ACTIVE
            session.last_activity = self.clock()
            session.min_next_stream_ms = math.floor(
                headers.stream_start_ms
                + (len(body) // BYTES_PER_SAMPLE) * 1000 / REQUIRED_SAMPLE_RATE_HZ
            )
            try:
                return self._run_pipeline(session, headers, body, received_at)
            except RecitationError:
                raise
            except Exception as exc:
                # Step 10, unforeseen failure. The A1 schema lets only INVALID_AUDIO and
                # PROCESSING_ERROR codes carry `recitation`, so INTERNAL_ERROR cannot
                # report a consumed sequence. The session is closed instead, so the
                # client never has to guess whether the chunk counted.
                logger.error("Unexpected chunk failure: %s", type(exc).__name__)
                self._close(session, SessionState.EXPIRED, self.clock())
                raise RecitationError(
                    ErrorCode.INTERNAL_ERROR,
                    "An unexpected error occurred; the session was closed",
                ) from None
            finally:
                del body
                if session.live and session.accepted_chunks >= self.limits.max_chunks_per_session:
                    self._close(session, SessionState.EXPIRED, self.clock())

    def _fail(self, session: _Session, seq: int, code: ErrorCode) -> RecitationError:
        status = (
            TrackingStatus.INVALID_AUDIO
            if code in INVALID_AUDIO_CODES
            else TrackingStatus.PROCESSING_ERROR
        )
        if code not in INVALID_AUDIO_CODES and code not in PROCESSING_ERROR_CODES:
            code = ErrorCode.RECOGNITION_FAILED  # a provider returned an out-of-category code
        assert session.tracker is not None
        try:
            position = session.tracker.record_failure(seq, status, code).last_valid_position
        except Exception:  # tracker already consumed this sequence before failing
            position = session.tracker.last_valid_position
        logger.info("Chunk not processed: %s", code.value)
        return RecitationError(
            code,
            _FAILURE_MESSAGES[code],
            recitation=RecitationErrorContext(
                sequence_number=seq,
                status=status,
                last_valid_position=position,
                last_valid_word_id=session.word_id(position),
            ),
        )

    def _recognise(self, session: _Session, chunk: AudioChunk) -> RecognitionResult:
        """Run the provider off the request thread with the A6 timeout (step 9)."""
        provider = self.provider
        assert provider is not None
        seq = chunk.sequence_number
        if session.stream is None:  # abandoned after an earlier timeout
            try:
                session.stream = provider.open_stream(session.session_id)
            except Exception as exc:
                logger.warning("Provider stream reopen failed: %s", type(exc).__name__)
                raise self._fail(session, seq, ErrorCode.PROVIDER_UNAVAILABLE) from None
        stream = session.stream
        future: Future[RecognitionResult] = self._executor.submit(provider.process, stream, chunk)
        try:
            return future.result(timeout=self.timeout_s)
        except FutureTimeoutError:
            # The call keeps running in its thread; its result is discarded and its
            # stream is closed when it finishes. The next chunk opens a fresh stream.
            session.stream = None
            future.add_done_callback(lambda _: self._close_stream(stream))
            raise self._fail(session, seq, ErrorCode.PROVIDER_TIMEOUT) from None
        except ProviderUnavailableError:
            raise self._fail(session, seq, ErrorCode.PROVIDER_UNAVAILABLE) from None
        except InvalidAudioError as exc:
            raise self._fail(session, seq, exc.error_code) from None
        except Exception as exc:
            logger.warning("Provider process failed: %s", type(exc).__name__)
            raise self._fail(session, seq, ErrorCode.RECOGNITION_FAILED) from None

    def _run_pipeline(
        self, session: _Session, headers: ChunkHeaders, body: bytes, received_at: float
    ) -> TrackingUpdate:
        seq = headers.sequence_number
        if len(body) % BYTES_PER_SAMPLE:  # 7
            raise self._fail(session, seq, ErrorCode.MALFORMED_AUDIO)
        if not body:  # 8
            raise self._fail(session, seq, ErrorCode.EMPTY_AUDIO)
        try:
            chunk = AudioChunk(
                session_id=session.session_id,
                sequence_number=seq,
                stream_start_ms=headers.stream_start_ms,
                samples=l16_big_endian_to_pcm_s16le(body),
                capture_start_ts=headers.capture_start_ts,
            )
        except InvalidAudioError as exc:
            raise self._fail(session, seq, exc.error_code) from None
        except Exception as exc:
            logger.warning("Audio preparation failed: %s", type(exc).__name__)
            raise self._fail(session, seq, ErrorCode.PREPROCESSING_FAILED) from None

        provider = self.provider
        assert provider is not None and session.aligner is not None
        assert session.tracker is not None
        samples = chunk.samples if session.tajweed is not None else b""
        try:
            result = self._recognise(session, chunk)  # 9, 10
        finally:
            del chunk
        t_m = time.perf_counter()
        if (
            not isinstance(result, RecognitionResult)
            or result.sequence_number != seq
            or check_result_conforms(result, provider.info)
        ):
            raise self._fail(session, seq, ErrorCode.RECOGNITION_FAILED)
        if result.status in (RecognitionStatus.ERROR, RecognitionStatus.INVALID_AUDIO):
            assert result.error_code is not None
            raise self._fail(session, seq, result.error_code)  # 8 / 9 / 10

        try:
            aligned = replace(result, sequence_number=seq + session.boundary_updates) if session.boundary_updates else result
            hypotheses = session.aligner.update(aligned, session.tracker.anchor())
        except Exception as exc:
            logger.warning("Alignment failed: %s", type(exc).__name__)
            raise self._fail(session, seq, ErrorCode.ALIGNMENT_FAILED) from None
        t_al = time.perf_counter()
        try:
            decision: TrackingDecision = session.tracker.update(hypotheses)
        except Exception as exc:
            logger.warning("Tracking failed: %s", type(exc).__name__)
            raise self._fail(session, seq, ErrorCode.TRACKING_FAILED) from None
        if decision.status not in PROCESSED_CHUNK_STATUSES:
            raise self._fail(session, seq, ErrorCode.TRACKING_FAILED)

        if session.tajweed is not None:
            try:  # never blocks: analysis runs on its own worker
                session.tajweed.observe(
                    samples, result.frame_posteriors, decision.last_valid_position
                )
            except Exception as exc:
                logger.warning("Tajweed observe failed: %s", type(exc).__name__)
        del samples
        events = list(decision.events)
        details = [
            TrackingEventDetail(
                event=d.event,
                positions=list(d.positions),
                word_ids=list(d.word_ids),
                from_position=d.from_position,
                from_word_id=d.from_word_id,
            )
            for d in decision.event_details
        ]
        message = None
        if session.omission is not None:
            missed = self._omission_findings(session, result, hypotheses, decision)
            reported = {
                p for d in details if d.event is TrackingEvent.SKIP_DETECTED for p in d.positions
            }
            for finding in missed:
                if reported.intersection(finding.positions):
                    continue
                details.append(
                    TrackingEventDetail(
                        event=TrackingEvent.SKIP_DETECTED,
                        positions=list(finding.positions),
                        word_ids=list(finding.word_ids),
                    )
                )
                if TrackingEvent.SKIP_DETECTED not in events:
                    events.append(TrackingEvent.SKIP_DETECTED)
                message = (
                    f"Possibly missed Ayah {finding.ayah_id}: the audio fits better without it "
                    "(omission check, model evidence; not a confirmed mistake)."
                )
        info = provider.info
        try:  # display only (D-060); never used for tracking
            heard = greedy_letters(result.frame_posteriors)
            interim = greedy_letters(result.preview_frames)
        except Exception:  # never fail a chunk over a display aid
            heard = interim = None
        t_s = time.perf_counter()
        return TrackingUpdate(  # 11 (NO_SPEECH -> WAITING) and 12
            session_id=session.session_id,
            sequence_number=seq,
            status=decision.status,
            position=decision.position,
            word_id=decision.word_id,
            last_valid_position=decision.last_valid_position,
            last_valid_word_id=decision.last_valid_word_id,
            score=decision.score,
            score_calibrated=decision.score_calibrated,
            uncertainty_reason=decision.uncertainty_reason,
            error_code=None,
            message=message,
            events=events,
            event_details=details,
            heard_letters=heard,
            interim_text=interim,
            provider_id=info.provider_id,
            provider_kind=info.kind,
            stream_start_ms=headers.stream_start_ms,
            capture_start_ts=headers.capture_start_ts,
            timings=ServerTimings(
                inference_ms=max(0.0, (t_m - received_at) * 1000),
                alignment_ms=max(0.0, (t_al - t_m) * 1000),
                server_total_ms=max(0.0, (t_s - received_at) * 1000),
            ),
        )

    @staticmethod
    def _omission_findings(session: _Session, result, hypotheses, decision) -> tuple:
        """P3 (D-062): never fails a chunk; any error just means no finding."""
        assert session.omission is not None
        try:
            confirmed = (
                decision.position if decision.status is TrackingStatus.POSITION_AVAILABLE else None
            )
            covered = hypotheses.candidates[0].covered_positions if hypotheses.candidates else ()
            return session.omission.observe(
                result.frame_posteriors, confirmed_position=confirmed, covered_positions=covered
            )
        except Exception as exc:
            logger.warning("Omission check failed: %s", type(exc).__name__)
            return ()

    def tajweed_report(self, session_id: str) -> dict[str, object]:
        """The session's Tajweed prototype results, or why there are none."""
        session = self._lookup(session_id)
        analyzer = session.tajweed
        if analyzer is None:
            caps = self.provider.info.capabilities if self.provider is not None else None
            if self.tajweed_settings is None and caps is not None and caps.emits_frame_posteriors:
                # Real recognition is on, but the runtime gate is closed. D-007 (approved
                # policy) allows it only with a recorded validation reference.
                reason = (
                    "Live Tajweed assessment is switched off on this server: its runtime "
                    "switch (TAJWEED_ASSESSMENT_APPROVAL) is not set. Under the approved D-007 "
                    "policy it is experimental and is switched on only with a recorded "
                    "validation reference, so nothing was analysed."
                )
            else:
                reason = (
                    "Tajweed analysis needs real speech recognition (frame probabilities). "
                    "This server uses the scripted TEST MODE provider, or a provider without "
                    "them, so nothing was analysed."
                )
            return {
                "available": False,
                "reason": reason,
                "results": [],
                "rules_assessed": [],
                "rules_not_assessed": dict(NOT_ASSESSED_RULES),
            }
        assessed, not_assessed = rule_scope(self.tajweed_settings.assessment)
        return {
            "available": True,
            "reason": None,
            "results": analyzer.results(),
            "rules_assessed": assessed,
            "rules_not_assessed": not_assessed,
        }

    # -- lifecycle ---------------------------------------------------------------------

    @property
    def live_session_count(self) -> int:
        with self._lock:
            return sum(1 for s in self._sessions.values() if s.live)

    def sweep(self) -> None:
        with self._lock:
            self._sweep(self.clock())

    def shutdown(self) -> None:
        """Close every session (server stop) and drop all state."""
        with self._lock:
            now = self.clock()
            for session in self._sessions.values():
                with session.lock:
                    self._close(session, SessionState.EXPIRED, now)
            self._sessions.clear()
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._tajweed_executor is not None:
            self._tajweed_executor.shutdown(wait=False, cancel_futures=True)
