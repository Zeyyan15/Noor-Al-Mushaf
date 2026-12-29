// API v1 contract types (Implementation Phase 1, A1). Types only: no fetch code.
//
// Mirrors backend/app/api/v1/schemas.py and ml/tracking/vocabulary.py.
// backend/tests/test_api_contract.py checks that every value list below equals
// the backend enum. Keep each list on its own `as const` array.
//
// The frontend depends only on this REST contract. It knows a provider's kind
// and disclosure label, never its model, units or internals.

/**
 * WAITING: waiting for audio or for an operation to proceed.
 * PAUSED: the user deliberately paused recitation (API-11); never inferred from silence.
 */
export const TRACKING_STATUSES = [
  "WAITING",
  "POSITION_AVAILABLE",
  "UNCERTAIN",
  "PAUSED",
  "OFF_PASSAGE",
  "INVALID_AUDIO",
  "PROCESSING_ERROR",
] as const;
export type TrackingStatus = (typeof TRACKING_STATUSES)[number];

/** Only POSITION_AVAILABLE moves the highlight; every other status keeps the last valid one (D-006). */
export const HIGHLIGHT_MOVING_STATUSES = ["POSITION_AVAILABLE"] as const;

/** Statuses an HTTP 200 chunk response may carry (D-033). Failures arrive as HTTP errors. */
export const PROCESSED_CHUNK_STATUSES = [
  "POSITION_AVAILABLE",
  "UNCERTAIN",
  "WAITING",
  "OFF_PASSAGE",
] as const;
export type ProcessedChunkStatus = (typeof PROCESSED_CHUNK_STATUSES)[number];

export const SESSION_STATES = ["CREATED", "ACTIVE", "ENDED", "EXPIRED"] as const;
export type SessionState = (typeof SESSION_STATES)[number];

export const PROVIDER_KINDS = ["SCRIPTED", "TEMPORARY_BASELINE", "TRAINED_ACOUSTIC"] as const;
export type ProviderKind = (typeof PROVIDER_KINDS)[number];

export const TRACKING_EVENTS = [
  "RESTART",
  "SKIP_DETECTED",
  "LOW_MATCH_WORD",
  "AMBIGUITY_RESOLVED",
] as const;
export type TrackingEvent = (typeof TRACKING_EVENTS)[number];

export const UNCERTAINTY_REASONS = [
  "NO_CANDIDATE",
  "LOW_CONFIDENCE",
  "LOW_MARGIN",
  "IDENTICAL_AYAH_UNRESOLVED",
] as const;
export type UncertaintyReason = (typeof UNCERTAINTY_REASONS)[number];

export const ERROR_CODES = [
  "EMPTY_AUDIO",
  "MALFORMED_AUDIO",
  "UNSUPPORTED_AUDIO_FORMAT",
  "UNUSABLE_AUDIO",
  "PREPROCESSING_FAILED",
  "PROVIDER_UNAVAILABLE",
  "PROVIDER_TIMEOUT",
  "RECOGNITION_FAILED",
  "ALIGNMENT_FAILED",
  "TRACKING_FAILED",
  "VALIDATION_ERROR",
  "INVALID_PASSAGE_ID",
  "INVALID_PASSAGE_RANGE",
  "OUT_OF_MVP_SCOPE",
  "PASSAGE_NOT_FOUND",
  "SESSION_NOT_FOUND",
  "SESSION_NOT_ACTIVE",
  "SESSION_PAUSED",
  "SEQUENCE_GAP",
  "DUPLICATE_SEQUENCE",
  "MISSING_HEADER",
  "INVALID_HEADER",
  "PAYLOAD_TOO_LARGE",
  "POSITION_NOT_VALIDATED",
  "ROUTE_NOT_FOUND",
  "METHOD_NOT_ALLOWED",
  "ANONYMOUS_TOKEN_INVALID",
  "PROGRESS_DISABLED",
  "STORAGE_UNAVAILABLE",
  "INTERNAL_ERROR",
] as const;
export type ErrorCode = (typeof ERROR_CODES)[number];

/** Content-Type of API-03 bodies: RFC 2586 linear PCM, 16-bit, big-endian, 16 kHz, mono. */
export const AUDIO_CONTENT_TYPE = "audio/L16;rate=16000;channels=1";

/** Zero-based passage position (D-005). */
export type PassagePosition = number;
/** Global word ID, `surah:ayah:word` (1-based word). */
export type WordId = string;
/** `S:A-S:A`, e.g. `1:1-1:7`. */
export type PassageId = string;

/** Present on API-03 errors once the chunk's sequence number was accepted. */
export interface RecitationErrorContext {
  sequence_number: number;
  status: "INVALID_AUDIO" | "PROCESSING_ERROR";
  last_valid_position: PassagePosition | null;
  last_valid_word_id: WordId | null;
}

export interface ErrorBody {
  error_code: ErrorCode;
  message: string;
  details?: Record<string, string | number | null> | null;
  recitation?: RecitationErrorContext | null;
}

// ---- Quran content (API-10, API-01) ----

export interface TextSource {
  name: "Tanzil Quran Text (Uthmani)";
  version: "1.1";
  sha256: string;
}

export interface SurahSummary {
  surah_number: number;
  ayah_count: number;
  /** Live recitation supports this Surah (D-003). Every Surah can be read (D-056). */
  in_mvp_scope: boolean;
  /** D-056: from the checked Tanzil metadata; absent or null when not served. */
  name_arabic?: string | null;
  name_transliterated?: string | null;
  name_english?: string | null;
  revelation_place?: "Meccan" | "Medinan" | null;
}

export interface NameSource {
  name: string;
  version: string;
  licence: string;
}

export interface SurahListResponse {
  surahs: SurahSummary[];
  source: TextSource;
  name_source?: NameSource | null;
}

export interface PassageAyah {
  ayah_id: string;
  surah_number: number;
  ayah_number: number;
  /** Verbatim canonical text. Render as-is; never rebuild it from words. */
  display_text: string;
  first_position: PassagePosition;
  last_position: PassagePosition;
}

export interface PassageWord {
  passage_word_index: PassagePosition;
  word_id: WordId;
  surah_number: number;
  ayah_number: number;
  word_index: number;
  display_text: string;
  /** Offsets into the Ayah's display_text (code points = UTF-16 units for this source). */
  start_offset: number;
  end_offset: number;
}

export interface PassageResponse {
  passage_id: PassageId;
  start_surah: number;
  start_ayah: number;
  end_surah: number;
  end_ayah: number;
  total_ayahs: number;
  total_words: number;
  ayahs: PassageAyah[];
  words: PassageWord[];
  source: TextSource;
}

// ---- Recitation sessions (API-02 to API-05) ----

export interface AudioFormatSpec {
  content_type: typeof AUDIO_CONTENT_TYPE;
  sample_rate_hz: 16000;
  channels: 1;
  bits_per_sample: 16;
  byte_order: "big-endian";
}

export interface ProviderDescriptor {
  provider_id: string;
  kind: ProviderKind;
  version: string;
  /** Fixed disclosure for SCRIPTED and TEMPORARY_BASELINE; must be shown when non-null. */
  disclosure_label: string | null;
}

export interface CreateSessionRequest {
  passage_id: PassageId;
  resume_from_position?: PassagePosition | null;
}

export interface SessionResponse {
  tail_text?: string;
  session_id: string;
  passage_id: PassageId;
  state: SessionState;
  provider: ProviderDescriptor;
  audio_format: AudioFormatSpec;
  latest_status: TrackingStatus;
  last_valid_position: PassagePosition | null;
  last_valid_word_id: WordId | null;
  last_sequence_number: number | null;
}

/** Server-clock durations; never subtracted from client timestamps. */
export interface ServerTimings {
  inference_ms: number;
  alignment_ms: number;
  server_total_ms: number;
}

/** Events that may carry word details (F-04). AMBIGUITY_RESOLVED never does. */
export const DETAILED_EVENTS = ["SKIP_DETECTED", "LOW_MATCH_WORD", "RESTART"] as const;
export type DetailedEvent = (typeof DETAILED_EVENTS)[number];

/**
 * F-04: which passage words an event concerns. `positions`/`word_ids` are the
 * expected words (their canonical text is the correct reading); for RESTART,
 * `from_*` is the position before going back. Position events only: never a
 * pronunciation or Tajweed judgement (D-007).
 */
export interface TrackingEventDetail {
  event: DetailedEvent;
  positions: PassagePosition[];
  word_ids: WordId[];
  from_position: PassagePosition | null;
  from_word_id: WordId | null;
}

/** HTTP 200 body of API-03: the chunk was processed. */
export interface TrackingUpdate {
  session_id: string;
  sequence_number: number;
  status: ProcessedChunkStatus;
  /** Non-null only when status is POSITION_AVAILABLE. */
  position: PassagePosition | null;
  word_id: WordId | null;
  last_valid_position: PassagePosition | null;
  last_valid_word_id: WordId | null;
  score: number | null;
  score_calibrated: boolean;
  uncertainty_reason: UncertaintyReason | null;
  /** Always null on HTTP 200; failures are HTTP errors with an ErrorBody. */
  error_code: null;
  message?: string | null;
  events: TrackingEvent[];
  /** F-04: word details for SKIP_DETECTED, LOW_MATCH_WORD and RESTART (only with POSITION_AVAILABLE). */
  event_details?: TrackingEventDetail[];
  /** D-060: raw letters the model heard in this chunk (greedy CTC). Display only, never a confirmed reading. */
  heard_letters?: string | null;
  interim_text?: string | null;
  provider_id: string;
  provider_kind: ProviderKind;
  stream_start_ms: number;
  /** Echo of the client's own capture timestamp (client clock). */
  capture_start_ts: number | null;
  timings: ServerTimings;
}

export interface EndSessionResponse {
  tail_text?: string;
  session_id: string;
  state: "ENDED";
  last_valid_position: PassagePosition | null;
  last_valid_word_id: WordId | null;
  audio_state_discarded: true;
}

// ---- Reading progress (API-06, API-07): DRAFT; storage policy decided in A11 ----

export interface SaveProgressRequest {
  passage_id: PassageId;
  last_valid_position: PassagePosition;
}

export interface ReadingProgressItem {
  passage_id: PassageId;
  last_valid_position: PassagePosition;
  last_valid_word_id: WordId;
  saved_at: string;
}

export interface ReadingProgressResponse {
  items: ReadingProgressItem[];
}

// ---------------------------------------------------------------------------
// API-19 Tajweed prototype (additive). Results are unvalidated estimates.
// ---------------------------------------------------------------------------

export const TAJWEED_OUTCOMES = ["POSSIBLE_ISSUE", "NO_ISSUE_DETECTED", "UNCERTAIN", "NOT_ASSESSED"] as const;
export type TajweedOutcome = (typeof TAJWEED_OUTCOMES)[number];

export interface TajweedResult {
  word_id: string;
  rule: string;
  rule_name: string;
  outcome: TajweedOutcome;
  measured_counts: number | null;
  required_counts: number | null;
  evidence: string;
  guidance: string;
  validated: false;
}

export interface TajweedReport {
  session_id: string;
  available: boolean;
  reason: string | null;
  results: TajweedResult[];
  rules_assessed: string[];
  rules_not_assessed: Record<string, string>;
}
