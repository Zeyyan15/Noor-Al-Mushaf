// Microphone errors (Implementation Phase 1, A5).
//
// These are client-local states (PHASE1_ARCHITECTURE.md §4, "Client-local
// states"): they are shown in the UI and are never sent to the backend as
// application statuses.

export type MicErrorCode =
  | "PERMISSION_DENIED"
  | "NO_MICROPHONE"
  | "MICROPHONE_UNAVAILABLE"
  | "UNSUPPORTED"
  | "DEVICE_DISCONNECTED"
  | "PROCESSING_FAILED"
  | "INVALID_AUDIO";

const MESSAGES: Record<MicErrorCode, string> = {
  PERMISSION_DENIED:
    "Microphone access was blocked. Allow the microphone for this site in your browser settings, then try again.",
  NO_MICROPHONE: "No microphone was found. Connect a microphone, then try again.",
  MICROPHONE_UNAVAILABLE:
    "The microphone could not be opened. It may be in use by another application. Close it, then try again.",
  UNSUPPORTED:
    "This browser cannot capture microphone audio here. Use a current version of Chrome, Edge, Firefox or Safari over https or localhost.",
  DEVICE_DISCONNECTED: "The microphone was disconnected. Reconnect it, then start again.",
  PROCESSING_FAILED: "Audio processing failed in the browser. Try again.",
  INVALID_AUDIO: "The microphone produced invalid audio data. Try again or use another microphone.",
};

export class MicError extends Error {
  readonly code: MicErrorCode;

  constructor(code: MicErrorCode, detail?: string) {
    super(detail ? `${MESSAGES[code]} (${detail})` : MESSAGES[code]);
    this.name = "MicError";
    this.code = code;
  }

  /** The user-facing message without technical detail. */
  get userMessage(): string {
    return MESSAGES[this.code];
  }
}

function errorName(error: unknown): string {
  if (typeof error === "object" && error !== null && "name" in error) {
    const name = (error as { name: unknown }).name;
    return typeof name === "string" ? name : "";
  }
  return "";
}

/** Map a getUserMedia rejection (a DOMException name) to a MicError. */
export function micErrorFromGetUserMedia(error: unknown): MicError {
  if (error instanceof MicError) {
    return error;
  }
  switch (errorName(error)) {
    case "NotAllowedError":
    case "PermissionDeniedError":
    case "SecurityError":
      return new MicError("PERMISSION_DENIED");
    case "NotFoundError":
    case "DevicesNotFoundError":
    case "OverconstrainedError":
      return new MicError("NO_MICROPHONE");
    case "NotReadableError":
    case "TrackStartError":
    case "AbortError":
      return new MicError("MICROPHONE_UNAVAILABLE");
    case "TypeError":
    case "NotSupportedError":
      return new MicError("UNSUPPORTED");
    default:
      return new MicError("MICROPHONE_UNAVAILABLE");
  }
}

/** Wrap any other failure as PROCESSING_FAILED (keeps MicErrors as they are). */
export function asMicError(error: unknown, fallback: MicErrorCode = "PROCESSING_FAILED"): MicError {
  if (error instanceof MicError) {
    return error;
  }
  return new MicError(fallback);
}
