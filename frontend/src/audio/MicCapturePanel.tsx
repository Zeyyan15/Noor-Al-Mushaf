// Microphone check panel (Implementation Phase 1, A5).
//
// Lets the user start, pause, resume and stop capture and see that 0.5 s chunks
// are produced. Chunks are counted and then dropped: A5 sends nothing anywhere
// (sending is A6, live tracking is A8). The microphone is opened only when the
// user presses Start or Resume; Pause, Stop and unmount release it completely.
// The controller is created on the first Start click and disposed on unmount.

import { useCallback, useEffect, useRef, useState } from "react";

import { createBrowserAudioEnvironment } from "./browserAudio.ts";
import type { CapturedChunk } from "./chunker.ts";
import { MicCapture, type AudioEnvironment, type MicState } from "./micCapture.ts";
import type { MicError } from "./micErrors.ts";
import { TARGET_SAMPLE_RATE } from "./pcm.ts";

export interface MicSummary {
  chunks: number;
  capturedSeconds: number;
  nativeSampleRate: number | null;
}

export const emptySummary: MicSummary = { chunks: 0, capturedSeconds: 0, nativeSampleRate: null };

export interface MicControls {
  start: boolean;
  pause: boolean;
  resume: boolean;
  stop: boolean;
}

/** Which buttons are available in each state. */
export function micControls(state: MicState): MicControls {
  return {
    start: state === "idle" || state === "error",
    pause: state === "recording",
    resume: state === "paused",
    stop: state === "recording" || state === "paused" || state === "requesting" || state === "resuming",
  };
}

const STATE_LABELS: Record<MicState, string> = {
  idle: "Microphone off",
  requesting: "Waiting for microphone permission…",
  recording: "Recording (audio stays in this tab's memory)",
  paused: "Paused: the microphone is off",
  resuming: "Reopening the microphone…",
  error: "Microphone error",
};

export interface MicCaptureViewProps {
  state: MicState;
  error: MicError | null;
  summary: MicSummary;
  onStart(): void;
  onPause(): void;
  onResume(): void;
  onStop(): void;
}

export function MicCaptureView({ state, error, summary, onStart, onPause, onResume, onStop }: MicCaptureViewProps) {
  const controls = micControls(state);
  return (
    <section className="mic-panel" aria-labelledby="mic-panel-title">
      <h2 id="mic-panel-title">Microphone check</h2>
      <p className="mic-note">
        Captures audio as 16 kHz mono chunks of about 0.5 s to check your microphone. Nothing is saved or sent
        anywhere yet; live tracking comes in a later milestone.
      </p>
      <p className={`mic-state mic-state-${state}`} role="status" aria-live="polite">
        {STATE_LABELS[state]}
      </p>
      {error && (state === "error" || state === "paused") ? (
        <p className="mic-error" role="alert">
          {error.userMessage}
        </p>
      ) : null}
      <div className="mic-buttons">
        {controls.start ? (
          <button type="button" onClick={onStart}>
            {state === "error" ? "Try again" : "Start microphone"}
          </button>
        ) : null}
        {controls.pause ? (
          <button type="button" onClick={onPause}>
            Pause
          </button>
        ) : null}
        {controls.resume ? (
          <button type="button" onClick={onResume}>
            {error ? "Try resuming again" : "Resume"}
          </button>
        ) : null}
        {controls.stop ? (
          <button type="button" onClick={onStop}>
            Stop
          </button>
        ) : null}
      </div>
      <p className="mic-summary">
        {summary.chunks} chunks · {summary.capturedSeconds.toFixed(1)} s captured
        {summary.nativeSampleRate !== null ? ` · device rate ${summary.nativeSampleRate} Hz → ${TARGET_SAMPLE_RATE} Hz` : ""}
      </p>
    </section>
  );
}

export interface MicCapturePanelProps {
  /** Injected for tests; defaults to the real browser environment, created on first Start. */
  createEnvironment?: () => AudioEnvironment;
  /** Receives each chunk (A6 will send them). Default: counted and dropped. */
  onChunk?: (chunk: CapturedChunk) => void;
}

export default function MicCapturePanel({
  createEnvironment = createBrowserAudioEnvironment,
  onChunk,
}: MicCapturePanelProps) {
  const [state, setState] = useState<MicState>("idle");
  const [error, setError] = useState<MicError | null>(null);
  const [summary, setSummary] = useState<MicSummary>(emptySummary);
  const captureRef = useRef<MicCapture | null>(null);
  const onChunkRef = useRef(onChunk);
  onChunkRef.current = onChunk;

  // Release the microphone when the panel unmounts.
  useEffect(
    () => () => {
      captureRef.current?.dispose();
      captureRef.current = null;
    },
    [],
  );

  const start = useCallback(() => {
    if (!captureRef.current) {
      const capture: MicCapture = new MicCapture(createEnvironment(), {
        onChunk: (chunk) => {
          onChunkRef.current?.(chunk);
          const stats = capture.stats;
          setSummary({
            chunks: stats.chunks,
            capturedSeconds: stats.samples / TARGET_SAMPLE_RATE,
            nativeSampleRate: stats.nativeSampleRate,
          });
        },
        onStateChange: (next, nextError) => {
          setState(next);
          setError(nextError);
          if (next === "requesting") {
            setSummary(emptySummary);
          } else if (next === "recording") {
            setSummary((s) => ({ ...s, nativeSampleRate: capture.stats.nativeSampleRate }));
          }
        },
      });
      captureRef.current = capture;
    }
    void captureRef.current.start();
  }, [createEnvironment]);

  return (
    <MicCaptureView
      state={state}
      error={error}
      summary={summary}
      onStart={start}
      onPause={() => captureRef.current?.pause()}
      onResume={() => void captureRef.current?.resume()}
      onStop={() => captureRef.current?.stop()}
    />
  );
}
