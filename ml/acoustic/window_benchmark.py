"""Offline per-chunk latency of incremental (sliding-window) CTC inference on this laptop.

``python -m ml.acoustic.window_benchmark [--clips N] [--contexts 2 4]``

Each validation clip is cut into 0.5 s chunks and fed, chunk by chunk, through
``SlidingWindowCtc`` (the same code the disabled live provider uses), then the S3
posterior aligner and the A4 tracker with their default settings. Measured per chunk:
model inference, alignment and tracking time, and the window length.

What this is and is not:

* It measures compute time per chunk on this CPU, as fast as the CPU allows (no
  real-time pacing), with audio from the dataset, not a microphone.
* It is **not** the ``D-026`` end-to-end latency: that also includes the 0.5 s
  capture buffer, the network and the browser, and needs live testing after G10.
* An estimate of the highlight delay a learner would see is reported as
  ``0.5 s buffer + p95 compute``, labelled as an estimate.

Data and rules: validation shards (``RunPurpose.VALIDATION_DIAGNOSTIC``), the 120
annotation clips held out, C1 for offline research inference (``D-044``). Output in
``reports/latency/`` (gitignored): timings only, no audio or text.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime

import numpy as np

from ml.acoustic import e0_execute as ex
from ml.acoustic.e0_tune import _headline_uids
from ml.acoustic.eval_inputs import PassageMode
from ml.acoustic.posterior_aligner import PosteriorAligner
from ml.acoustic.run_guard import RunPurpose
from ml.acoustic.sliding_window import SlidingWindowCtc
from ml.tracking.contracts import RecognitionResult, RecognitionTimings
from ml.tracking.vocabulary import ProviderKind, RecognitionStatus
from ml.tracking.word_tracker import PassageWordTracker

OUT_DIR = ex.ROOT / "reports" / "latency"
CHUNK = 8000  # 0.5 s at 16 kHz


def _pct(values: Sequence[float]) -> dict[str, float | int]:
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "p50_ms": round(float(np.percentile(a, 50)), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "max_ms": round(float(a.max()), 1),
    }


def run(clips_per_reciter: int, contexts: Sequence[float], steps: Sequence[float] = (0.0,)) -> dict:
    setup = ex._setup(RunPurpose.VALIDATION_DIAGNOSTIC, "validation")
    model = setup.model._model  # uncached: every window is a real model call
    held = _headline_uids()
    clips = [
        c
        for c in ex._t1(PassageMode.SURAH, setup.catalog)
        if c.split == "validation"
        and c.segment_uid not in held
        and (r := setup.readers.get(c.moshaf_id)) is not None
        and c.segment_index in r.segment_indexes
    ]
    clips.sort(key=lambda c: (c.moshaf_id, c.segment_index))
    chosen, seen = [], {}
    for c in clips:
        if seen.get(c.moshaf_id, 0) < clips_per_reciter:
            chosen.append(c)
            seen[c.moshaf_id] = seen.get(c.moshaf_id, 0) + 1
    out: dict = {
        "kind": "incremental_window_latency_offline",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "hardware": ex._hardware(),
        "clips": len(chosen),
        "audio_s": 0.0,
        "contexts": {},
        "not_measured": "D-026 end-to-end latency (capture, network, browser); needs live test",
    }
    for context, step_s in [(c, st) for c in contexts for st in steps]:
        inference, alignment, tracking, windows = [], [], [], []
        queue_delay: list[float] = []  # simulated: chunks arrive every 0.5 s, FIFO processing
        compute_s = 0.0
        total: list[float] = []  # per chunk: inference (if run) + alignment + tracking
        audio_s = 0.0
        for c in chosen:
            samples = setup.readers[c.moshaf_id].samples(c.segment_index)
            pcm = np.clip(np.round(samples * 32767), -32768, 32767).astype(np.int16)
            audio_s += pcm.size / 16000
            passage = setup.catalog.passage_for(c.surah_number, PassageMode.SURAH)
            window = SlidingWindowCtc(
                model, setup.mapping, left_context_s=context, min_step_s=step_s
            )
            free_at = 0.0
            aligner = PosteriorAligner().start(passage)
            tracker = PassageWordTracker().start(passage)
            for seq, i in enumerate(range(0, pcm.size, CHUNK)):
                t0 = time.perf_counter()
                step = window.push(pcm[i : i + CHUNK])
                t1 = time.perf_counter()
                result = RecognitionResult(
                    provider_id="benchmark",
                    provider_kind=ProviderKind.TEMPORARY_BASELINE,
                    provider_version="window",
                    sequence_number=seq,
                    status=RecognitionStatus.OK,
                    timings=RecognitionTimings(inference_ms=(t1 - t0) * 1000),
                    frame_posteriors=step.posteriors,
                )
                hyp = aligner.update(result, tracker.anchor())
                t2 = time.perf_counter()
                tracker.update(hyp)
                t3 = time.perf_counter()
                arrival = (seq + 1) * CHUNK / 16000  # the chunk's audio has been heard
                free_at = max(free_at, arrival) + (t3 - t0)
                compute_s += t3 - t0
                total.append((t3 - t0) * 1000)
                if step.window_samples:
                    inference.append((t1 - t0) * 1000)
                    windows.append(step.window_samples / 16)
                    queue_delay.append((free_at - arrival) * 1000)
                alignment.append((t2 - t1) * 1000)
                tracking.append((t3 - t2) * 1000)
            aligner.close()
        out["audio_s"] = round(audio_s, 1)
        key = f"{context:g}s" if not step_s else f"{context:g}s/step{step_s:g}s"
        out["contexts"][key] = {
            "inference": _pct(inference),
            "alignment": _pct(alignment),
            "tracking": _pct(tracking),
            "compute_per_chunk": _pct(total),
            "window_ms": _pct(windows),
            "real_time_factor": round(compute_s / audio_s, 2) if audio_s else None,
            "keeps_up_in_real_time": bool(audio_s and compute_s / audio_s < 1.0),
            "simulated_processing_delay_ms": _pct(queue_delay),
            "delay_note": (
                "per update: time from the end of the newest audio to the end of its "
                "processing, with chunks arriving every 0.5 s and a FIFO backlog (reset per "
                "clip); excludes capture, network and browser (not D-026); with min_step_s "
                "an update also waits up to one step for its audio"
            ),
        }
        print(f"{key} done", flush=True)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--clips", type=int, default=10, help="clips per reciter")
    parser.add_argument("--contexts", type=float, nargs="+", default=[2.0, 4.0])
    parser.add_argument(
        "--steps", type=float, nargs="+", default=[0.0], help="min_step_s values (0: every chunk)"
    )
    args = parser.parse_args(argv)
    result = run(args.clips, args.contexts, args.steps)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"window-latency-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
