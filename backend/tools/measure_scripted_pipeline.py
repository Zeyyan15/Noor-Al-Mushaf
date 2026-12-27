"""A7: measure backend processing time of the scripted end-to-end pipeline.

Runs the real FastAPI app in-process (``TestClient``, no network) with the
**scripted provider** (not speech recognition) and the real A4 aligner and
tracker, and records per-chunk timings:

- ``provider_ms``: time inside ``ScriptedProvider.process`` (measured by a thin
  timing wrapper; the scripted provider does almost no work, so this is not a
  recognition-model figure);
- ``inference_ms``, ``alignment_ms``, ``server_total_ms``: the D-026 server
  timings returned in every ``TrackingUpdate``;
- ``client_round_trip_ms``: in-process HTTP round trip seen by the caller.

It excludes audio capture/buffering (about 500 ms per chunk in the browser),
network transfer and the browser UI update, so it is **not** an end-to-end
chunk latency and says nothing about the final p95 <= 2.5 s target (D-026).

Writes ``reports/a7/scripted_pipeline_<UTC timestamp>.json`` (gitignored) with
the configuration, machine and Git metadata, and prints a summary.

Usage: ``.venv\\Scripts\\python.exe -m backend.tools.measure_scripted_pipeline [--repeats N]``
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import struct
import subprocess
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.api.v1.recitation import get_recitation_service
from backend.app.core.config import ROOT_DIR, get_settings
from backend.app.core.recitation_config import load_recitation_config
from backend.app.main import app
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import RecitationService
from backend.app.services.scripted_provider import Script, ScriptedProvider, WordIndex
from ml.tracking.contracts import AUDIO_CONTENT_TYPE

SESSIONS = "/api/v1/recitation/sessions"
CHUNK = struct.pack(">8000h", *([3000] * 8000))  # 0.5 s synthetic tone level, not speech


class TimedProvider:
    """Delegates to a ScriptedProvider and records the time spent in ``process``."""

    def __init__(self, inner: ScriptedProvider) -> None:
        self.inner = inner
        self.samples: list[float] = []
        self._lock = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @property
    def info(self):
        return self.inner.info

    def process(self, handle, chunk):
        started = time.perf_counter()
        try:
            return self.inner.process(handle, chunk)
        finally:
            with self._lock:
                self.samples.append((time.perf_counter() - started) * 1000)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def summarise(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(percentile(values, 0.50), 3),
        "p95": round(percentile(values, 0.95), 3),
        "max": round(max(values), 3),
    }


def git_metadata() -> dict[str, str | None]:
    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=ROOT_DIR, capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    return {
        "commit": git("rev-parse", "HEAD"),  # None while the repository has no commits
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "uncommitted_changes": "yes" if git("status", "--porcelain") else "no",
    }


def run_scenario(
    name: str, passage_id: str, recite: str, sessions: int, repeats: int, pace_ms: int = 0
) -> dict:
    content = get_quran_content_service()
    config = load_recitation_config(get_settings(), environ={})
    script = Script.model_validate({"name": name, "steps": [{"recite": recite}]})
    provider = TimedProvider(
        ScriptedProvider(script, WordIndex(content.segmentations()), app_environment="test")
    )
    limits = config.limits
    service = RecitationService(
        provider=provider, limits=limits, timeout_ms=config.recognition.timeout_ms, content=content
    )
    app.dependency_overrides[get_recitation_service] = lambda: service
    steps = len(provider.inner.steps)
    rows: list[dict[str, float]] = []
    rows_lock = threading.Lock()
    errors: list[str] = []

    def one_session() -> None:
        client = TestClient(app)
        sid = client.post(SESSIONS, json={"passage_id": passage_id}).json()["session_id"]
        origin = time.perf_counter()
        for seq in range(steps):
            if pace_ms:  # real-time pacing: chunk n is sent n * pace_ms after the first
                wait = origin + seq * pace_ms / 1000 - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            started = time.perf_counter()
            r = client.post(
                f"{SESSIONS}/{sid}/audio",
                content=CHUNK,
                headers={
                    "Content-Type": AUDIO_CONTENT_TYPE,
                    "X-Sequence-Number": str(seq),
                    "X-Stream-Start-Ms": str(seq * 500),
                },
            )
            round_trip = (time.perf_counter() - started) * 1000
            if r.status_code != 200:
                errors.append(f"HTTP {r.status_code}")
                return
            t = r.json()["timings"]
            late = (started - origin) * 1000 - seq * pace_ms if pace_ms else 0.0
            with rows_lock:
                rows.append({**t, "client_round_trip_ms": round_trip, "send_lateness_ms": late})
        client.post(f"{SESSIONS}/{sid}/end")

    wall = time.perf_counter()
    try:
        for _ in range(repeats):
            threads = [threading.Thread(target=one_session) for _ in range(sessions)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        open_after = provider.inner.open_stream_count
        live_after = service.live_session_count
    finally:
        app.dependency_overrides.pop(get_recitation_service, None)
        service.shutdown()
    return {
        "scenario": name,
        "passage_id": passage_id,
        "script": f"recite {recite}, one word per chunk, pause before each Ayah",
        "concurrent_sessions": sessions,
        "pacing": f"one chunk every {pace_ms} ms per session" if pace_ms else "as fast as possible",
        "repeats": repeats,
        "chunks_per_session": steps,
        "chunks_measured": len(rows),
        "errors": errors,
        "wall_seconds": round(time.perf_counter() - wall, 3),
        "provider_ms": summarise(provider.samples),
        "inference_ms": summarise([r["inference_ms"] for r in rows]),
        "alignment_ms": summarise([r["alignment_ms"] for r in rows]),
        "server_total_ms": summarise([r["server_total_ms"] for r in rows]),
        "client_round_trip_ms": summarise([r["client_round_trip_ms"] for r in rows]),
        # Paced runs only: how far behind schedule each send was. Growth here = backlog.
        "send_lateness_ms": summarise([r["send_lateness_ms"] for r in rows]),
        "send_lateness_last_quarter_ms": summarise(
            [r["send_lateness_ms"] for r in rows[len(rows) * 3 // 4 :]]
        ),
        "cleanup": {"open_provider_streams_after": open_after, "live_sessions_after": live_after},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT_DIR / "reports" / "a7")
    args = parser.parse_args()

    get_quran_content_service().segmentations()  # load and verify the corpus once, untimed
    scenarios = [
        run_scenario("fatiha_single", "1:1-1:7", "1:1-1:7", 1, args.repeats),
        run_scenario("juz30_single", "78:1-114:6", "78:1-78:10", 1, args.repeats),
        run_scenario("juz30_eight_concurrent_burst", "78:1-114:6", "78:1-78:10", 8, args.repeats),
        *(
            run_scenario(
                f"juz30_{n}_concurrent_realtime", "78:1-114:6", "78:1-78:10", n, 1, pace_ms=500
            )
            for n in (2, 4, 8)
        ),
    ]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "what": "A7 scripted-pipeline backend timings (scripted provider: NOT speech recognition)",
        "not_measured": [
            "browser audio capture and 0.5 s chunk buffering",
            "network transfer",
            "browser interface update",
            "any real recognition model",
        ],
        "final_target_note": (
            "D-026 p95 <= 2.5 s is an end-to-end chunk latency for the final system; "
            "these backend-only scripted figures do not test it."
        ),
        "created_utc": stamp,
        "git": git_metadata(),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "config": {
            "provider_timeout_ms": load_recitation_config(
                get_settings(), environ={}
            ).recognition.timeout_ms,
            "limits": load_recitation_config(get_settings(), environ={}).limits.model_dump(),
            "transport": "in-process FastAPI TestClient (no network)",
        },
        "scenarios": scenarios,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"scripted_pipeline_{stamp}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for s in scenarios:
        print(
            f"{s['scenario']:<24} chunks={s['chunks_measured']:<5} "
            f"provider p95={s['provider_ms']['p95']:.2f} ms  "
            f"align p95={s['alignment_ms']['p95']:.2f} ms  "
            f"server p95={s['server_total_ms']['p95']:.2f} ms  "
            f"round-trip p95={s['client_round_trip_ms']['p95']:.2f} ms  "
            f"late p95={s['send_lateness_ms']['p95']:.0f} ms  "
            f"errors={len(s['errors'])} cleanup={s['cleanup']}"
        )
    print(f"saved {path.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
