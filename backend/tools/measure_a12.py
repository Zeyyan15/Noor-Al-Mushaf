"""A12: repeatable performance measurements on the development machine.

Starts **its own** backend (scripted provider, TEST MODE) on port 8102 and
measures over real local HTTP:

- cold start: process start to ``/health``, then the first Surah-list and
  passage requests (the first content request loads and checksum-verifies the
  whole Tanzil text once);
- warm Quran content requests: Surah list, Al-Fatiha, Juz 30;
- scripted recitation chunks over HTTP (session create, 0.5 s synthetic tone
  chunks, end) for Al-Fatiha: backend processing plus the local HTTP round trip;
- A11 storage operations against the real PostgreSQL database (each iteration
  opts in and finishes with "delete my data", so no rows remain);
- backend process memory (working set, from ``tasklist``) at each stage;
- optionally the built frontend's static files through ``--app-url``.

None of this measures a real recogniser, the browser's audio buffering or the
interface update, so it says nothing about the final D-026 target (end-to-end
chunk latency p95 <= 2.5 s) or the 85% accuracy target.

Writes ``reports/a12/performance_<UTC timestamp>.json`` and prints a summary.

Usage: ``.venv\\Scripts\\python.exe -m backend.tools.measure_a12 [--app-url http://127.0.0.1:5180/]``
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import struct
import subprocess
import sys
import time
from datetime import UTC, datetime

import httpx

from backend.app.core.config import ROOT_DIR
from ml.tracking.contracts import AUDIO_CONTENT_TYPE

PORT = 8102
BASE = f"http://127.0.0.1:{PORT}"
TONE = struct.pack(">8000h", *([3000] * 8000))  # 0.5 s synthetic level, not speech


def stats(values: list[float]) -> dict[str, float | int]:
    ordered = sorted(values)

    def pct(q: float) -> float:
        k = (len(ordered) - 1) * q
        lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)

    return {
        "n": len(values),
        "p50_ms": round(pct(0.5), 2),
        "p95_ms": round(pct(0.95), 2),
        "mean_ms": round(statistics.fmean(values), 2),
        "max_ms": round(max(values), 2),
    }


def timed(fn) -> tuple[float, object]:
    start = time.perf_counter()
    result = fn()
    return (time.perf_counter() - start) * 1000, result


def listening_pid(port: int) -> int | None:
    out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[1] == f"127.0.0.1:{port}" and parts[3] == "LISTENING":
            return int(parts[4])
    return None


def memory_mb(pid: int | None) -> float | None:
    if pid is None:
        return None
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True, text=True
    ).stdout
    try:
        kb = out.strip().split('","')[-1].replace('"', "").replace(",", "").replace(" K", "")
        return round(int(kb) / 1024, 1)
    except (ValueError, IndexError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--app-url", default=None)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    report: dict = {
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "setup": "backend on 127.0.0.1 (uvicorn, 1 worker), scripted provider (TEST MODE), PostgreSQL 17.6 in Docker on 127.0.0.1",
        "measured_at": datetime.now(UTC).isoformat(),
    }
    env = dict(os.environ, RECITATION_PROVIDER="scripted")
    env.pop("RECITATION_SCRIPT", None)
    started = time.perf_counter()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
        ],
        cwd=ROOT_DIR,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    memory: dict[str, float | None] = {}
    try:
        with httpx.Client(base_url=BASE, timeout=60) as c:
            while True:
                try:
                    if c.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(0.05)
            cold: dict[str, float] = {
                "process_start_to_health_ms": round((time.perf_counter() - started) * 1000, 1)
            }
            pid = listening_pid(PORT)
            memory["after_start"] = memory_mb(pid)
            ms, _ = timed(lambda: c.get("/api/v1/surahs"))
            cold["first_surah_list_ms"] = round(ms, 1)
            ms, _ = timed(lambda: c.get("/api/v1/passages/1:1-1:7"))
            cold["first_al_fatiha_ms"] = round(ms, 1)
            ms, _ = timed(lambda: c.get("/api/v1/passages/78:1-114:6"))
            cold["first_juz30_ms"] = round(ms, 1)
            report["cold_start"] = cold
            memory["after_corpus_load"] = memory_mb(pid)

            warm = {}
            for name, path, n in (
                ("surah_list", "/api/v1/surahs", args.repeats * 2),
                ("al_fatiha", "/api/v1/passages/1:1-1:7", args.repeats * 2),
                ("juz30", "/api/v1/passages/78:1-114:6", args.repeats),
                ("single_surah_112", "/api/v1/passages/112:1-112:4", args.repeats),
            ):
                samples = []
                size = 0
                for _ in range(n):
                    ms, r = timed(lambda p=path: c.get(p))
                    assert r.status_code == 200
                    size = len(r.content)
                    samples.append(ms)
                warm[name] = {**stats(samples), "response_bytes": size}
            report["warm_content_requests"] = warm

            chunk_rtt, server_total, alignment = [], [], []
            create_ms, end_ms = [], []
            for _ in range(5):
                ms, r = timed(
                    lambda: c.post("/api/v1/recitation/sessions", json={"passage_id": "1:1-1:7"})
                )
                assert r.status_code == 201, r.text
                create_ms.append(ms)
                sid = r.json()["session_id"]
                for seq in range(40):
                    headers = {
                        "Content-Type": AUDIO_CONTENT_TYPE,
                        "X-Sequence-Number": str(seq),
                        "X-Stream-Start-Ms": str(seq * 500),
                        "X-Capture-Start-Ts": f"{time.time() * 1000:.3f}",
                    }
                    ms, r = timed(
                        lambda h=headers, s=sid: c.post(
                            f"/api/v1/recitation/sessions/{s}/audio", content=TONE, headers=h
                        )
                    )
                    assert r.status_code == 200, r.text
                    chunk_rtt.append(ms)
                    t = r.json()["timings"]
                    server_total.append(t["server_total_ms"])
                    alignment.append(t["alignment_ms"])
                ms, _ = timed(lambda s=sid: c.post(f"/api/v1/recitation/sessions/{s}/end"))
                end_ms.append(ms)
            report["scripted_chunks_al_fatiha_http"] = {
                "note": "scripted provider, not recognition; excludes 500 ms audio buffering, browser and UI",
                "session_create": stats(create_ms),
                "chunk_round_trip": stats(chunk_rtt),
                "server_total": stats(server_total),
                "alignment": stats(alignment),
                "session_end": stats(end_ms),
            }
            memory["after_scripted_sessions"] = memory_mb(pid)

            ops: dict[str, list[float]] = {
                k: []
                for k in (
                    "opt_in",
                    "put_preferences",
                    "get_preferences",
                    "list_progress",
                    "client_state",
                    "delete_all",
                )
            }
            for _ in range(args.repeats):
                ms, r = timed(lambda: c.post("/api/v1/anonymous-clients"))
                assert r.status_code == 201, r.text
                ops["opt_in"].append(ms)
                h = {"Authorization": f"Bearer {r.json()['token']}"}
                for key, call in (
                    (
                        "put_preferences",
                        lambda h=h: c.put(
                            "/api/v1/preferences",
                            json={"text_size": "large", "contrast": "high"},
                            headers=h,
                        ),
                    ),
                    ("get_preferences", lambda h=h: c.get("/api/v1/preferences", headers=h)),
                    ("list_progress", lambda h=h: c.get("/api/v1/reading-progress", headers=h)),
                    ("client_state", lambda h=h: c.get("/api/v1/anonymous-clients/me", headers=h)),
                    ("delete_all", lambda h=h: c.delete("/api/v1/anonymous-clients/me", headers=h)),
                ):
                    ms, r = timed(call)
                    assert r.status_code == 200, r.text
                    ops[key].append(ms)
            report["storage_operations_http_postgresql"] = {k: stats(v) for k, v in ops.items()}
            memory["after_storage_operations"] = memory_mb(pid)
        report["backend_memory_working_set_mb"] = memory

        if args.app_url:
            with httpx.Client(timeout=30) as c:
                index = c.get(args.app_url)
                assets = [a for a in index.text.split('"') if a.startswith("/assets/")]
                samples, total = [], 0
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    total = len(c.get(args.app_url).content)
                    for a in assets:
                        total += len(c.get(args.app_url.rstrip("/") + a).content)
                    samples.append((time.perf_counter() - start) * 1000)
                report["frontend_static_files_local"] = {
                    **stats(samples),
                    "bytes": total,
                    "assets": assets,
                }
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
        pid = listening_pid(PORT)
        if pid:
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)

    out = ROOT_DIR / "reports" / "a12"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"performance_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))
    print(f"written {path}")


if __name__ == "__main__":
    main()
