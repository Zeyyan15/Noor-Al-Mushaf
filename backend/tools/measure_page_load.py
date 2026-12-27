"""Page-load measurement for the SRS interface target (under 3 s in at least 95% of 30 runs).

Starts **its own** processes and stops them afterwards; the user's servers on 8000 and 5173 are
not touched:
- a backend on 127.0.0.1:8103 with the scripted provider (TEST MODE; no recognition is used
  here, only the Quran content API);
- a same-origin static server on 127.0.0.1:5182 for the production build (``frontend/dist``),
  forwarding ``/api/`` to that backend;
- headless Chrome and/or Edge through the DevTools protocol (``websockets``, already present;
  nothing is installed).

Each run opens the app in a **fresh browser context** (empty cache, cookies and storage), then
records:
- ``surah_list_ms``: navigation start until the Surah selector lists all 38 in-scope Surahs
  (the first usable screen), timed in the page with ``performance.now()``;
- ``load_event_ms``: navigation start until the ``load`` event.

No microphone is used and no audio exists. Local loopback only, so this says nothing about a
hosted deployment or a slow network.

Writes ``reports/final/page_load_<UTC timestamp>.json`` (``reports/`` is gitignored).

Usage: ``.venv\\Scripts\\python.exe -m backend.tools.measure_page_load --runs 30 --browser chrome --browser edge``
(build the frontend first with ``npm run build`` in ``frontend``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import UTC, datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import websockets

from backend.app.core.config import ROOT_DIR
from backend.tools.a12_browser_check import BROWSERS, Page

BACKEND_PORT = 8103
APP_PORT = 5182
DIST = ROOT_DIR / "frontend" / "dist"
TARGET_MS = 3000.0
TARGET_SHARE = 0.95
SURAHS_IN_SCOPE = 38

READY_JS = (
    "(() => { const s = document.getElementById('surah-select');"
    " if (!s) return null;"
    " const n = [...s.options].filter(o => o.value).length;"
    f" return n >= {SURAHS_IN_SCOPE} ? performance.now() : null; }})()"
)


def make_handler(backend: str) -> type[SimpleHTTPRequestHandler]:
    client = httpx.Client(base_url=backend, timeout=60)

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, directory=str(DIST), **kwargs)

        def log_message(self, *args) -> None:  # quiet: paths only would be logged anyway
            return

        def _proxy(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in {"host", "content-length", "connection"}
            }
            r = client.request(self.command, self.path, content=body, headers=headers)
            self.send_response(r.status_code)
            for k, v in r.headers.items():
                if k.lower() not in {"content-length", "transfer-encoding", "connection"}:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(r.content)))
            self.end_headers()
            self.wfile.write(r.content)

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            if self.path.startswith("/api/") or self.path == "/health":
                self._proxy()
            else:
                if not (DIST / self.path.lstrip("/").split("?")[0]).is_file():
                    self.path = "/index.html"  # single-page app fallback
                super().do_GET()

        def do_POST(self) -> None:  # noqa: N802
            self._proxy()

    return Handler


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    k = max(0, math.ceil(q * len(ordered)) - 1)  # nearest rank
    return ordered[k]


def summarise(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "min_ms": round(min(values), 1),
        "p50_ms": round(percentile(values, 0.5), 1),
        "p95_ms": round(percentile(values, 0.95), 1),
        "max_ms": round(max(values), 1),
        "under_3s": sum(v < TARGET_MS for v in values),
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 3), round(centre + half, 3))


async def measure_browser(name: str, exe: str, runs: int, app_url: str, port: int) -> dict:
    profile = Path(tempfile.mkdtemp(prefix="pageload-profile-"))
    proc = subprocess.Popen(
        [
            exe,
            "--headless=new",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--window-size=1280,900",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        version = None
        for _ in range(150):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version") as r:
                    info = json.load(r)
                version, browser_ws = info["Browser"], info["webSocketDebuggerUrl"]
                break
            except OSError:
                await asyncio.sleep(0.2)
        if version is None:
            raise RuntimeError(f"{name} did not start")
        samples: list[dict[str, float]] = []
        errors: list[str] = []
        async with websockets.connect(browser_ws, max_size=50_000_000) as bws:
            browser = Page(bws)
            for i in range(runs):
                ctx = (await browser.send("Target.createBrowserContext"))["browserContextId"]
                target = (
                    await browser.send(
                        "Target.createTarget", url="about:blank", browserContextId=ctx
                    )
                )["targetId"]
                try:
                    ws_url = f"ws://127.0.0.1:{port}/devtools/page/{target}"
                    async with websockets.connect(ws_url, max_size=50_000_000) as pws:
                        page = Page(pws)
                        await page.send("Runtime.enable")
                        await page.send("Page.enable")
                        await page.send("Network.setCacheDisabled", cacheDisabled=True)
                        await page.send("Page.navigate", url=app_url)
                        ready = None
                        deadline = time.perf_counter() + 30
                        while ready is None and time.perf_counter() < deadline:
                            try:
                                ready = await page.js(READY_JS)
                            except RuntimeError:
                                ready = None  # page between documents
                            if ready is None:
                                await asyncio.sleep(0.02)
                        if ready is None:
                            raise TimeoutError("Surah list not shown within 30 s")
                        load = None
                        while load is None and time.perf_counter() < deadline:
                            load = await page.js(
                                "(() => { const n = performance.getEntriesByType('navigation')[0];"
                                " return n && n.loadEventEnd > 0 ? n.loadEventEnd : null; })()"
                            )
                            if load is None:
                                await asyncio.sleep(0.02)
                        samples.append(
                            {"run": i + 1, "surah_list_ms": round(ready, 1),
                             "load_event_ms": round(load, 1) if load else None}
                        )  # fmt: skip
                        if page.console_errors:
                            errors.extend(page.console_errors)
                        page.reader.cancel()
                except Exception as exc:  # recorded as a failed run, not hidden
                    samples.append({"run": i + 1, "error": f"{type(exc).__name__}: {exc}"})
                finally:
                    await browser.send("Target.closeTarget", targetId=target)
                    await browser.send("Target.disposeBrowserContext", browserContextId=ctx)
            browser.reader.cancel()
        ok = [s for s in samples if "surah_list_ms" in s]
        ready_ms = [s["surah_list_ms"] for s in ok]
        load_ms = [s["load_event_ms"] for s in ok if s.get("load_event_ms") is not None]
        under = sum(v < TARGET_MS for v in ready_ms)  # failed runs count as not under 3 s
        return {
            "browser": version,
            "runs": runs,
            "failed_runs": runs - len(ok),
            "surah_list": summarise(ready_ms) if ready_ms else None,
            "load_event": summarise(load_ms) if load_ms else None,
            "share_under_3s": round(under / runs, 3),
            "share_under_3s_95ci_wilson": wilson_interval(under, runs),
            "meets_target": under / runs >= TARGET_SHARE,
            "console_errors": errors[:5],
            "samples": samples,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--browser", action="append", choices=sorted(BROWSERS))
    args = parser.parse_args()
    browsers = args.browser or ["chrome"]
    if not (DIST / "index.html").is_file():
        raise SystemExit("frontend/dist is missing: run `npm run build` in frontend first")

    env = dict(os.environ, RECITATION_PROVIDER="scripted")
    env.pop("RECITATION_SCRIPT", None)
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app.main:app",
         "--host", "127.0.0.1", "--port", str(BACKEND_PORT)],
        cwd=ROOT_DIR, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    server = ThreadingHTTPServer(
        ("127.0.0.1", APP_PORT), make_handler(f"http://127.0.0.1:{BACKEND_PORT}")
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    try:
        with httpx.Client(timeout=5) as c:
            for _ in range(600):
                try:
                    if c.get(f"http://127.0.0.1:{BACKEND_PORT}/health").status_code == 200:
                        break
                except httpx.TransportError:
                    time.sleep(0.1)
            # Warm the backend once (the first content request verifies the Tanzil text);
            # page loads measure the interface, not the one-off server start.
            c.get(f"http://127.0.0.1:{BACKEND_PORT}/api/v1/surahs", timeout=60)
        thread.start()
        app_url = f"http://127.0.0.1:{APP_PORT}/"
        results = {}
        for i, name in enumerate(browsers):
            exe = next((b for b in BROWSERS[name] if Path(b).is_file()), None)
            if exe is None:
                results[name] = {"error": "not installed"}
                continue
            results[name] = asyncio.run(measure_browser(name, exe, args.runs, app_url, 9400 + i))
    finally:
        server.shutdown()
        server.server_close()
        backend.terminate()
        try:
            backend.wait(10)
        except subprocess.TimeoutExpired:
            backend.kill()

    report = {
        "measured_at": datetime.now(UTC).isoformat(),
        "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count()},
        "setup": (
            "production build served locally on 127.0.0.1 with /api proxied to a local "
            "backend (scripted provider, TEST MODE; warmed once); headless browser; a fresh "
            "browser context per run, cache disabled; loopback network only"
        ),
        "target": "interface usable in under 3 s in at least 95% of runs",
        "metric": "navigation start -> Surah selector lists all 38 in-scope Surahs",
        "results": results,
    }
    out = ROOT_DIR / "reports" / "final"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"page_load_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name, r in results.items():
        if "surah_list" in r and r["surah_list"]:
            s = r["surah_list"]
            print(
                f"{name}: {r['runs']} runs, failed {r['failed_runs']}; Surah list p50 "
                f"{s['p50_ms']} ms, p95 {s['p95_ms']} ms, max {s['max_ms']} ms; under 3 s: "
                f"{r['share_under_3s']:.0%} (95% CI {r['share_under_3s_95ci_wilson']}); "
                f"meets target: {r['meets_target']}"
            )
        else:
            print(f"{name}: {r}")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
