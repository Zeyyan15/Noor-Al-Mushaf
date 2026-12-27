"""A12: automated browser runs of the A10 failure drills (M-01 to M-06).

Uses the same headless Chrome/Edge driver as ``a12_browser_check`` (synthetic
tone instead of a microphone, throwaway profile, scripted provider in TEST MODE).
This tool starts and stops **its own** backend on port 8101, which is what lets
it stop the backend mid-session, so it never touches a backend you are running.
The app must be served on ``--app-url`` with ``/api`` forwarded to port 8101.

These runs are automated evidence only. They do not replace the manual
procedure in ``docs/A10_FAILURE_TESTS.md``: a headless browser has no
microphone indicator to look at, and permission denial is set through the
DevTools protocol rather than the browser's site settings.

Usage::

    .venv\\Scripts\\python.exe -m backend.tools.a12_failure_drills --browser chrome --app-url http://127.0.0.1:5181/
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import websockets

from backend.app.core.config import ROOT_DIR
from backend.tools.a12_browser_check import BROWSERS, JS_HELPERS, Page, write_tone

BACKEND_PORT = 8101
LOST = "The connection to the server was lost"
RETRYING = "Connection problem: no answer from the server"
NOT_RESPONDING = "Speech recognition is not responding"
TOOK_TOO_LONG = "Speech recognition took too long"
BRIEFLY = "Speech recognition was briefly unavailable"
MIC_BLOCKED = "Microphone access was blocked"
SERVER_DOWN = "The server is not responding. Check that it is running, then select Try again."


class Backend:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def start(self, script: str | None = None) -> None:
        env = dict(os.environ, RECITATION_PROVIDER="scripted")
        env.pop("RECITATION_SCRIPT", None)
        if script:
            env["RECITATION_SCRIPT"] = script
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "backend.app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(BACKEND_PORT),
            ],
            cwd=ROOT_DIR,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(150):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{BACKEND_PORT}/health", timeout=1):
                    return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("backend did not start")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


class Drills:
    def __init__(self, page: Page, backend: Backend, app_url: str, origin: str) -> None:
        self.page = page
        self.backend = backend
        self.app_url = app_url
        self.origin = origin
        self.checks: list[dict] = []

    def check(self, name: str, ok: bool, evidence: object = None) -> None:
        self.checks.append({"check": name, "pass": bool(ok), "evidence": evidence})
        print(
            ("PASS " if ok else "FAIL ") + name + (f"  {evidence}" if evidence is not None else "")
        )

    async def panel(self) -> str:
        return await self.page.js("document.querySelector('.recitation-panel').innerText")

    async def open_fatiha(self) -> None:
        p = self.page
        await p.send("Page.navigate", url=self.app_url)
        await p.wait("document.readyState === 'complete'", 30)
        await p.js(JS_HELPERS)
        await p.wait("document.querySelectorAll('.passage-option').length === 2", 30)
        await p.js("document.querySelector('.passage-option[data-passage-id=\"1:1-1:7\"]').click()")
        await p.wait("document.querySelectorAll('.passage .word').length === 29", 30)

    async def m01_m02(self) -> None:
        p = self.page
        self.backend.start()
        await self.open_fatiha()
        await p.click_text("Start recitation")
        await p.wait("document.querySelector('.word-highlight-live')", 30)
        await asyncio.sleep(1.0)
        self.backend.stop()
        saw_retry = False
        start = time.perf_counter()
        while time.perf_counter() - start < 30:
            text = await self.panel()
            saw_retry = saw_retry or RETRYING in text
            if LOST in text:
                break
            await asyncio.sleep(0.2)
        text = await self.panel()
        s = await p.js("window.__a12.state()")
        self.check(
            "M-01 backend stopped: 'connection lost' shown",
            LOST in text,
            round(time.perf_counter() - start, 1),
        )
        self.check("M-01 'retrying' (connection problem) shown first", saw_retry)
        self.check(
            "M-01 highlight kept, drawn as ended; Quran text kept",
            s["highlight"] is not None and s["highlight"]["mode"] == "ended" and s["words"] == 29,
            s["highlight"],
        )
        self.check(
            "M-01 microphone released (Start a new session offered, no Pause)",
            "Start a new session" in text and "\nPause" not in text,
        )
        old = s["highlight"]
        self.backend.start()
        await p.click_text("Start a new session")
        await p.wait("document.querySelector('.word-highlight-live')", 30)
        s = await p.js("window.__a12.state()")
        self.check(
            "M-02 after restart a new session tracks from the script's start, old highlight gone",
            s["highlights"] == 1 and s["highlight"]["pos"] < old["pos"],
            {"old": old, "new": s["highlight"]},
        )
        await p.click_text("Stop")
        await asyncio.sleep(1.0)
        self.backend.stop()

    async def m03(self) -> None:
        p = self.page
        self.backend.start("drill_provider_unavailable")
        await self.open_fatiha()
        await p.click_text("Start recitation")
        saw_brief = False
        start = time.perf_counter()
        while time.perf_counter() - start < 60:
            text = await self.panel()
            saw_brief = saw_brief or BRIEFLY in text
            if NOT_RESPONDING in text:
                break
            await asyncio.sleep(0.2)
        text = await self.panel()
        s = await p.js("window.__a12.state()")
        self.check("M-03 one 'briefly unavailable' note first", saw_brief)
        self.check(
            "M-03 repeated failures end the session with 'not responding'", NOT_RESPONDING in text
        )
        self.check(
            "M-03 highlight kept, microphone released",
            s["highlight"] is not None and "Start a new session" in text,
            s["highlight"],
        )
        self.backend.stop()

    async def m04(self) -> None:
        p = self.page
        self.backend.start("drill_provider_timeout")
        await self.open_fatiha()
        await p.click_text("Start recitation")
        start = time.perf_counter()
        before = None
        while time.perf_counter() - start < 60:
            text = await self.panel()
            if TOOK_TOO_LONG in text:
                break
            before = (await p.js("window.__a12.state()"))["highlight"]
            await asyncio.sleep(0.2)
        text = await self.panel()
        s = await p.js("window.__a12.state()")
        self.check("M-04 slow chunk reported as 'took too long'", TOOK_TOO_LONG in text)
        self.check(
            "M-04 session continues (Pause still offered) and highlight kept",
            "Pause" in text and s["highlight"] is not None,
            {"before": before, "after": s["highlight"]},
        )
        await p.click_text("Stop")
        await asyncio.sleep(1.0)
        self.backend.stop()

    async def m05(self) -> None:
        p = self.page
        self.backend.start()
        await p.send(
            "Browser.setPermission",
            permission={"name": "microphone"},
            setting="denied",
            origin=self.origin,
        )
        await self.open_fatiha()
        await p.click_text("Start recitation")
        await p.wait(
            f"document.querySelector('.recitation-panel').innerText.includes({json.dumps(MIC_BLOCKED)})",
            20,
        )
        text = await self.panel()
        self.check(
            "M-05 permission denied shows the microphone-blocked message", MIC_BLOCKED in text
        )
        self.check(
            "M-05 no highlight and no live session",
            (await p.js("window.__a12.state()"))["highlights"] == 0 and "\nPause" not in text,
        )
        await p.send(
            "Browser.setPermission",
            permission={"name": "microphone"},
            setting="granted",
            origin=self.origin,
        )
        await p.click_text("Start a new session")
        await p.wait("document.querySelector('.word-highlight-live')", 30)
        self.check("M-05 after allowing the microphone, a new session works", True)
        await p.click_text("Stop")
        await asyncio.sleep(1.0)
        self.backend.stop()

    async def m06(self) -> None:
        p = self.page
        self.backend.start()
        await self.open_fatiha()
        self.backend.stop()
        await p.js(
            "document.querySelector('.passage-option[data-passage-id=\"78:1-114:6\"]').click()"
        )
        await p.wait("document.querySelector('.reader-main .status-error')", 30)
        s = await p.js("window.__a12.state()")
        self.check(
            "M-06 passage load with backend down: 'server is not responding'",
            s["error"] is not None and SERVER_DOWN in s["error"],
            s["error"],
        )
        self.check(
            "M-06 no Arabic text shown while the error is displayed", s["words"] == 0, s["words"]
        )
        self.backend.start()
        await p.click_text("Try again")
        await p.wait("document.querySelectorAll('.passage .word').length === 2456", 40)
        self.check("M-06 Try again loads Juz 30 after the restart", True)
        self.backend.stop()


async def run_in_browser(
    exe: str,
    args: argparse.Namespace,
    port: int,
    names: tuple[str, ...],
    fake_ui: bool,
    checks: list[dict],
) -> None:
    """Run some drills in a fresh headless browser. ``fake_ui`` auto-approves the
    microphone prompt; M-05 runs without it so a denied permission is honoured."""
    profile = Path(tempfile.mkdtemp(prefix="a12-drills-"))
    tone = profile / "tone.wav"
    write_tone(tone, seconds=60)
    flags = [
        "--headless=new",
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile}",
        "--use-fake-device-for-media-stream",
        f"--use-file-for-fake-audio-capture={tone}",
        "--no-first-run",
    ]
    if fake_ui:
        flags.append("--use-fake-ui-for-media-stream")
    proc = subprocess.Popen(
        [exe, *flags, "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    backend = Backend()
    try:
        targets: list = []
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as r:
                    targets = [t for t in json.load(r) if t["type"] == "page"]
                if targets:
                    break
            except OSError:
                pass
            await asyncio.sleep(0.2)
        async with websockets.connect(
            targets[0]["webSocketDebuggerUrl"], max_size=50_000_000
        ) as ws:
            page = Page(ws)
            await page.send("Runtime.enable")
            await page.send("Page.enable")
            drills = Drills(page, backend, args.app_url, args.app_url.rstrip("/"))
            for name in names:
                try:
                    await getattr(drills, name)()
                except Exception as exc:  # recorded, not hidden
                    drills.check(f"{name} completed", False, f"{type(exc).__name__}: {exc}")
                    backend.stop()
            checks.extend(drills.checks)
            page.reader.cancel()
    finally:
        backend.stop()
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


async def main_async(args: argparse.Namespace) -> int:
    exe = next((b for b in BROWSERS[args.browser] if Path(b).is_file()), None)
    if exe is None:
        raise SystemExit(f"{args.browser} not found")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT_DIR / "reports" / "a12" / f"drills_{args.browser}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    await run_in_browser(exe, args, args.port, ("m01_m02", "m03", "m04", "m06"), True, checks)
    await run_in_browser(exe, args, args.port + 1, ("m05",), False, checks)
    report = {
        "browser": args.browser,
        "provider": "scripted (TEST MODE, not speech recognition)",
        "checks": checks,
        "passed": sum(c["pass"] for c in checks),
        "failed": sum(not c["pass"] for c in checks),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['passed']} passed, {report['failed']} failed; report in {out}")
    return 0 if report["failed"] == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--browser", choices=sorted(BROWSERS), default="chrome")
    parser.add_argument("--port", type=int, default=9335)
    parser.add_argument("--app-url", default="http://127.0.0.1:5181/")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
