"""A12: automated browser walk-through of the Implementation Phase 1 app.

Drives an installed Chrome or Edge in headless mode through the DevTools
protocol (the ``websockets`` package that FastAPI's stack already provides; no
browser-testing package is installed). The browser runs with a throwaway
profile and a **synthetic 440 Hz tone file** in place of a microphone, so no
real audio is captured. The backend must run with the **scripted provider**
(TEST MODE, not speech recognition), so highlight movement proves the
pipeline and safety rules, never recognition.

Prerequisites (run separately):
- backend: ``$env:RECITATION_PROVIDER="scripted"`` then
  ``.venv\\Scripts\\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000``
- frontend: ``npm run dev`` in ``frontend`` (http://127.0.0.1:5173)

Usage::

    .venv\\Scripts\\python.exe -m backend.tools.a12_browser_check --browser chrome
    .venv\\Scripts\\python.exe -m backend.tools.a12_browser_check --browser edge --with-storage

``--with-storage`` also opts in to saving (A11), saves a position, reloads,
checks the "where you stopped" note and finally uses "Turn off and delete my
data", so the run leaves no stored data behind.

Writes ``reports/a12/browser_<browser>_<UTC timestamp>.json`` and screenshots
(``reports/`` is gitignored). Each check records pass/fail and evidence.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.request
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import websockets

from backend.app.core.config import ROOT_DIR

BROWSERS = {
    "chrome": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ],
    "edge": [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
}
APP_URL = "http://127.0.0.1:5173/"  # overridable with --app-url
FATIHA = "1:1-1:7"
JUZ30 = "78:1-114:6"


def write_tone(path: Path, seconds: int = 20) -> None:
    """A synthetic 440 Hz tone (not speech) used as the fake microphone."""
    rate = 48_000
    frames = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
        for i in range(rate * seconds)
    )
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(frames)


class Page:
    def __init__(self, ws: Any) -> None:
        self.ws = ws
        self.next_id = 0
        self.pending: dict[int, asyncio.Future] = {}
        self.console_errors: list[str] = []
        self.requests: list[str] = []
        self.reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        async for raw in self.ws:
            msg = json.loads(raw)
            if "id" in msg and msg["id"] in self.pending:
                self.pending.pop(msg["id"]).set_result(msg)
            elif (
                msg.get("method") == "Runtime.consoleAPICalled" and msg["params"]["type"] == "error"
            ):
                args = msg["params"].get("args", [])
                self.console_errors.append(
                    " ".join(str(a.get("value", a.get("description", ""))) for a in args)
                )
            elif msg.get("method") == "Runtime.exceptionThrown":
                self.console_errors.append(
                    msg["params"]["exceptionDetails"].get("text", "exception")
                )
            elif msg.get("method") == "Network.requestWillBeSent":
                req = msg["params"]["request"]
                self.requests.append(f'{req["method"]} {req["url"]}')

    async def send(self, method: str, **params: Any) -> dict:
        self.next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[self.next_id] = fut
        await self.ws.send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        msg = await asyncio.wait_for(fut, 30)
        if "error" in msg:
            raise RuntimeError(f"{method}: {msg['error']}")
        return msg.get("result", {})

    async def js(self, expression: str) -> Any:
        result = await self.send(
            "Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True
        )
        if "exceptionDetails" in result:
            raise RuntimeError(
                f"JS error: {result['exceptionDetails'].get('text')} in {expression[:80]}"
            )
        return result["result"].get("value")

    async def wait(self, expression: str, timeout: float = 20.0) -> float:
        start = time.perf_counter()
        while time.perf_counter() - start < timeout:
            if await self.js(f"Boolean({expression})"):
                return time.perf_counter() - start
            await asyncio.sleep(0.1)
        raise TimeoutError(expression)

    async def click_text(self, text: str) -> None:
        ok = await self.js(
            "(() => { const b = [...document.querySelectorAll('button')]"
            f".find(x => x.textContent.trim() === {json.dumps(text)} && !x.disabled);"
            " if (!b) return false; b.click(); return true; })()"
        )
        if not ok:
            raise RuntimeError(f"no enabled button {text!r}")

    async def screenshot(self, path: Path) -> None:
        data = await self.send("Page.captureScreenshot", format="png")
        path.write_bytes(base64.b64decode(data["data"]))


JS_HELPERS = r"""
window.__a12 = {
  state() {
    const words = document.querySelectorAll('.passage .word');
    const ayahs = [...document.querySelectorAll('li.ayah')];
    const live = document.querySelector('.word-highlight');
    return {
      passage: document.querySelector('.passage')?.getAttribute('data-passage-id') ?? null,
      words: words.length,
      ayahs: ayahs.length,
      lastAyah: ayahs.at(-1)?.getAttribute('data-ayah-id') ?? null,
      highlight: live ? { id: live.getAttribute('data-word-id'), pos: Number(live.getAttribute('data-passage-word-index')), mode: live.getAttribute('data-highlight') } : null,
      highlights: document.querySelectorAll('.word-highlight').length,
      testMode: document.querySelector('.tracking-test-mode')?.textContent ?? null,
      tracking: document.querySelector('.tracking-text')?.textContent ?? null,
      panel: document.querySelector('.recitation-panel')?.innerText ?? '',
      error: document.querySelector('.reader-main .status-error')?.innerText ?? null,
    };
  },
  async textMatchesApi(passageId) {
    const res = await fetch('/api/v1/passages/' + passageId);
    const api = await res.json();
    const dom = [...document.querySelectorAll('.passage .word')].map(w => [w.getAttribute('data-word-id'), Number(w.getAttribute('data-passage-word-index')), w.textContent]);
    const words = api.words;
    if (dom.length !== words.length) return { ok: false, reason: 'count ' + dom.length + ' vs ' + words.length };
    for (let i = 0; i < words.length; i++) {
      const w = words[i];
      if (dom[i][0] !== w.word_id || dom[i][1] !== w.passage_word_index || dom[i][2] !== w.display_text) {
        return { ok: false, reason: 'word ' + i + ' ' + JSON.stringify(dom[i]) };
      }
    }
    const domAyahs = [...document.querySelectorAll('li.ayah')].map(li => [li.getAttribute('data-ayah-id'), li.querySelector('.ayah-text').textContent]);
    if (domAyahs.length !== api.ayahs.length) return { ok: false, reason: 'ayah count' };
    for (let i = 0; i < api.ayahs.length; i++) {
      if (domAyahs[i][0] !== api.ayahs[i].ayah_id || domAyahs[i][1] !== api.ayahs[i].display_text) {
        return { ok: false, reason: 'ayah ' + api.ayahs[i].ayah_id };
      }
    }
    return { ok: true, words: words.length, ayahs: api.ayahs.length };
  },
  quranText() { return [...document.querySelectorAll('.passage .ayahs')].map(e => e.textContent).join('\n'); },
  selectSurah(key) {
    const el = document.getElementById('surah-select');
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(el, key);
    el.dispatchEvent(new Event('change', { bubbles: true }));
  },
  setSelect(id, value) {
    const el = document.getElementById(id);
    Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(el, value);
    el.dispatchEvent(new Event('change', { bubbles: true }));
  },
  overflow() { return document.scrollingElement.scrollWidth - window.innerWidth; },
  counts() { const d = [...document.querySelectorAll('.recitation-counts dd')].map(x => Number(x.textContent)); return { captured: d[0], confirmed: d[1], rejected: d[2], pending: d[3], unconfirmed: d[4] }; },
};
true
"""


class Run:
    def __init__(self, page: Page, out: Path, app_url: str) -> None:
        self.page = page
        self.app_url = app_url
        self.out = out
        self.checks: list[dict[str, Any]] = []
        self.timings: dict[str, float] = {}

    def check(self, name: str, ok: bool, evidence: Any = None) -> None:
        self.checks.append({"check": name, "pass": bool(ok), "evidence": evidence})
        print(
            ("PASS " if ok else "FAIL ") + name + (f"  {evidence}" if evidence is not None else "")
        )

    async def state(self) -> dict:
        return await self.page.js("window.__a12.state()")

    async def timeline(self, seconds: float) -> list[dict]:
        samples = []
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            s = await self.state()
            counts = await self.page.js("window.__a12.counts()")
            samples.append({"highlight": s["highlight"], **counts})
            await asyncio.sleep(0.25)
        return samples

    def check_settled(self, action: str, timeline: list[dict], mode: str) -> None:
        """After Pause/Stop: no new audio is captured; answers already in flight may
        still confirm words (in order, forward only); once nothing is waiting, the
        highlight no longer moves and shows the expected look."""
        captured = {t["captured"] for t in timeline}
        positions = [t["highlight"]["pos"] for t in timeline if t["highlight"]]
        drained = [t for t in timeline if t["pending"] == 0]
        settled = drained[0]["highlight"] if drained else None
        after = [t["highlight"] for t in drained]
        evidence = {
            "captured_during": sorted(captured),
            "positions": sorted(set(positions)),
            "late_confirmations": len(set(positions)) - 1,
            "settled_on": settled,
        }
        self.check(
            f"{action}: no audio captured afterwards",
            len(captured) == 1,
            evidence["captured_during"],
        )
        self.check(
            f"{action}: in-flight answers only move forward",
            positions == sorted(positions),
            evidence["positions"],
        )
        self.check(
            f"{action}: once nothing is waiting the highlight stays put with the '{mode}' look",
            bool(drained)
            and settled is not None
            and settled["mode"] == mode
            and all(h == settled for h in after),
            evidence,
        )

    async def open_app(self) -> None:
        p = self.page
        start = time.perf_counter()
        await p.send("Page.navigate", url=self.app_url)
        await p.wait("document.readyState === 'complete'", 30)
        await p.js(JS_HELPERS)
        await p.wait("document.querySelectorAll('.passage-option').length === 2", 30)
        self.timings.setdefault("app_load_to_surah_list_s", round(time.perf_counter() - start, 3))

    async def load(self, passage_id: str, words: int, ayahs: int) -> dict:
        p = self.page
        start = time.perf_counter()
        await p.js(
            f"document.querySelector('.passage-option[data-passage-id=\"{passage_id}\"]').click()"
        )
        await p.wait(
            f"document.querySelector('.passage')?.getAttribute('data-passage-id') === '{passage_id}'"
            f" && document.querySelectorAll('.passage .word').length === {words}",
            40,
        )
        self.timings[f"load_{passage_id}_s"] = round(time.perf_counter() - start, 3)
        s = await self.state()
        self.check(
            f"load {passage_id}: {ayahs} Ayahs, {words} words",
            s["ayahs"] == ayahs and s["words"] == words,
            s["lastAyah"],
        )
        return s

    async def flow(self, with_storage: bool) -> None:
        p = self.page
        await self.open_app()
        surahs = await p.js("document.querySelectorAll('.surah-list li').length")
        self.check("Surah list shows 38 in-scope Surahs", surahs == 38, surahs)
        await p.screenshot(self.out / "01_initial.png")

        await self.load(FATIHA, 29, 7)
        match = await p.js(f"window.__a12.textMatchesApi('{FATIHA}')")
        self.check(
            "Al-Fatiha DOM text, word IDs and positions equal the API exactly", match["ok"], match
        )
        rtl = await p.js("getComputedStyle(document.querySelector('.ayahs')).direction")
        self.check("Quran text renders right to left", rtl == "rtl", rtl)

        await p.js("window.__a12.selectSurah('surah-112')")
        await p.wait(
            "document.querySelector('.passage')?.getAttribute('data-passage-id') === '112:1-112:4'"
        )
        s = await self.state()
        self.check(
            "single-Surah selector loads Surah 112 in full",
            s["ayahs"] == 4 and s["lastAyah"] == "112:4",
            s["lastAyah"],
        )

        s = await self.load(JUZ30, 2456, 564)
        self.check("Juz 30 ends at 114:6", s["lastAyah"] == "114:6", s["lastAyah"])
        match = await p.js(f"window.__a12.textMatchesApi('{JUZ30}')")
        self.check(
            "Juz 30 DOM text, word IDs and positions equal the API exactly", match["ok"], match
        )
        await p.js("document.querySelector('li.ayah[data-ayah-id=\"114:6\"]').scrollIntoView()")
        visible = await p.js(
            "(() => { const r = document.querySelector('li.ayah[data-ayah-id=\"114:6\"]').getBoundingClientRect();"
            " return r.top < innerHeight && r.bottom > 0; })()"
        )
        self.check("Juz 30 scrolls to the final Ayah", visible)
        await p.screenshot(self.out / "02_juz30_end.png")
        await p.js("window.scrollTo(0, 0)")

        # --- scripted recitation (TEST MODE) on Al-Fatiha ---
        await self.load(FATIHA, 29, 7)
        before = await p.js("window.__a12.quranText()")
        start = time.perf_counter()
        await p.click_text("Start recitation")
        await p.wait("document.querySelector('.word-highlight-live')", 30)
        self.timings["start_to_first_confirmed_word_s"] = round(time.perf_counter() - start, 3)
        seen: list[int] = []
        for _ in range(40):
            s = await self.state()
            if s["highlight"] and (not seen or seen[-1] != s["highlight"]["pos"]):
                seen.append(s["highlight"]["pos"])
            await asyncio.sleep(0.25)
        s = await self.state()
        self.check(
            "TEST MODE label is visible on the reader",
            bool(s["testMode"]) and "TEST MODE" in s["testMode"],
            s["testMode"],
        )
        self.check(
            "panel states the scripted provider is not recognition", "TEST MODE" in s["panel"], None
        )
        self.check(
            "live highlight moves forward only", len(seen) >= 2 and seen == sorted(seen), seen
        )
        self.check("exactly one highlighted word", s["highlights"] == 1, s["highlights"])
        after = await p.js("window.__a12.quranText()")
        self.check("highlighting does not change the Quran text", before == after, len(after))
        await p.screenshot(self.out / "03_live_highlight.png")

        await p.click_text("Pause")
        await p.wait(
            "document.querySelector('.recitation-panel').innerText.includes('Paused: the microphone is off')",
            15,
        )
        timeline = await self.timeline(5.0)
        self.check_settled("Pause", timeline, "held")
        held = timeline[-1]["highlight"]
        await p.click_text("Resume")
        await p.wait("document.querySelector('.recitation-panel').innerText.includes('Pause')", 15)
        await asyncio.sleep(3.0)
        resumed = (await self.state())["highlight"]
        self.check(
            "resume continues from the kept word (never backwards)",
            resumed is not None and resumed["pos"] >= held["pos"],
            resumed,
        )

        await p.click_text("Stop")
        await p.wait(
            "document.querySelector('.word-highlight-ended') || !document.querySelector('.word-highlight')",
            15,
        )
        timeline = await self.timeline(4.0)
        self.check_settled("Stop", timeline, "ended")
        await p.screenshot(self.out / "04_after_stop.png")

        await self.load(JUZ30, 2456, 564)
        s = await self.state()
        self.check(
            "switching passage removes the old highlight and status",
            s["highlights"] == 0 and s["tracking"] is None,
            s["highlight"],
        )
        await self.load(FATIHA, 29, 7)
        s = await self.state()
        self.check(
            "re-choosing the same passage does not bring back the old highlight",
            s["highlights"] == 0,
            s["highlight"],
        )

        # --- display preferences (local only before opt-in) ---
        await p.js("document.querySelector('.settings-details').open = true")
        size_before = await p.js(
            "parseFloat(getComputedStyle(document.querySelector('.ayahs')).fontSize)"
        )
        await p.js("window.__a12.setSelect('text-size-select', 'x-large')")
        await p.js("window.__a12.setSelect('contrast-select', 'high')")
        await asyncio.sleep(0.3)
        size_after = await p.js(
            "parseFloat(getComputedStyle(document.querySelector('.ayahs')).fontSize)"
        )
        attrs = await p.js(
            "[document.querySelector('.app-shell').dataset.textSize, document.querySelector('.app-shell').dataset.contrast]"
        )
        self.check(
            "text size preference enlarges the Quran text",
            size_after > size_before * 1.3,
            [size_before, size_after],
        )
        self.check("contrast preference applies", attrs == ["x-large", "high"], attrs)
        match = await p.js(f"window.__a12.textMatchesApi('{FATIHA}')")
        self.check("display preferences do not change the text", match["ok"], match)
        storage_calls = [
            r
            for r in p.requests
            if "/anonymous-clients" in r or "/preferences" in r or "/reading-progress" in r
        ]
        self.check(
            "nothing is sent to storage endpoints before opt-in", not storage_calls, storage_calls
        )
        await p.screenshot(self.out / "05_preferences.png")
        await p.js(
            "window.__a12.setSelect('text-size-select', 'medium'); window.__a12.setSelect('contrast-select', 'standard')"
        )

        if with_storage:
            await self.storage_flow()

        # --- narrow width ---
        await p.send(
            "Emulation.setDeviceMetricsOverride",
            width=390,
            height=844,
            deviceScaleFactor=2,
            mobile=True,
        )
        await asyncio.sleep(0.8)
        overflow = await p.js("window.__a12.overflow()")
        self.check("no horizontal overflow at 390 px width", overflow <= 1, overflow)
        await p.screenshot(self.out / "06_narrow.png")
        await p.send("Emulation.clearDeviceMetricsOverride")

    async def storage_flow(self) -> None:
        p = self.page
        await p.click_text("Turn on saving where I stopped")
        await p.wait(
            "[...document.querySelectorAll('button')].some(b => b.textContent.includes('Pause saving'))",
            15,
        )
        token_in_url = [r for r in p.requests if "Bearer" in r]
        self.check("opt-in succeeds; token never placed in a request URL", not token_in_url)
        await p.click_text("Start recitation")
        await p.wait("document.querySelector('.word-highlight-live')", 30)
        await asyncio.sleep(2.5)
        await p.click_text("Pause")
        await p.wait("document.querySelector('.saved-list li')", 15)
        saved = await p.js("document.querySelector('.saved-list li').innerText")
        confirmed = (await self.state())["highlight"]
        self.check(
            "Pause saves the server-confirmed word",
            confirmed is not None and confirmed["id"] in saved,
            {"saved": saved, "confirmed": confirmed},
        )
        await p.click_text("Stop")
        await asyncio.sleep(1.0)
        await self.open_app()
        await self.load(FATIHA, 29, 7)
        await p.wait("document.querySelector('.saved-banner')", 15)
        banner = await p.js("document.querySelector('.saved-banner').innerText")
        marked = await p.js(
            "document.querySelector('.word-saved')?.getAttribute('data-word-id') ?? null"
        )
        self.check(
            "after reload the saved word is marked and the note is shown",
            bool(marked) and marked in banner,
            banner,
        )
        mic_started = await p.js(
            "document.querySelector('.recitation-panel').innerText.includes('Pause')"
        )
        self.check("reload never starts the microphone", not mic_started)
        await p.screenshot(self.out / "07_saved_position.png")
        await p.js("document.querySelector('.settings-details').open = true")
        await p.click_text("Pause saving (keep my data)")
        await p.wait(
            "[...document.querySelectorAll('button')].some(b => b.textContent === 'Resume saving')",
            10,
        )
        still = await p.js("document.querySelectorAll('.saved-list li').length")
        self.check("Pause saving keeps saved data", still == 1, still)
        await p.click_text("Resume saving")
        await p.wait(
            "[...document.querySelectorAll('button')].some(b => b.textContent.includes('Pause saving'))",
            10,
        )
        await p.click_text("Delete saved positions")
        await p.wait("document.querySelectorAll('.saved-list li').length === 0", 10)
        self.check("Delete saved positions removes them", True)
        await p.click_text("Turn off and delete my data")
        await p.wait("document.querySelector('.settings-confirm')", 5)
        await p.click_text("Yes, delete everything")
        await p.wait(
            "[...document.querySelectorAll('button')].some(b => b.textContent === 'Turn on saving where I stopped')",
            10,
        )
        token = await p.js("localStorage.getItem('noor.anonymousToken.v1')")
        self.check(
            "Turn off and delete removes server data and the browser's token", token is None, token
        )


async def main_async(args: argparse.Namespace) -> int:
    exe = next((b for b in BROWSERS[args.browser] if Path(b).is_file()), None)
    if exe is None:
        raise SystemExit(f"{args.browser} not found")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = ROOT_DIR / "reports" / "a12" / f"browser_{args.browser}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="a12-profile-"))
    tone = profile / "tone.wav"
    write_tone(tone)
    port = args.port
    proc = subprocess.Popen(
        [
            exe,
            "--headless=new",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}",
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={tone}",
            "--window-size=1280,900",
            "--no-first-run",
            "--no-default-browser-check",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version") as r:
                    version = json.load(r)["Browser"]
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
            await page.send("Network.enable")
            await page.send("Page.enable")
            run = Run(page, out, args.app_url)
            error = None
            try:
                await run.flow(args.with_storage)
            except Exception as exc:  # recorded, not hidden
                error = f"{type(exc).__name__}: {exc}"
                print("ABORTED", error)
                await page.screenshot(out / "zz_aborted.png")
            unexpected = list(page.console_errors)
            run.check("no console errors or uncaught exceptions", not unexpected, unexpected[:5])
            report = {
                "browser": version,
                "app_url": args.app_url,
                "fake_microphone": "synthetic 440 Hz tone file (no real audio)",
                "provider": "scripted (TEST MODE, not speech recognition)",
                "with_storage": args.with_storage,
                "aborted": error,
                "timings": run.timings,
                "checks": run.checks,
                "passed": sum(c["pass"] for c in run.checks),
                "failed": sum(not c["pass"] for c in run.checks),
            }
            (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            page.reader.cancel()
            print(f"{report['passed']} passed, {report['failed']} failed; report in {out}")
            return 0 if report["failed"] == 0 and error is None else 1
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--browser", choices=sorted(BROWSERS), default="chrome")
    parser.add_argument("--with-storage", action="store_true")
    parser.add_argument("--port", type=int, default=9333)
    parser.add_argument("--app-url", default=APP_URL)
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
