"""A5 guard: browser microphone code keeps audio in memory only.

Scans the frontend audio module (application files, not tests) for any way to
log, store, upload or record audio. A5 sends nothing anywhere; sending chunks to
API-03 belongs to A6 and must live outside this module. The one Blob/object URL
allowed is the AudioWorklet module source, which is code, not audio.
"""

from __future__ import annotations

import re
from pathlib import Path

FRONTEND_SRC = Path(__file__).resolve().parents[2] / "frontend" / "src"
AUDIO_DIR = FRONTEND_SRC / "audio"

FORBIDDEN = {
    "console output": re.compile(r"\bconsole\s*\."),
    "local storage": re.compile(r"\b(localStorage|sessionStorage|indexedDB|caches)\b"),
    "cookies": re.compile(r"document\s*\.\s*cookie"),
    "network": re.compile(
        r"\b(fetch|XMLHttpRequest|WebSocket|EventSource|RTCPeerConnection)\b|sendBeacon"
    ),
    "recording to a file": re.compile(r"\bMediaRecorder\b|\bdownload\s*="),
    "browser speech recognition": re.compile(r"SpeechRecognition"),
    "file system": re.compile(r"showSaveFilePicker|FileSystem"),
}


def _audio_sources() -> list[Path]:
    return [
        p
        for p in AUDIO_DIR.rglob("*")
        if p.is_file() and p.suffix in {".ts", ".tsx"} and ".test." not in p.name
    ]


def test_audio_module_exists() -> None:
    names = {p.name for p in _audio_sources()}
    assert {
        "micCapture.ts",
        "pcm.ts",
        "chunker.ts",
        "browserAudio.ts",
        "MicCapturePanel.tsx",
    } <= names


def test_audio_code_never_logs_stores_or_sends_audio() -> None:
    offenders = []
    for path in _audio_sources():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.lstrip().startswith("//"):
                continue  # comments may describe what the code does not do
            for what, pattern in FORBIDDEN.items():
                if pattern.search(line):
                    offenders.append(f"{path.name}:{number} ({what})")
    assert offenders == [], f"audio privacy guard: {offenders}"


def test_object_urls_are_only_for_the_worklet_source() -> None:
    for path in _audio_sources():
        text = path.read_text(encoding="utf-8")
        if path.name == "browserAudio.ts":
            assert text.count("createObjectURL(") == 1
            assert "new globals.Blob!([WORKLET_SOURCE]" in text
            assert "revokeObjectURL(url)" in text
        else:
            assert "createObjectURL" not in text, path.name


def test_microphone_is_not_opened_when_the_app_loads() -> None:
    # getUserMedia is called only inside the environment's requestMicrophone(),
    # which only MicCapture.start() calls (tested in micCapture.test.ts).
    callers = [
        p.name
        for p in FRONTEND_SRC.rglob("*")
        if p.is_file()
        and p.suffix in {".ts", ".tsx"}
        and ".test." not in p.name
        and "test-support" not in p.parts
        and "getUserMedia(" in p.read_text(encoding="utf-8")
    ]
    assert callers == ["browserAudio.ts"]
