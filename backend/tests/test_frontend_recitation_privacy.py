"""A6 guard: the frontend sends audio only to this app's own API, and nowhere else.

Scans the A6 sending code (``frontend/src/recitation`` and the session API
client) for logging, storage, recording, third-party speech recognition and
absolute URLs, and checks that the header names and content type the client
sends are exactly the ones the backend reads.
"""

from __future__ import annotations

import re
from pathlib import Path

from backend.app.services.recitation_sessions import (
    CAPTURE_START_HEADER,
    REASON_SESSION_CAPACITY,
    SEQUENCE_HEADER,
    STREAM_START_HEADER,
)
from ml.tracking.contracts import AUDIO_CONTENT_TYPE

FRONTEND_SRC = Path(__file__).resolve().parents[2] / "frontend" / "src"
CLIENT = FRONTEND_SRC / "api" / "recitationClient.ts"
SENDING_CODE = [
    CLIENT,
    *(
        p
        for p in (FRONTEND_SRC / "recitation").rglob("*")
        if p.suffix in {".ts", ".tsx"} and ".test." not in p.name
    ),
]

FORBIDDEN = {
    "console output": re.compile(r"\bconsole\s*\."),
    "local storage": re.compile(r"\b(localStorage|sessionStorage|indexedDB|caches)\b"),
    "cookies": re.compile(r"document\s*\.\s*cookie"),
    "other transports": re.compile(
        r"\b(XMLHttpRequest|WebSocket|EventSource|RTCPeerConnection)\b|sendBeacon"
    ),
    "recording to a file": re.compile(r"\bMediaRecorder\b|\bdownload\s*=|createObjectURL"),
    "browser speech recognition": re.compile(r"SpeechRecognition"),
    "absolute URLs": re.compile(r"https?://|wss?://"),
}


def test_sending_code_exists() -> None:
    names = {p.name for p in SENDING_CODE}
    assert {"recitationClient.ts", "recitationController.ts", "RecitationPanel.tsx"} <= names


def test_sending_code_never_logs_stores_or_sends_audio_elsewhere() -> None:
    offenders = []
    for path in SENDING_CODE:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.lstrip().startswith("//"):
                continue
            for what, pattern in FORBIDDEN.items():
                if pattern.search(line):
                    offenders.append(f"{path.name}:{number} ({what})")
    assert offenders == [], offenders


def test_client_uses_only_relative_api_paths() -> None:
    source = CLIENT.read_text(encoding="utf-8")
    assert "`${API_V1}/recitation/sessions`" in source
    assert 'API_V1 = "/api/v1"' in (FRONTEND_SRC / "api" / "client.ts").read_text(encoding="utf-8")


def test_client_headers_match_the_backend() -> None:
    source = CLIENT.read_text(encoding="utf-8")
    for name, value in {
        "SEQUENCE_HEADER": SEQUENCE_HEADER,
        "STREAM_START_HEADER": STREAM_START_HEADER,
        "CAPTURE_START_HEADER": CAPTURE_START_HEADER,
    }.items():
        assert f'export const {name} = "{value}";' in source
    contracts = (FRONTEND_SRC / "api" / "contracts.ts").read_text(encoding="utf-8")
    assert f'export const AUDIO_CONTENT_TYPE = "{AUDIO_CONTENT_TYPE}";' in contracts
    assert '"Content-Type": AUDIO_CONTENT_TYPE' in source


def test_capacity_reason_matches_the_backend() -> None:
    """D-035: the frontend tells a full server apart by ``details.reason``."""
    controller = (FRONTEND_SRC / "recitation" / "recitationController.ts").read_text(
        encoding="utf-8"
    )
    assert f'export const REASON_SESSION_CAPACITY = "{REASON_SESSION_CAPACITY}";' in controller
