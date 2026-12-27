"""A11 guard (D-038): the saving code in the browser keeps the bearer token private.

Scans ``frontend/src/settings`` and the storage API client for console output,
other transports, cookies and absolute URLs; checks the token is sent only in
the Authorization header and that local storage is touched only through the
injected store (``browserStore``), never directly by the controller.
"""

from __future__ import annotations

import re
from pathlib import Path

FRONTEND_SRC = Path(__file__).resolve().parents[2] / "frontend" / "src"
CLIENT = FRONTEND_SRC / "api" / "storageClient.ts"
SETTINGS = sorted(
    p
    for p in (FRONTEND_SRC / "settings").rglob("*")
    if p.suffix in {".ts", ".tsx"} and ".test." not in p.name
)
CODE = [CLIENT, *SETTINGS]

FORBIDDEN = {
    "console output": re.compile(r"\bconsole\s*\."),
    "cookies": re.compile(r"document\s*\.\s*cookie"),
    "other transports": re.compile(
        r"\b(XMLHttpRequest|WebSocket|EventSource|RTCPeerConnection)\b|sendBeacon"
    ),
    "absolute URLs": re.compile(r"https?://"),
    "session storage or indexedDB": re.compile(r"\b(sessionStorage|indexedDB)\b"),
}


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_guarded_files_exist() -> None:
    names = {p.name for p in SETTINGS}
    assert {
        "storageController.ts",
        "displayPreferences.ts",
        "SettingsPanel.tsx",
        "savePoint.ts",
    } <= names
    assert CLIENT.is_file()


def test_no_forbidden_apis() -> None:
    for path in CODE:
        text = _source(path)
        for label, pattern in FORBIDDEN.items():
            assert not pattern.search(text), f"{label} in {path.name}"


def test_local_storage_only_in_browser_store_helper() -> None:
    for path in CODE:
        text = _source(path)
        if "localStorage" not in text:
            continue
        assert path.name == "displayPreferences.ts", path.name
        helper = re.search(r"export function browserStore\(\)[^{]*\{(.*?)\n\}", text, re.S)
        assert helper is not None
        code = "\n".join(
            line for line in text.splitlines() if not line.lstrip().startswith(("//", "/*", "*"))
        )
        assert code.count("localStorage") == helper.group(1).count(
            "localStorage"
        ), "localStorage is used only inside browserStore()"


def test_token_sent_only_as_bearer_header() -> None:
    text = _source(CLIENT)
    assert "headers.Authorization = `Bearer ${token}`" in text
    # The token never appears in a path or query string.
    for path_literal in re.findall(r"`(/[^`]*)`", text):
        assert "token" not in path_literal, path_literal
    assert "?token" not in text and "&token" not in text


def test_ui_never_receives_the_token() -> None:
    controller = _source(FRONTEND_SRC / "settings" / "storageController.ts")
    snapshot = re.search(r"export interface StorageSnapshot \{(.*?)\n\}", controller, re.S)
    assert snapshot is not None
    assert "token" not in snapshot.group(1).lower()
    panel = _source(FRONTEND_SRC / "settings" / "SettingsPanel.tsx")
    assert "TOKEN_KEY" not in panel and "Bearer" not in panel


def test_no_achievement_wording() -> None:
    for path in [*SETTINGS, FRONTEND_SRC / "reader" / "QuranReader.tsx"]:
        text = _source(path).lower()
        for word in (
            "memoris",
            "memoriz",
            "proficien",
            "fluency",
            "mastered",
            "achievement unlocked",
        ):
            assert word not in text, f"{word} in {path.name}"
