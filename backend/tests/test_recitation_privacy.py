"""A6 guard: the backend audio path keeps audio in memory only (D-005).

Static scan of the A6 modules that touch audio bodies. They must not open
files, use temporary files, databases, serialisers or network clients, and
their log calls must never pass the body, samples or chunk objects. Runtime
checks (logs, responses, disk, sockets) are in ``test_recitation_api.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "app"
AUDIO_PATH_MODULES = [
    BACKEND / "api" / "v1" / "recitation.py",
    BACKEND / "services" / "recitation_sessions.py",
    BACKEND / "services" / "audio_wire.py",
    BACKEND / "services" / "provider_registry.py",
    BACKEND / "services" / "scripted_provider.py",  # A7
]

FORBIDDEN = {
    "file access": re.compile(r"\bopen\(|write_bytes|write_text|\.tofile\(|np\.save|shutil"),
    "temporary files": re.compile(r"\btempfile\b|NamedTemporaryFile"),
    "database": re.compile(r"sqlalchemy|psycopg|sqlite3|\bSession\(\)"),
    "serialisation to storage": re.compile(r"\bpickle\b|\bshelve\b|\bwave\b|soundfile"),
    "network clients": re.compile(r"\b(requests|httpx|urllib|aiohttp|socket|smtplib)\b"),
    "printing": re.compile(r"\bprint\("),
}
LOG_CALL = re.compile(r"logger\.\w+\((.*)")
AUDIO_NAMES = re.compile(r"\b(body|buffer|samples|chunk|part|result|exc)\b(?!\)\.__name__)")


def _code_lines(path: Path) -> list[tuple[int, str]]:
    lines = []
    in_docstring = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if stripped.count('"""') == 1:
            in_docstring = not in_docstring
            continue
        if in_docstring or stripped.startswith("#") or stripped.startswith('"""'):
            continue
        lines.append((number, line.split("#", 1)[0]))
    return lines


def test_audio_path_modules_exist() -> None:
    assert all(path.is_file() for path in AUDIO_PATH_MODULES)


def test_no_storage_or_network_in_the_audio_path() -> None:
    offenders = [
        f"{path.name}:{number} ({what})"
        for path in AUDIO_PATH_MODULES
        for number, line in _code_lines(path)
        for what, pattern in FORBIDDEN.items()
        if pattern.search(line)
    ]
    assert offenders == [], offenders


def test_log_calls_pass_only_type_names_or_codes() -> None:
    offenders = []
    for path in AUDIO_PATH_MODULES:
        for number, line in _code_lines(path):
            match = LOG_CALL.search(line)
            if not match:
                continue
            arguments = match.group(1)
            cleaned = re.sub(r"type\(\w+\)\.__name__", "", arguments)
            cleaned = re.sub(r'"[^"]*"', '""', cleaned)  # fixed message text is fine
            if AUDIO_NAMES.search(cleaned) or "%r" in arguments or "repr(" in arguments:
                offenders.append(f"{path.name}:{number}")
    assert offenders == [], offenders


def test_scripted_provider_keeps_no_audio() -> None:
    """A7: a scripted stream holds only its script cursor, never chunk samples."""
    import struct
    from uuid import uuid4

    from backend.app.services.quran_content import get_quran_content_service
    from backend.app.services.scripted_provider import Script, ScriptedProvider, WordIndex
    from ml.tracking.contracts import AudioChunk

    provider = ScriptedProvider(
        Script.model_validate({"name": "p", "steps": [{"say": ["1:1:1"]}]}),
        WordIndex(get_quran_content_service().segmentations()),
        app_environment="test",
    )
    handle = provider.open_stream(uuid4())
    samples = struct.pack("<8000h", *([1234] * 8000))
    result = provider.process(
        handle,
        AudioChunk(session_id=uuid4(), sequence_number=0, stream_start_ms=0, samples=samples),
    )
    held = [v for v in vars(handle).values()] + [v for v in vars(provider).values()]
    assert not any(isinstance(v, (bytes, bytearray, memoryview)) for v in held)
    assert samples not in repr(result).encode()
    provider.close_stream(handle)
