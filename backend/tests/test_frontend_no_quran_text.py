"""A3 guard: the frontend application source must not contain Arabic text.

Canonical Quran text reaches the browser only through the A2 API. Test files and
test-support fixtures are excluded: their Arabic strings are synthetic letter
names, documented as not Quran text.
"""

from __future__ import annotations

import re
from pathlib import Path

FRONTEND_SRC = Path(__file__).resolve().parents[2] / "frontend" / "src"
SOURCE_SUFFIXES = {".ts", ".tsx", ".js", ".jsx", ".css", ".html", ".json"}
# Arabic, Arabic Supplement, Arabic Extended-A/B, Presentation Forms-A/B.
ARABIC = re.compile(r"[؀-ۿݐ-ݿࡰ-ࣿﭐ-﷿ﹰ-﻿]")


def _application_files() -> list[Path]:
    files = []
    for path in FRONTEND_SRC.rglob("*"):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        if "test-support" in path.parts or ".test." in path.name:
            continue
        files.append(path)
    return files


def test_frontend_application_source_exists() -> None:
    names = {p.name for p in _application_files()}
    assert {"QuranReader.tsx", "passageModel.ts", "client.ts"} <= names


def test_frontend_application_source_has_no_arabic_text() -> None:
    offenders = []
    for path in _application_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if ARABIC.search(line):
                offenders.append(f"{path.relative_to(FRONTEND_SRC)}:{number}")
    assert offenders == [], f"Arabic text found in frontend source: {offenders}"
