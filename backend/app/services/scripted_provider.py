"""Scripted recognition provider: DEVELOPMENT AND AUTOMATED TESTS ONLY (A7).

**This is not speech recognition.** It ignores what is said and replays a
prepared script of recognition *tokens*, one script step per audio chunk it
receives. The tokens then go through the normal A6 pipeline and the real A4
aligner and tracker, so every position still comes from alignment and the
tracker's uncertainty rules (D-006, D-027), never from the script directly.

Safeguards (plan §3.5, D-031):
- ``kind`` is ``SCRIPTED``; the API shows the fixed disclosure label
  "TEST MODE: scripted input, not speech recognition" with every session.
- The constructor refuses any environment other than ``development`` or
  ``test`` (on top of ``validate_recognition_settings`` and the startup check).
- It is never a fallback: it runs only when explicitly selected.

Scripts name canonical word IDs (``surah:ayah:word``) or Ayah ranges, never
Arabic text; token text is looked up read-only in the frozen, checksum-verified
corpus. Literal ``text`` tokens exist for tests of wrong or non-Quran words.
The provider does not receive the passage (A1 rule): a script that does not
match the session's passage simply aligns badly, as real recognition would.

Audio: each chunk is used only to measure its loudness (optional "advance on
voice" mode) and is never kept, logged or written anywhere.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml.data.quran_words import AyahWordSegmentation
from ml.tracking.contracts import (
    AudioChunk,
    ProviderCapabilities,
    ProviderHealth,
    ProviderInfo,
    ProviderUnavailableError,
    RecognitionResult,
    RecognitionTimings,
    Token,
)
from ml.tracking.vocabulary import (
    INVALID_AUDIO_CODES,
    PROCESSING_ERROR_CODES,
    ErrorCode,
    ProviderKind,
    RecognitionStatus,
    UnitType,
)

SCRIPTED_PROVIDER_ID = "scripted"
SCRIPTED_PROVIDER_VERSION = "a7-1"
ALLOWED_ENVIRONMENTS = frozenset({"development", "test"})
SCRIPTS_DIR = Path(__file__).resolve().parents[3] / "config" / "scripted"
_WORD_ID = r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$"
_AYAH_RANGE = r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}-[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$"


class ScriptedProviderRefusedError(RuntimeError):
    """The scripted provider was asked to run outside development or tests."""


class ScriptError(ValueError):
    """A script is malformed or names words that do not exist."""


# ---------------------------------------------------------------------------
# Script format
# ---------------------------------------------------------------------------


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ScriptStep(_Model):
    """What the provider "hears" in one chunk. Exactly one outcome per step."""

    say: tuple[str, ...] | None = None  # canonical word IDs, e.g. "1:2:1"
    text: tuple[str, ...] | None = None  # literal tokens (wrong / non-Quran words)
    silence: bool = False  # NO_SPEECH: a pause
    error: ErrorCode | None = None  # RecognitionStatus.ERROR with a processing code
    unusable: ErrorCode | None = None  # RecognitionStatus.INVALID_AUDIO
    unavailable: bool = False  # raises ProviderUnavailableError
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    delay_ms: int = Field(default=0, ge=0, le=10_000)

    @model_validator(mode="after")
    def _one_outcome(self) -> ScriptStep:
        outcomes = [
            self.say is not None,
            self.text is not None,
            self.silence,
            self.error is not None,
            self.unusable is not None,
            self.unavailable,
        ]
        if sum(outcomes) != 1:
            raise ValueError(
                "a step has exactly one of say, text, silence, error, unusable, unavailable"
            )
        if self.error is not None and self.error not in PROCESSING_ERROR_CODES:
            raise ValueError("error must be a processing error code")
        if self.unusable is not None and self.unusable not in INVALID_AUDIO_CODES:
            raise ValueError("unusable must be an invalid-audio error code")
        if self.say is not None:
            if not self.say or any(not _matches(_WORD_ID, w) for w in self.say):
                raise ValueError("say needs one or more word IDs (surah:ayah:word)")
        if self.text is not None and (not self.text or any(not t.strip() for t in self.text)):
            raise ValueError("text needs one or more non-empty tokens")
        return self


class ReciteMacro(_Model):
    """Shorthand: recite an Ayah range word by word, ``per_chunk`` words per step."""

    recite: str = Field(pattern=_AYAH_RANGE)
    per_chunk: int = Field(default=1, ge=1, le=20)
    pause_before_ayah: bool = True
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class Script(_Model):
    name: str = Field(min_length=1)
    description: str = ""
    steps: tuple[ReciteMacro | ScriptStep, ...] = Field(min_length=1)
    # "any": every chunk takes the next step. "voice": only chunks louder than the
    # threshold do (quiet chunks are NO_SPEECH), so a browser demo follows the speaker.
    advance_on: Literal["any", "voice"] = "any"
    voice_threshold_dbfs: float = Field(default=-45.0, le=0.0)
    token_timing: bool = True
    after_end: Literal["silence"] = "silence"


def _matches(pattern: str, value: str) -> bool:
    import re

    return re.match(pattern, value) is not None


@dataclass(frozen=True, slots=True)
class CompiledStep:
    kind: Literal["tokens", "silence", "error", "unusable", "unavailable"]
    texts: tuple[str, ...] = ()
    confidence: float | None = None
    delay_ms: int = 0
    error_code: ErrorCode | None = None


class WordIndex:
    """Read-only lookups over the frozen corpus: word ID -> display text, Ayah order."""

    def __init__(self, segmentations: Sequence[AyahWordSegmentation]) -> None:
        self._text: dict[str, str] = {}
        self._ayah_words: dict[tuple[int, int], tuple[str, ...]] = {}
        self._order: list[tuple[int, int]] = []
        for seg in segmentations:
            coord = (seg.surah_number, seg.ayah_number)
            self._order.append(coord)
            self._ayah_words[coord] = tuple(w.word_id for w in seg.words)
            for word in seg.words:
                self._text[word.word_id] = word.display_text
        self._rank = {coord: i for i, coord in enumerate(self._order)}

    def text(self, word_id: str) -> str:
        try:
            return self._text[word_id]
        except KeyError:
            raise ScriptError(f"word {word_id} does not exist") from None

    def ayahs(self, ayah_range: str) -> list[tuple[str, ...]]:
        start, end = ayah_range.split("-")
        a = tuple(map(int, start.split(":")))
        b = tuple(map(int, end.split(":")))
        if a not in self._rank or b not in self._rank:
            raise ScriptError(f"Ayah range {ayah_range} names an Ayah that does not exist")
        if self._rank[b] < self._rank[a]:
            raise ScriptError(f"Ayah range {ayah_range} ends before it starts")
        return [self._ayah_words[c] for c in self._order[self._rank[a] : self._rank[b] + 1]]


def compile_script(script: Script, words: WordIndex) -> tuple[CompiledStep, ...]:
    steps: list[CompiledStep] = []
    for step in script.steps:
        if isinstance(step, ReciteMacro):
            for ayah in words.ayahs(step.recite):
                if step.pause_before_ayah:
                    steps.append(CompiledStep("silence"))
                for i in range(0, len(ayah), step.per_chunk):
                    texts = tuple(words.text(w) for w in ayah[i : i + step.per_chunk])
                    steps.append(CompiledStep("tokens", texts, step.confidence))
            continue
        if step.say is not None:
            texts = tuple(words.text(w) for w in step.say)
            steps.append(CompiledStep("tokens", texts, step.confidence, step.delay_ms))
        elif step.text is not None:
            steps.append(CompiledStep("tokens", step.text, step.confidence, step.delay_ms))
        elif step.silence:
            steps.append(CompiledStep("silence", delay_ms=step.delay_ms))
        elif step.error is not None:
            steps.append(CompiledStep("error", delay_ms=step.delay_ms, error_code=step.error))
        elif step.unusable is not None:
            steps.append(CompiledStep("unusable", delay_ms=step.delay_ms, error_code=step.unusable))
        else:
            steps.append(CompiledStep("unavailable", delay_ms=step.delay_ms))
    return tuple(steps)


def load_script(name: str, directory: Path = SCRIPTS_DIR) -> Script:
    """Load a named script file (``config/scripted/<name>.json``)."""
    if not _matches(r"^[a-z0-9_]{1,64}$", name):
        raise ScriptError("script names are lower-case letters, digits and underscores")
    path = directory / f"{name}.json"
    if not path.is_file():
        raise ScriptError(f"script {name!r} not found")
    # Read-only config load; audio never touches the file system.
    return Script.model_validate(json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class _Stream:
    def __init__(self, session_id: UUID) -> None:
        self._session_id = session_id
        self.cursor = 0
        self.closed = False

    @property
    def session_id(self) -> UUID:
        return self._session_id


def chunk_dbfs(samples_le: bytes) -> float:
    """Loudness of a little-endian 16-bit chunk in dBFS (-inf for digital silence)."""
    values = np.frombuffer(samples_le, dtype="<i2").astype(np.float64)
    if values.size == 0:
        return -math.inf
    rms = math.sqrt(float(np.mean(values * values)))
    return -math.inf if rms == 0 else 20 * math.log10(rms / 32768.0)


class ScriptedProvider:
    """``RecognitionProvider`` that replays a script. DEVELOPMENT AND TESTS ONLY."""

    def __init__(self, script: Script, words: WordIndex, *, app_environment: str) -> None:
        environment = app_environment.strip().lower()
        if environment not in ALLOWED_ENVIRONMENTS:
            raise ScriptedProviderRefusedError(
                "The scripted provider is for development and automated tests only; "
                f"refused in {app_environment!r}"
            )
        self.script = script
        self.steps = compile_script(script, words)
        self._info = ProviderInfo(
            provider_id=SCRIPTED_PROVIDER_ID,
            version=SCRIPTED_PROVIDER_VERSION,
            kind=ProviderKind.SCRIPTED,
            capabilities=ProviderCapabilities(
                unit_type=UnitType.WORD,
                emits_tokens=True,
                emits_token_timing=script.token_timing,
                emits_confidence=True,
                emits_frame_posteriors=False,
            ),
        )
        self._streams: dict[int, _Stream] = {}
        self._lock = threading.Lock()

    # -- RecognitionProvider -----------------------------------------------------------

    @property
    def info(self) -> ProviderInfo:
        return self._info

    def load(self) -> None:
        """Nothing to load: there is no model."""

    def health(self) -> ProviderHealth:
        return ProviderHealth(ready=True)

    def open_stream(self, session_id: UUID) -> _Stream:
        stream = _Stream(session_id)
        with self._lock:
            self._streams[id(stream)] = stream
        return stream

    def close_stream(self, handle: _Stream) -> None:
        with self._lock:
            handle.closed = True
            self._streams.pop(id(handle), None)

    @property
    def open_stream_count(self) -> int:
        with self._lock:
            return len(self._streams)

    def process(self, handle: _Stream, chunk: AudioChunk) -> RecognitionResult:
        started = time.perf_counter()
        if handle.closed:
            raise ProviderUnavailableError("stream is closed")
        step = self._next_step(handle, chunk)
        if step.delay_ms:
            time.sleep(step.delay_ms / 1000)
        if step.kind == "unavailable":
            raise ProviderUnavailableError("scripted unavailability")
        timings = RecognitionTimings(inference_ms=(time.perf_counter() - started) * 1000)
        base = {
            "provider_id": self._info.provider_id,
            "provider_kind": self._info.kind,
            "provider_version": self._info.version,
            "sequence_number": chunk.sequence_number,
            "timings": timings,
        }
        if step.kind == "silence":
            return RecognitionResult(status=RecognitionStatus.NO_SPEECH, **base)
        if step.kind == "error":
            return RecognitionResult(
                status=RecognitionStatus.ERROR, error_code=step.error_code, **base
            )
        if step.kind == "unusable":
            return RecognitionResult(
                status=RecognitionStatus.INVALID_AUDIO, error_code=step.error_code, **base
            )
        return RecognitionResult(
            status=RecognitionStatus.OK, tokens=self._tokens(step, chunk), **base
        )

    # -- internals ----------------------------------------------------------------------

    def _next_step(self, handle: _Stream, chunk: AudioChunk) -> CompiledStep:
        if (
            self.script.advance_on == "voice"
            and chunk_dbfs(chunk.samples) < self.script.voice_threshold_dbfs
        ):
            return CompiledStep("silence")  # quiet chunk: the script waits
        if handle.cursor >= len(self.steps):
            return CompiledStep("silence")  # after_end
        step = self.steps[handle.cursor]
        handle.cursor += 1
        return step

    def _tokens(self, step: CompiledStep, chunk: AudioChunk) -> tuple[Token, ...]:
        count = len(step.texts)
        spans: list[tuple[int | None, int | None]] = [(None, None)] * count
        if self.script.token_timing:
            start = chunk.stream_start_ms
            width = chunk.duration_ms / count
            spans = [
                (
                    int(start + i * width),
                    max(int(start + (i + 1) * width), int(start + i * width) + 1),
                )
                for i in range(count)
            ]
        return tuple(
            Token(
                text=text,
                unit_type=UnitType.WORD,
                start_ms=span[0],
                end_ms=span[1],
                confidence=step.confidence,
            )
            for text, span in zip(step.texts, spans, strict=True)
        )
