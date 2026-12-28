"""Live Tajweed analysis for one recitation session, decoupled from word tracking.

The session service feeds each chunk's audio and frame posteriors, and the tracker's
confirmed position, into ``LiveTajweedAnalyzer.observe``. That call only copies into
bounded buffers and, when new words are confirmed and the worker is idle, hands one
analysis job to a single background thread. It never waits for analysis, so a slow
Tajweed step cannot delay highlighting. When the worker is busy the job is not queued:
the next confirmation covers the words (bounded work, no backlog).

An analysis job force-aligns the words confirmed since the last job against the frames
since the last analysed word, measures the rule sites in them (``ml.analysis.tajweed``)
and appends results. The last confirmed word is kept back until the next one is
confirmed, because a madd munfasil or a word-final qalqalah needs the following word.

Only providers that emit frame posteriors can feed this. In the live application that
needs G10, so with the scripted TEST MODE provider no analyzer is created at all.

Privacy: audio is held in memory, capped at ``max_buffer_s``, and dropped by ``close``.
Nothing is logged or written.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ml.analysis.forced_alignment import AlignmentError, force_align
from ml.analysis.tajweed import (
    AssessmentSettings,
    Measurement,
    MeasurementSettings,
    Rule,
    RuleSite,
    TajweedResult,
    TempoCalibration,
    assess,
    frame_energy_db,
    measure_sites,
    passage_rule_sites,
)
from ml.tracking.contracts import FramePosteriors

SAMPLE_RATE_HZ = 16_000
ASSESSED_RULES = (Rule.MADD_MUTTASIL, Rule.MADD_LAZIM, Rule.MADD_MUNFASIL, Rule.GHUNNAH)
NOT_ASSESSED_RULES = {
    "QALQALAH": "measured only; no validated decision rule",
    "NOON_SAKINAH_TANWEEN": "ikhfa, idgham, iqlab and izhar are not assessed",
    "MAKHARIJ_SIFAAT": "articulation points and letter qualities are not measured",
    "NASALITY": "ghunnah is checked by length only, not by nasal sound",
}


@dataclass(frozen=True, slots=True)
class LiveSettings:
    measurement: MeasurementSettings
    assessment: AssessmentSettings
    calibration_min: int
    max_buffer_s: float
    max_results: int


def rule_scope(assessment: AssessmentSettings) -> tuple[list[str], dict[str, str]]:
    """(rules assessed, rules not assessed with why) for these settings, for reports."""
    assessed = [Rule.MADD_MUTTASIL.value, Rule.MADD_LAZIM.value]
    not_assessed = dict(NOT_ASSESSED_RULES)
    if assessment.munfasil_counts is not None:
        assessed.append(Rule.MADD_MUNFASIL.value)
    else:
        not_assessed["MADD_MUNFASIL"] = "assessed only when a recitation style is chosen"
    if assessment.assess_ghunnah:
        assessed.append(Rule.GHUNNAH.value)
    else:
        not_assessed["GHUNNAH"] = "off in the MVP: 5.7% false alarms on expert recordings"
    return assessed, not_assessed


TAJWEED_GATE = "D-007"


class TajweedActivationRefusedError(RuntimeError):
    """Live Tajweed assessment was requested without a recorded D-007 approval."""


def check_tajweed_activation(approval: str | None) -> str:
    """Live Tajweed results need a recorded D-007 approval reference (``"D-007:<id>"``)."""
    if not approval or not approval.strip().startswith(f"{TAJWEED_GATE}:"):
        raise TajweedActivationRefusedError(
            "live Tajweed assessment stays off until D-007 validation is approved and "
            f"recorded; set TAJWEED_ASSESSMENT_APPROVAL='{TAJWEED_GATE}:<decision id>'"
        )
    return approval.strip()


def mvp_live_settings(*, munfasil_counts: float | None = None) -> LiveSettings:
    """The MVP rule set, from ``docs/TAJWEED_ASSESSMENT.md`` §5 (fixed before the study).

    Assessed: madd muttasil (4 counts) and madd lazim (6) as "not lengthened" checks;
    madd munfasil only when the learner's style is given. Ghunnah is not assessed in
    the MVP: its false-alarm rate on expert audio was 5.7%. Thresholds are not tuned.
    """
    return LiveSettings(
        measurement=MeasurementSettings(
            pause_floor_db=35.0, max_pause_frames=8, qalqalah_window_frames=8
        ),
        assessment=AssessmentSettings(
            muttasil_counts=4,
            lazim_counts=6,
            ghunnah_counts=2,
            munfasil_counts=munfasil_counts,
            assess_ghunnah=False,
        ),
        calibration_min=3,
        max_buffer_s=60.0,
        max_results=500,
    )


class LiveTajweedAnalyzer:
    def __init__(
        self,
        words: Sequence[tuple[str, int, str]],  # (word_id, passage position, display text)
        settings: LiveSettings,
        executor: ThreadPoolExecutor,
    ) -> None:
        self._words = list(words)
        self._by_position = {pos: k for k, (_, pos, _) in enumerate(self._words)}
        self._sites: dict[str, list[RuleSite]] = {}
        for site in passage_rule_sites([(w, t) for w, _, t in self._words]):
            self._sites.setdefault(site.word_id, []).append(site)
        self.settings = settings
        self._executor = executor
        self._lock = threading.Lock()
        self._audio = np.zeros(0, dtype=np.int16)
        self._log_probs: np.ndarray | None = None
        self._frame_shift_ms: float | None = None
        self._first_frame = 0  # absolute frame index of _log_probs[0]
        self._first_sample = 0  # absolute sample index of _audio[0]
        self._next_word = 0  # index into _words of the first word not yet analysed
        self._next_frame = 0  # absolute frame where that word's audio starts
        self._confirmed: int | None = None
        self._busy = False
        self._results: list[TajweedResult] = []
        # Measured before the reciter's counting speed was known: re-assessed once it is.
        self._waiting: list[Measurement] = []
        self.calibration = TempoCalibration(min_samples=settings.calibration_min)
        self.skipped_busy = 0
        self.alignment_failures = 0
        self.closed = False

    # -- called by the session service (never blocks on analysis) ------------------------

    def observe(
        self, samples_le: bytes, posteriors: FramePosteriors | None, confirmed: int | None
    ) -> None:
        with self._lock:
            if self.closed:
                return
            self._append(np.frombuffer(samples_le, dtype="<i2"), posteriors)
            if confirmed is not None and (self._confirmed is None or confirmed > self._confirmed):
                self._confirmed = confirmed
            job = self._take_job()
        if job is not None:
            try:
                self._executor.submit(self._run, *job)
            except RuntimeError:  # executor shut down: no analysis, never an error for tracking
                with self._lock:
                    self._busy = False

    def results(self) -> list[TajweedResult]:
        with self._lock:
            return list(self._results)

    def close(self) -> None:
        with self._lock:
            self.closed = True
            self._audio = np.zeros(0, dtype=np.int16)
            self._log_probs = None

    # -- internals -----------------------------------------------------------------------

    def _append(self, samples: np.ndarray, posteriors: FramePosteriors | None) -> None:
        self._audio = np.concatenate([self._audio, samples])
        if posteriors is not None:
            if self._frame_shift_ms is None:
                self._frame_shift_ms = float(posteriors.frame_shift_ms)
                self._first_frame = int(round(posteriors.start_ms / self._frame_shift_ms))
            rows = np.asarray(posteriors.log_probs)
            start = int(round(posteriors.start_ms / self._frame_shift_ms))
            have = self._first_frame + (0 if self._log_probs is None else len(self._log_probs))
            if start > have and self._log_probs is not None:  # a gap: pad with blank-only frames
                pad = np.full((start - have, rows.shape[1]), -1e4)
                pad[:, 0] = 0.0
                rows = np.vstack([pad, rows])
            self._log_probs = (
                rows if self._log_probs is None else np.vstack([self._log_probs, rows])
            )
        self._trim()

    def _trim(self) -> None:
        limit = int(self.settings.max_buffer_s * SAMPLE_RATE_HZ)
        if self._audio.size > limit:
            drop = self._audio.size - limit
            self._audio = self._audio[drop:]
            self._first_sample += drop
        if self._log_probs is not None and self._frame_shift_ms:
            frame_limit = int(self.settings.max_buffer_s * 1000 / self._frame_shift_ms)
            if len(self._log_probs) > frame_limit:
                drop = len(self._log_probs) - frame_limit
                self._log_probs = self._log_probs[drop:]
                self._first_frame += drop
        if self._next_frame < self._first_frame:  # old words fell out of the buffer
            self._next_frame = self._first_frame

    def _take_job(self) -> tuple[list[tuple[str, int, str]], np.ndarray, np.ndarray, int] | None:
        if self._busy:
            self.skipped_busy += 1
            return None
        if self._confirmed is None or self._log_probs is None or self._frame_shift_ms is None:
            return None
        last = self._by_position.get(self._confirmed)
        if last is None or last <= self._next_word:
            return None  # keep the last confirmed word back for cross-word rules
        words = self._words[self._next_word : last + 1]
        start = self._next_frame - self._first_frame
        log_probs = self._log_probs[start:]
        sample0 = int(self._next_frame * self._frame_shift_ms * SAMPLE_RATE_HZ / 1000)
        audio = self._audio[max(0, sample0 - self._first_sample) :]
        self._busy = True
        return words, log_probs.copy(), audio.astype(np.float32) / 32768.0, self._next_frame

    def _run(self, *job) -> None:
        try:
            self._analyse(*job)
        except Exception:  # analysis must never break tracking; counted, not logged with data
            with self._lock:
                self.alignment_failures += 1
        finally:
            with self._lock:
                self._busy = False

    def _analyse(
        self,
        words: list[tuple[str, int, str]],
        log_probs: np.ndarray,
        audio: np.ndarray,
        frame0: int,
    ) -> None:
        shift = self._frame_shift_ms or 20.0
        try:
            alignment = force_align(log_probs, words, frame_shift_ms=shift)
        except AlignmentError:
            with self._lock:
                self.alignment_failures += 1
            return
        energy = frame_energy_db(audio, frame_ms=shift)
        if energy.size < alignment.frames:
            energy = np.pad(energy, (0, alignment.frames - energy.size), constant_values=-200.0)
        analysed = words[:-1]  # the last word waits for its successor
        sites = [s for w, _, _ in analysed for s in self._sites.get(w, [])]
        measurements = measure_sites(sites, alignment, energy, self.settings.measurement)
        with self._lock:
            if self.closed:
                return
            self.calibration.add(measurements)
            if self.calibration.ready and self._waiting:
                # replace the earlier UNCERTAIN results of these sites with real assessments
                waiting = {(m.site.word_id, m.site.rule) for m in self._waiting}
                self._results = [r for r in self._results if (r.word_id, r.rule) not in waiting]
                measurements = [*self._waiting, *measurements]
                self._waiting = []
            elif not self.calibration.ready:
                self._waiting.extend(
                    m for m in measurements if m.usable and m.site.rule is not Rule.MADD_NATURAL
                )
            new = assess(measurements, self.calibration, self.settings.assessment)
            self._results.extend(new)
            del self._results[: max(0, len(self._results) - self.settings.max_results)]
            boundary = alignment.words[len(analysed) - 1].segment_last + 1 if analysed else 0
            self._next_word += len(analysed)
            self._next_frame = frame0 + boundary
