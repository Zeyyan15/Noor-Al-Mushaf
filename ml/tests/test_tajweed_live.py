"""Software tests for live Tajweed analysis. Synthetic posteriors only: no audio, no accuracy."""

from __future__ import annotations

import numpy as np
import pytest

from ml.acoustic.letter_units import LETTERS_V1, word_unit_ids
from ml.analysis.tajweed import (
    AssessmentSettings,
    MeasurementSettings,
    Outcome,
    Rule,
    find_rule_sites,
)
from ml.analysis.tajweed_live import LiveSettings, LiveTajweedAnalyzer
from ml.tests.posterior_script import FRAME_SHIFT_MS, frame_row
from ml.tests.tracking_script import passage
from ml.tracking.contracts import FramePosteriors

SETTINGS = LiveSettings(
    measurement=MeasurementSettings(
        pause_floor_db=35.0, max_pause_frames=8, qalqalah_window_frames=8
    ),
    assessment=AssessmentSettings(
        muttasil_counts=4,
        lazim_counts=6,
        ghunnah_counts=2,
        munfasil_counts=None,
        assess_ghunnah=True,
    ),
    calibration_min=3,
    max_buffer_s=60.0,
    max_results=100,
)
BLANK = LETTERS_V1.blank_index


class SyncExecutor:
    """Runs jobs at once, so tests see results without threads."""

    def submit(self, fn, *args):
        fn(*args)


class StuckExecutor:
    """Accepts a job and never runs it: the analyzer stays busy."""

    def __init__(self) -> None:
        self.jobs = 0

    def submit(self, fn, *args):
        self.jobs += 1


@pytest.fixture(scope="module")
def words():
    return [(w.word_id, w.passage_word_index, w.display_text) for w in passage(78, 1, 78, 5).words]


def _rows(text: str, word_id: str, hold_frames: dict[Rule, int]) -> list[np.ndarray]:
    """Each letter one frame then a blank; an extra hold after letters of ``hold_frames`` rules."""
    holds = {
        s.letter_index: hold_frames.get(s.rule, 0) for s in find_rule_sites(word_id, text, None)
    }
    rows: list[np.ndarray] = []
    for k, unit in enumerate(word_unit_ids(text)):
        rows.append(frame_row(unit, LETTERS_V1, 0.9))
        rows.extend(frame_row(BLANK, LETTERS_V1, 0.9) for _ in range(1 + holds.get(k, 0)))
    rows.append(frame_row(BLANK, LETTERS_V1, 0.9))
    return rows


def _feed(analyzer, words, hold: dict[Rule, int], confirm_each: bool = True) -> None:
    start = 0
    for wid, pos, text in words:
        rows = _rows(text, wid, hold)
        posteriors = FramePosteriors(
            unit_inventory_id=LETTERS_V1.inventory_id,
            unit_inventory=LETTERS_V1.units,
            blank_index=BLANK,
            frame_shift_ms=FRAME_SHIFT_MS,
            start_ms=int(start * FRAME_SHIFT_MS),
            log_probs=np.vstack(rows).astype(np.float32),
        )
        audio = np.full(len(rows) * 320, 3000, dtype="<i2").tobytes()  # steady, no pause
        analyzer.observe(audio, posteriors, pos if confirm_each else None)
        start += len(rows)


def _muttasil(analyzer) -> list:
    return [r for r in analyzer.results() if r.rule is Rule.MADD_MUTTASIL]


def test_short_muttasil_is_a_possible_issue(words) -> None:
    analyzer = LiveTajweedAnalyzer(words, SETTINGS, SyncExecutor())
    _feed(analyzer, words, hold={})  # muttasil as long as a natural madd: 2 counts
    (r,) = _muttasil(analyzer)
    assert r.outcome is Outcome.POSSIBLE_ISSUE and r.word_id == "78:1:6"


def test_held_muttasil_is_no_issue_detected(words) -> None:
    analyzer = LiveTajweedAnalyzer(words, SETTINGS, SyncExecutor())
    _feed(analyzer, words, hold={Rule.MADD_MUTTASIL: 4})  # 6 frames against 2 natural
    (r,) = _muttasil(analyzer)
    assert r.outcome is Outcome.NO_ISSUE_DETECTED and r.measured_counts == pytest.approx(6.0)


def test_nothing_is_analysed_without_confirmed_words(words) -> None:
    analyzer = LiveTajweedAnalyzer(words, SETTINGS, SyncExecutor())
    _feed(analyzer, words, hold={}, confirm_each=False)
    assert analyzer.results() == []


def test_last_confirmed_word_waits_for_its_successor(words) -> None:
    analyzer = LiveTajweedAnalyzer(words[:8], SETTINGS, SyncExecutor())  # up to 78:2:2 ghunnah
    _feed(analyzer, words[:8], hold={})
    assert not any(r.word_id == "78:2:2" for r in analyzer.results())


def test_busy_worker_skips_instead_of_queueing(words) -> None:
    stuck = StuckExecutor()
    analyzer = LiveTajweedAnalyzer(words, SETTINGS, stuck)
    _feed(analyzer, words, hold={})
    assert stuck.jobs == 1  # one job in flight, never a backlog
    assert analyzer.skipped_busy > 0


def test_close_drops_audio_and_ignores_later_chunks(words) -> None:
    analyzer = LiveTajweedAnalyzer(words, SETTINGS, SyncExecutor())
    _feed(analyzer, words[:3], hold={})
    analyzer.close()
    assert analyzer._audio.size == 0 and analyzer._log_probs is None
    _feed(analyzer, words[3:], hold={})
    assert analyzer._audio.size == 0


def test_buffer_is_bounded(words) -> None:
    small = LiveSettings(
        SETTINGS.measurement, SETTINGS.assessment, 3, max_buffer_s=0.5, max_results=100
    )
    analyzer = LiveTajweedAnalyzer(words, small, StuckExecutor())
    _feed(analyzer, words, hold={}, confirm_each=False)
    assert analyzer._audio.size <= 8000
    assert len(analyzer._log_probs) <= 25


def test_results_are_tied_to_passage_word_ids_and_unvalidated(words) -> None:
    analyzer = LiveTajweedAnalyzer(words, SETTINGS, SyncExecutor())
    _feed(analyzer, words, hold={Rule.MADD_MUTTASIL: 4, Rule.GHUNNAH: 2})
    ids = {w for w, _, _ in words}
    assert analyzer.results()
    assert all(r.word_id in ids and r.validated is False for r in analyzer.results())
