"""Software tests for the Tajweed length prototype. Synthetic timing only: no audio, no accuracy."""

from __future__ import annotations

import numpy as np
import pytest

from ml.acoustic.letter_units import word_unit_ids
from ml.analysis.forced_alignment import ForcedAlignment, LetterSpan, WordSpan
from ml.analysis.tajweed import (
    AssessmentSettings,
    MeasurementSettings,
    Outcome,
    Rule,
    RuleSite,
    TempoCalibration,
    assess,
    find_rule_sites,
    frame_energy_db,
    measure_sites,
    passage_rule_sites,
)
from ml.tests.tracking_script import passage

MEAS = MeasurementSettings(pause_floor_db=35.0, max_pause_frames=8, qalqalah_window_frames=8)
SETTINGS = AssessmentSettings(
    muttasil_counts=4, lazim_counts=6, ghunnah_counts=2, munfasil_counts=None, assess_ghunnah=True
)


@pytest.fixture(scope="module")
def juz30():
    p = passage(78, 1, 114, 6)
    return {w.word_id: w.display_text for w in p.words}, p


def _sites(juz30, word_id: str, next_id: str | None = None) -> set[tuple[Rule, int]]:
    texts, _ = juz30
    return {
        (s.rule, s.letter_index)
        for s in find_rule_sites(word_id, texts[word_id], texts[next_id] if next_id else None)
    }


# -- rule sites from canonical text --------------------------------------------------------


def test_muttasil_lazim_ghunnah_qalqalah_sites(juz30) -> None:
    assert (Rule.MADD_MUTTASIL, 1) in _sites(juz30, "78:14:4")  # مَآءًۭ
    assert (Rule.MADD_LAZIM, 3) in _sites(juz30, "79:34:3")  # ٱلطَّآمَّةُ
    assert (Rule.GHUNNAH, 2) in _sites(juz30, "78:21:2")  # جَهَنَّمَ
    assert (Rule.QALQALAH, 1) in _sites(juz30, "78:6:2")  # نَجْعَلِ


def test_munfasil_needs_a_hamza_at_the_next_word(juz30) -> None:
    assert (Rule.MADD_MUNFASIL, 2) in _sites(juz30, "78:40:1", "78:40:2")  # إِنَّآ أَنذَرْنَـٰكُمْ
    assert not any(r is Rule.MADD_MUNFASIL for r, _ in _sites(juz30, "78:40:1"))


def test_cross_ayah_rules_are_not_used(juz30) -> None:
    texts, p = juz30
    sites = passage_rule_sites([(w.word_id, w.display_text) for w in p.words])
    assert not any(s.word_id == "79:15:4" and s.rule is Rule.MADD_MUNFASIL for s in sites)


def test_maddah_on_a_dagger_alif_is_not_timed(juz30) -> None:
    assert {r for r, _ in _sites(juz30, "89:18:2")} == {Rule.MADD_NATURAL}  # the waw only


def test_fatiha_lazim_site_and_text_unchanged() -> None:
    p = passage(1, 1, 1, 7)
    before = [w.display_text for w in p.words]
    sites = passage_rule_sites([(w.word_id, w.display_text) for w in p.words])
    assert [w.display_text for w in p.words] == before
    assert any(s.word_id == "1:7:9" and s.rule is Rule.MADD_LAZIM for s in sites)


def test_letter_index_is_within_the_word_units(juz30) -> None:
    texts, p = juz30
    for s in passage_rule_sites([(w.word_id, w.display_text) for w in p.words]):
        assert 0 <= s.letter_index < len(word_unit_ids(texts[s.word_id]))


# -- measurement ---------------------------------------------------------------------------


def _alignment(onsets: dict[str, list[int]], frames: int) -> ForcedAlignment:
    words = []
    for k, (wid, frs) in enumerate(onsets.items()):
        letters = tuple(LetterSpan(5, f, f) for f in frs)
        words.append(WordSpan(wid, k, frs[0], frs[-1], frs[0], frs[-1], letters))
    return ForcedAlignment(tuple(words), 0.0, frames, 20.0)


def test_interval_and_pause_detection() -> None:
    site = RuleSite("w1", Rule.MADD_MUTTASIL, 0)
    energy = np.full(100, -10.0)
    (m,) = measure_sites([site], _alignment({"w1": [10, 30]}, 100), energy, MEAS)
    assert m.usable and m.interval_ms == 400
    energy[15:25] = -80.0  # 10 silent frames: a pause
    (m,) = measure_sites([site], _alignment({"w1": [10, 30]}, 100), energy, MEAS)
    assert not m.usable and "pause" in m.reason


def test_crossing_site_needs_the_next_word() -> None:
    site = RuleSite("w1", Rule.MADD_MUNFASIL, 1, crosses_word=True)
    energy = np.full(100, -10.0)
    (m,) = measure_sites([site], _alignment({"w1": [5, 10]}, 100), energy, MEAS)
    assert not m.usable
    (m,) = measure_sites([site], _alignment({"w1": [5, 10], "w2": [30, 40]}, 100), energy, MEAS)
    assert m.usable and m.interval_ms == 400


def test_word_missing_from_audio_is_unusable() -> None:
    (m,) = measure_sites(
        [RuleSite("absent", Rule.GHUNNAH, 0)], _alignment({"w1": [1, 2]}, 10), np.zeros(10), MEAS
    )
    assert not m.usable


def test_qalqalah_rebound() -> None:
    energy = np.full(50, -10.0)
    energy[11:13] = -30.0
    energy[13] = -12.0
    (m,) = measure_sites(
        [RuleSite("w1", Rule.QALQALAH, 0)], _alignment({"w1": [10, 20]}, 50), energy, MEAS
    )
    assert m.usable and m.rebound_db == pytest.approx(20.0)


def test_frame_energy() -> None:
    e = frame_energy_db(np.full(16000, 0.5), frame_ms=20)
    assert e.shape == (50,) and np.allclose(e, 20 * np.log10(0.5))


# -- assessment ----------------------------------------------------------------------------


def _calibrated(natural_ms: float, n: int = 3) -> TempoCalibration:
    cal = TempoCalibration(min_samples=3)
    cal.intervals_ms.extend([natural_ms] * n)
    return cal


def _meas(rule: Rule, interval_ms: float | None, usable: bool = True):
    from ml.analysis.tajweed import Measurement

    return Measurement(RuleSite("w", rule, 0), interval_ms, None, usable, "test")


def test_uncalibrated_is_uncertain_never_an_issue() -> None:
    (r,) = assess([_meas(Rule.MADD_MUTTASIL, 200)], _calibrated(200, n=2), SETTINGS)
    assert r.outcome is Outcome.UNCERTAIN


def test_short_madd_is_a_possible_issue_and_long_is_not() -> None:
    cal = _calibrated(400)  # 200 ms per count
    short, ok = assess(
        [_meas(Rule.MADD_MUTTASIL, 500), _meas(Rule.MADD_MUTTASIL, 800)], cal, SETTINGS
    )
    assert short.outcome is Outcome.POSSIBLE_ISSUE and short.measured_counts == 2.5
    assert ok.outcome is Outcome.NO_ISSUE_DETECTED
    assert "only whether it was lengthened" in ok.evidence  # caveat kept
    assert "correct" not in ok.evidence.lower()  # never phrased as "correct Tajweed"
    assert "counts" in short.evidence and "not validated" in short.evidence


def test_lazim_boundary_is_the_midpoint() -> None:
    cal = _calibrated(400)
    below, above = assess(
        [_meas(Rule.MADD_LAZIM, 790), _meas(Rule.MADD_LAZIM, 810)], cal, SETTINGS
    )  # boundary (2 + 6) / 2 = 4 counts = 800 ms
    assert below.outcome is Outcome.POSSIBLE_ISSUE and above.outcome is Outcome.NO_ISSUE_DETECTED


def test_munfasil_without_a_style_and_qalqalah_are_not_assessed() -> None:
    cal = _calibrated(400)
    mun, qal = assess([_meas(Rule.MADD_MUNFASIL, 300), _meas(Rule.QALQALAH, None)], cal, SETTINGS)
    assert mun.outcome is Outcome.NOT_ASSESSED and qal.outcome is Outcome.NOT_ASSESSED


def test_unusable_measurement_is_uncertain() -> None:
    (r,) = assess([_meas(Rule.GHUNNAH, None, usable=False)], _calibrated(400), SETTINGS)
    assert r.outcome is Outcome.UNCERTAIN


def test_natural_madds_are_calibration_not_results() -> None:
    assert assess([_meas(Rule.MADD_NATURAL, 400)], _calibrated(400), SETTINGS) == []


def test_results_are_never_marked_validated() -> None:
    cal = _calibrated(400)
    results = assess(
        [_meas(r, 600) for r in (Rule.MADD_MUTTASIL, Rule.MADD_LAZIM, Rule.GHUNNAH)], cal, SETTINGS
    )
    assert results and all(r.validated is False for r in results)


def test_calibration_learns_only_from_usable_natural_madds() -> None:
    cal = TempoCalibration(min_samples=2)
    cal.add(
        [
            _meas(Rule.MADD_NATURAL, 400),
            _meas(Rule.MADD_NATURAL, None, False),
            _meas(Rule.MADD_MUTTASIL, 900),
        ]
    )
    assert cal.intervals_ms == [400] and not cal.ready
