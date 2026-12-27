"""Recitation analysis prototypes (``ml/analysis``): synthetic posteriors only.

Frames are built from each word's own S1 letter units, so no Arabic text is typed here and no
model or audio is involved. These tests check the logic, not any real-world accuracy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.acoustic.letter_units import LETTERS_V1, word_unit_ids
from ml.analysis.forced_alignment import AlignmentError, force_align
from ml.analysis.lag import lag_summary
from ml.analysis.mistakes import (
    NEVER_EMITTED,
    AnalysisError,
    Category,
    Evidence,
    LetterEvidenceSettings,
    ValidationRecord,
    capabilities,
    from_letter_evidence,
    from_tracker_events,
    greedy_reading,
    letter_edits,
)
from ml.analysis.reference_comparison import (
    ComparisonSettings,
    ReferenceRecitation,
    ReferenceRefused,
    ReferenceRegistry,
    compare,
    posteriorgram_distance,
)
from ml.tests.tracking_script import passage

V = LETTERS_V1.size
FATIHA = passage(1, 1, 1, 7)
WORDS = [(w.word_id, w.passage_word_index, w.display_text) for w in FATIHA.words]
TEXTS = {w.word_id: w.display_text for w in FATIHA.words}
SETTINGS = LetterEvidenceSettings(
    max_letter_margin=1.0, min_weak_fraction=0.2, substitution_fraction=0.6, min_segment_frames=2
)


def row(unit: int, peak: float = 0.9) -> np.ndarray:
    r = np.full(V, math.log((1 - peak) / (V - 1)))
    r[unit] = math.log(peak)
    return r


def frames(words_units, *, hold: int = 2, blank_gap: int = 1, word_gap: int = 2) -> np.ndarray:
    out = [row(LETTERS_V1.blank_index) for _ in range(word_gap)]
    for units in words_units:
        for u in units:
            out += [row(u)] * hold + [row(LETTERS_V1.blank_index)] * blank_gap
        out += [row(LETTERS_V1.separator_index)] + [row(LETTERS_V1.blank_index)] * word_gap
    return np.vstack(out)


def units_of(i: int) -> list[int]:
    return list(word_unit_ids(WORDS[i][2]))


def other_letter(u: int) -> int:
    return 2 + ((u - 2 + 5) % (V - 2))


# -- forced alignment ------------------------------------------------------------------------


def test_forced_alignment_orders_words_and_letters():
    lp = frames([units_of(0), units_of(1), units_of(2)])
    fa = force_align(lp, WORDS[:3], frame_shift_ms=20.0)
    assert [w.word_id for w in fa.words] == ["1:1:1", "1:1:2", "1:1:3"]
    for w, i in zip(fa.words, range(3), strict=True):
        assert [letter.unit_id for letter in w.letters] == units_of(i)
        assert w.segment_first <= w.first_frame <= w.last_frame <= w.segment_last
    assert fa.words[0].segment_first == 0 and fa.words[-1].segment_last == len(lp) - 1
    for a, b in zip(fa.words, fa.words[1:], strict=False):
        assert a.segment_last + 1 == b.segment_first  # segments tile the frames
    start, end = fa.word_ms(fa.words[0])
    assert 0 < start < end


def test_repeated_letter_needs_a_blank_and_is_kept_twice():
    doubled = [
        i
        for i in range(len(WORDS))
        if any(a == b for a, b in zip(units_of(i), units_of(i)[1:], strict=False))
    ]
    assert doubled, "Al-Fatiha has a word with a doubled letter unit"
    i = doubled[0]
    fa = force_align(frames([units_of(i)]), [WORDS[i]], frame_shift_ms=20.0)
    assert [letter.unit_id for letter in fa.words[0].letters] == units_of(i)


def test_forced_alignment_refuses_bad_inputs():
    with pytest.raises(AlignmentError, match="cannot hold"):
        force_align(frames([units_of(0)])[:2], WORDS[:1], frame_shift_ms=20.0)
    with pytest.raises(AlignmentError, match="T x"):
        force_align(np.zeros((10, 3)), WORDS[:1], frame_shift_ms=20.0)
    with pytest.raises(AlignmentError, match="no words"):
        force_align(frames([units_of(0)]), [], frame_shift_ms=20.0)


# -- mistakes: tracker events --------------------------------------------------------------------


POS = {w.passage_word_index: (w.word_id, w.display_text) for w in FATIHA.words}


def test_tracker_events_become_labelled_observations():
    obs = from_tracker_events(
        [
            {"event": "SKIP_DETECTED", "positions": [3], "word_ids": [POS[3][0]]},
            {"event": "LOW_MATCH_WORD", "positions": [5], "word_ids": [POS[5][0]]},
            {
                "event": "RESTART",
                "positions": [2],
                "word_ids": [POS[2][0]],
                "from_position": 6,
                "from_word_id": POS[6][0],
            },
        ],
        POS,
    )
    assert [(o.category, o.evidence) for o in obs] == [
        (Category.WORD_OMISSION, Evidence.POSSIBLE),
        (Category.WORD_SUBSTITUTION, Evidence.POSSIBLE),
        (Category.WORD_REPETITION, Evidence.INFORMATION),
    ]
    assert obs[0].expected_text == POS[3][1] and obs[0].score is None and not obs[0].calibrated
    assert all(o.source == "tracker-event" for o in obs)


def test_tracker_event_with_wrong_word_id_is_refused():
    with pytest.raises(AnalysisError, match="not at position"):
        from_tracker_events(
            [{"event": "SKIP_DETECTED", "positions": [3], "word_ids": ["1:9:9"]}], POS
        )


# -- mistakes: letter evidence -------------------------------------------------------------------


def _analyse(user_units, **kw):
    lp = frames(user_units)
    fa = force_align(lp, WORDS[: len(user_units)], frame_shift_ms=20.0)
    return from_letter_evidence(lp, fa, TEXTS, settings=SETTINGS, **kw)


def test_correct_reading_gives_no_observation():
    assert _analyse([units_of(0), units_of(1)]) == []


def test_one_changed_letter_is_a_possible_letter_difference():
    changed = units_of(1)
    original = changed[1]
    changed[1] = other_letter(original)
    obs = _analyse([units_of(0), changed])
    assert len(obs) == 1
    o = obs[0]
    assert o.word_id == "1:1:2" and o.category is Category.LETTER_DIFFERENCE
    assert o.evidence is Evidence.POSSIBLE and not o.calibrated and "Not confirmed" in o.feedback
    assert o.expected_text == TEXTS["1:1:2"]  # canonical text, unchanged
    assert [(d.op, d.expected, d.recognised) for d in o.letters] == [
        ("substitute", LETTERS_V1.units[original], LETTERS_V1.units[changed[1]])
    ]
    assert o.score is not None and o.score > 0


def test_mostly_different_word_is_a_possible_substitution():
    obs = _analyse([units_of(0), [other_letter(u) for u in units_of(1)]])
    assert [o.category for o in obs] == [Category.WORD_SUBSTITUTION]


def test_weak_but_matching_letters_are_not_a_mistake():
    lp = frames([units_of(0)])
    weak = np.log(np.full(V, 0.4 / (V - 1)))
    for i, r in enumerate(lp):  # same argmax everywhere, but low confidence
        unit = int(np.argmax(r))
        lp[i] = weak
        lp[i, unit] = math.log(0.6)
    fa = force_align(lp, WORDS[:1], frame_shift_ms=20.0)
    assert from_letter_evidence(lp, fa, TEXTS, settings=SETTINGS) == []


def test_confirmed_level_needs_a_validation_record():
    changed = units_of(1)
    changed[0] = other_letter(changed[0])
    record = ValidationRecord("a" * 64, 0.9, "approval-x")
    assert (
        _analyse([units_of(0), changed], validation=record)[0].evidence
        is Evidence.CONFIRMED_TEXT_ERROR
    )
    with pytest.raises(AnalysisError):
        ValidationRecord("short", 0.9, "x")


def test_pronunciation_and_tajweed_are_never_emitted():
    obs = _analyse([[other_letter(u) for u in units_of(0)], units_of(1)])
    assert obs and not {o.category for o in obs} & NEVER_EMITTED
    caps = capabilities()
    assert caps[Category.POSSIBLE_TAJWEED].startswith("not implemented")
    assert caps[Category.PRONUNCIATION_DIFFERENCE].startswith("not implemented")


def test_settings_have_no_defaults_and_are_checked():
    with pytest.raises(TypeError):
        LetterEvidenceSettings()  # type: ignore[call-arg]
    with pytest.raises(AnalysisError):
        LetterEvidenceSettings(1.0, 0.0, 0.5, 2)


def test_greedy_reading_and_edits():
    a, b = 5, 7
    lp = np.vstack([row(a), row(a), row(LETTERS_V1.blank_index), row(a), row(b), row(1)])
    assert greedy_reading(lp) == (a, a, b)
    assert letter_edits([a, b], [a]) == [("omit", b, None)]
    assert letter_edits([a], [a, b]) == [("insert", None, b)]


# -- reference comparison --------------------------------------------------------------------------


REF = ReferenceRecitation(
    "synthetic-ref", "Synthetic reference", "synthetic", "r0", "SYNTHETIC", "test-only"
)
CMP = ComparisonSettings(max_phonetic_distance=1.0, max_timing_ratio=1.8)


def test_registry_starts_empty_and_needs_approval():
    reg = ReferenceRegistry()
    assert reg.available() == ()
    with pytest.raises(ReferenceRefused, match="not an approved"):
        reg.get("any-qari")
    with pytest.raises(ReferenceRefused, match="recorded approval"):
        ReferenceRecitation("q", "Q", "d", "r", "UNKNOWN", " ")
    reg.register(REF)
    assert reg.get("synthetic-ref") is REF


def _aligned(units, **kw):
    lp = frames(units, **kw)
    return lp, force_align(lp, WORDS[: len(units)], frame_shift_ms=20.0)


def test_same_reading_at_a_different_pace_is_not_a_difference():
    words = [units_of(0), units_of(1), units_of(2)]
    user = _aligned(words, hold=4, blank_gap=2)  # twice as slow everywhere
    ref = _aligned(words, hold=2, blank_gap=1)
    results = compare(REF, *user, *ref, settings=CMP)
    assert all(r.feedback is None for r in results)
    assert all(abs(r.timing_ratio - 1) < 0.2 for r in results)


def test_held_word_and_different_letters_are_possible_differences():
    words = [units_of(0), units_of(1), units_of(2)]
    ref = _aligned(words)
    user_words = [units_of(0), [other_letter(u) for u in units_of(1)], units_of(2)]
    lp = frames(user_words)
    user_fa = force_align(lp, WORDS[:3], frame_shift_ms=20.0)
    results = compare(REF, lp, user_fa, *ref, settings=CMP)
    assert [r.possible_pronunciation_difference for r in results] == [False, True, False]
    assert "Not a Tajweed ruling" in results[1].feedback

    held = np.vstack([frames([units_of(0)]), frames([units_of(1)], hold=8), frames([units_of(2)])])
    held_fa = force_align(held, WORDS[:3], frame_shift_ms=20.0)
    timing = compare(REF, held, held_fa, *ref, settings=CMP)
    assert timing[1].possible_timing_difference and timing[1].timing_ratio > 1.8
    assert "longer" in timing[1].feedback


def test_comparison_refuses_mismatched_words_and_unapproved_reference():
    ref = _aligned([units_of(0), units_of(1)])
    other = _aligned([units_of(0)])
    with pytest.raises(ReferenceRefused, match="same passage words"):
        compare(REF, *other, *ref, settings=CMP)
    with pytest.raises(ReferenceRefused, match="approved ReferenceRecitation"):
        compare("q", *ref, *ref, settings=CMP)  # type: ignore[arg-type]
    with pytest.raises(ReferenceRefused):
        posteriorgram_distance(np.zeros((2, 3)), np.zeros((2, 4)))


# -- lag -------------------------------------------------------------------------------------------


def test_lag_summary_counts_deficits_and_first_confirmation():
    rows = [
        {
            "test": "T1",
            "mode": "surah",
            "expected": "POSITION_AVAILABLE",
            "start_position": 10,
            "end_position": 12,
            "audio_s": 2.0,
            "timeline": [
                [500, "UNCERTAIN", None, None],
                [1000, "POSITION_AVAILABLE", 11, 11],
                [1500, "WAITING", None, 11],
                [2000, "WAITING", None, 11],
            ],
        },
        {
            "test": "T1",
            "mode": "surah",
            "expected": "POSITION_AVAILABLE",
            "start_position": 0,
            "end_position": 0,
            "audio_s": 1.0,
            "timeline": [[500, "OFF_PASSAGE", None, None]],
        },
        {
            "test": "T1",
            "mode": "surah",
            "expected": "UNCERTAIN_IDENTICAL_AYAH",
            "start_position": 0,
            "end_position": 1,
            "audio_s": 1.0,
            "timeline": [[500, "UNCERTAIN", None, None]],
        },
        {"test": "T3", "clip_id": "x", "timeline": []},
    ]
    s = lag_summary(rows)
    assert s["clips"] == 2 and s["never_confirmed"] == 1
    assert s["end_deficit_words"] == {"1": 1, "none": 1}
    assert s["end_deficit_by_clip_words"] == {"1": {"none": 1}, "3": {"1": 1}}
    assert s["first_confirmation_word_in_clip"] == {1: 1}
    assert s["ms_last_advance_to_clip_end_median"] == 1000.0
    assert s["clips_with_any_off_passage_chunk"] == 1
    with pytest.raises(ValueError):
        lag_summary([])
