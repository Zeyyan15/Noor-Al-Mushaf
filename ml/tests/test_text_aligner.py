"""A4: text-token aligner (``ml/tracking/text_aligner.py``) on scripted token streams.

No audio or recognition model is used: tokens are chosen by each test.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from ml.data.quran_passages import AssembledPassage
from ml.tests.tracking_script import ayah_positions, passage, result
from ml.tracking.contracts import (
    AlignmentAnchor,
    AlignmentHypotheses,
    ContractViolation,
    PassageAligner,
    ProviderCapabilities,
    RecognitionResult,
    RecognitionTimings,
    check_hypotheses_within_passage,
)
from ml.tracking.text_aligner import AlignerConfig, TextAlignmentSession, TextTokenAligner
from ml.tracking.vocabulary import (
    AudioActivity,
    ErrorCode,
    EvidenceKind,
    ProviderKind,
    RecognitionStatus,
    UnitType,
)

START = AlignmentAnchor(last_valid_position=None, recitation_started=False)


@pytest.fixture(scope="module")
def fatiha() -> AssembledPassage:
    return passage(1, 1, 1, 7)


@pytest.fixture(scope="module")
def juz30() -> AssembledPassage:
    return passage(78, 1, 114, 6)


class Feeder:
    def __init__(self, p: AssembledPassage, config: AlignerConfig | None = None) -> None:
        self.passage = p
        self.session: TextAlignmentSession = TextTokenAligner(config).start(p)
        self.seq = 0

    def send(self, texts=(), anchor: AlignmentAnchor = START, **kw) -> AlignmentHypotheses:
        self.seq += 1
        h = self.session.update(result(self.seq, texts, **kw), anchor)
        assert check_hypotheses_within_passage(h, self.passage) == []
        return h

    def words(self, positions, **kw) -> AlignmentHypotheses:
        return self.send([self.passage.words[p].display_text for p in positions], **kw)

    def silence(self) -> AlignmentHypotheses:
        return self.send(status=RecognitionStatus.NO_SPEECH)


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------


def test_aligner_satisfies_the_protocols(fatiha: AssembledPassage) -> None:
    aligner = TextTokenAligner()
    assert isinstance(aligner, PassageAligner)
    assert aligner.component.component_id == "text-token-aligner"


@pytest.mark.parametrize(
    ("unit", "tokens", "posteriors", "expected"),
    [
        (UnitType.WORD, True, False, True),
        (UnitType.CHAR, True, False, True),
        (UnitType.SUBWORD, True, False, True),
        (UnitType.PHONEME, True, False, False),
        (UnitType.CHAR, False, True, False),  # posterior-only: the Phase 2 aligner's job
    ],
)
def test_accepts_only_matchable_token_providers(unit, tokens, posteriors, expected) -> None:
    caps = ProviderCapabilities(
        unit_type=unit,
        emits_tokens=tokens,
        emits_token_timing=False,
        emits_confidence=False,
        emits_frame_posteriors=posteriors,
        unit_inventory_id="letters-v0" if posteriors else None,
    )
    assert TextTokenAligner().accepts(caps) is expected


def test_config_is_validated() -> None:
    with pytest.raises(ContractViolation):
        AlignerConfig(word_match_threshold=0.4)
    with pytest.raises(ContractViolation):
        AlignerConfig(context_words=0)
    with pytest.raises(ContractViolation):
        AlignerConfig(skip_penalty=-1.0)
    with pytest.raises(ContractViolation):
        AlignerConfig(max_back_words=10, max_restart_words=5)


# ---------------------------------------------------------------------------
# Empty, insufficient and invalid input
# ---------------------------------------------------------------------------


def test_silence_and_empty_results_give_no_candidates(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    h = f.silence()
    assert h.audio_activity is AudioActivity.NO_SPEECH
    assert h.candidates == () and h.off_passage_score is None
    h = f.send(())
    assert h.audio_activity is AudioActivity.UNKNOWN
    assert h.candidates == () and h.off_passage_score is None


def test_a_half_heard_char_word_is_not_aligned(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    first = fatiha.words[0].text_norm
    h = f.send(list(first), unit=UnitType.CHAR)
    assert h.audio_activity is AudioActivity.SPEECH
    assert h.candidates == ()  # word not complete yet
    h = f.send(["|"], unit=UnitType.CHAR)
    assert h.candidates and h.candidates[0].end_position == 0


def test_no_new_complete_word_gives_no_new_candidates(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    f.words([0, 1])
    h = f.silence()  # nothing new was recited
    assert h.candidates == ()


def test_failed_results_are_not_aligned(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    failed = RecognitionResult(
        provider_id="scripted-test",
        provider_kind=ProviderKind.SCRIPTED,
        provider_version="a4-test",
        sequence_number=1,
        status=RecognitionStatus.ERROR,
        timings=RecognitionTimings(inference_ms=0.0),
        error_code=ErrorCode.RECOGNITION_FAILED,
    )
    with pytest.raises(ContractViolation):
        f.session.update(failed, START)


def test_sequence_numbers_must_increase_and_closed_sessions_refuse_updates(
    fatiha: AssembledPassage,
) -> None:
    f = Feeder(fatiha)
    f.words([0])
    with pytest.raises(ContractViolation):
        f.session.update(result(1, ["x"]), START)
    f.session.close()
    with pytest.raises(ContractViolation):
        f.session.update(result(9, ["x"]), START)


def test_mixed_unit_types_in_one_stream_are_rejected(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    f.words([0])
    with pytest.raises(ContractViolation):
        f.send(["a"], unit=UnitType.CHAR)


# ---------------------------------------------------------------------------
# Sequential, partial and incremental alignment
# ---------------------------------------------------------------------------


def test_sequential_words_align_to_consecutive_positions(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    for position in range(fatiha.total_words):
        h = f.words([position])
        best = h.candidates[0]
        assert best.end_position == position
        assert position in best.covered_positions
        if position > 0:
            assert EvidenceKind.CONTINUOUS_PATH in best.evidence
        scores = [c.score for c in h.candidates]
        assert scores == sorted(scores, reverse=True)
        assert h.alignment_ms >= 0


def test_several_words_per_result_and_char_streams_reach_the_same_position(
    fatiha: AssembledPassage,
) -> None:
    by_words = Feeder(fatiha)
    by_words.words(range(0, 3))
    h_words = by_words.words(range(3, 6))
    by_chars = Feeder(fatiha)
    chars: list[str] = []
    for p in range(6):
        chars.extend(fatiha.words[p].text_norm)
        chars.append("|")
    h_chars = by_chars.send(chars, unit=UnitType.CHAR)
    assert h_words.candidates[0].end_position == h_chars.candidates[0].end_position == 5


def test_undiacritised_recogniser_text_matches_the_canonical_words(
    fatiha: AssembledPassage,
) -> None:
    f = Feeder(fatiha)
    h = f.send([w.text_norm for w in fatiha.words[:4]])
    assert h.candidates[0].end_position == 3


def test_revised_tokens_replace_earlier_ones(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    w = [x.display_text for x in fatiha.words]
    f.send([w[0], w[1], "خطأ"], timings=[(0, 100), (100, 200), (200, 300)])
    h = f.send([w[2]], timings=[(200, 300)], replaces_from_ms=200)
    assert h.candidates[0].end_position == 2
    assert h.candidates[0].covered_positions == (0, 1, 2)


# ---------------------------------------------------------------------------
# Repeated words, skips, restarts, substitutions
# ---------------------------------------------------------------------------


def test_repeated_words_are_distinguished_by_position(fatiha: AssembledPassage) -> None:
    """1:1 words 3-4 and 1:3 words 1-2 have the same text; context decides which occurrence."""
    rahman = ayah_positions(fatiha, "1:1")[2:4]
    later = ayah_positions(fatiha, "1:3")
    assert [fatiha.words[p].text_norm for p in rahman] == [fatiha.words[p].text_norm for p in later]
    f = Feeder(fatiha)
    h = f.words(ayah_positions(fatiha, "1:1"))
    assert h.candidates[0].end_position == rahman[-1]
    h = f.words(ayah_positions(fatiha, "1:2") + later)
    assert h.candidates[0].end_position == later[-1]
    # Out of context, both occurrences are candidates with no clear winner.
    alone = Feeder(fatiha).words(later)
    ends = {c.end_position for c in alone.candidates}
    assert {rahman[-1], later[-1]} <= ends
    assert alone.margin_to_runner_up == pytest.approx(0.0)


def test_skipped_words_are_reported(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    f.words(range(0, 6))
    h = f.words([8, 9, 10])
    best = h.candidates[0]
    assert best.end_position == 10
    assert best.skipped_positions == (6, 7)
    assert EvidenceKind.SKIP in best.evidence
    assert EvidenceKind.CONTINUOUS_PATH not in best.evidence


def test_no_skip_arc_is_longer_than_the_limit(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha, AlignerConfig(max_skip_words=1))
    f.words(range(0, 6))
    h = f.words([9, 10])
    best = h.candidates[0]
    assert best.end_position == 10
    # Each skip arc jumps at most one word; consecutive skipped positions never form a longer run.
    skipped = best.skipped_positions
    assert all(b - a > 1 for a, b in zip(skipped, skipped[1:], strict=False))


def test_restart_moves_back_and_is_reported(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    f.words(range(0, 9))
    h = f.words([6, 7])
    best = h.candidates[0]
    assert best.end_position == 7
    assert best.restart_from_position == 8
    assert EvidenceKind.RESTART in best.evidence


def test_restart_to_an_ayah_start(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    f.words(range(0, fatiha.total_words))
    start = ayah_positions(fatiha, "1:5")[0]
    h = f.words([start, start + 1])
    best = h.candidates[0]
    assert best.end_position == start + 1
    assert EvidenceKind.RESTART in best.evidence


def test_a_substituted_word_is_passed_without_being_covered(fatiha: AssembledPassage) -> None:
    f = Feeder(fatiha)
    f.words(range(0, 4))
    f.send(["كلمة"])  # not the expected word 4
    h = f.words([5, 6])
    best = h.candidates[0]
    assert best.end_position == 6
    assert 4 not in best.covered_positions and 4 not in best.skipped_positions


def test_low_token_confidence_lowers_the_score(fatiha: AssembledPassage) -> None:
    sure = Feeder(fatiha).words(range(0, 4), confidence=1.0).candidates[0]
    unsure = Feeder(fatiha).words(range(0, 4), confidence=0.3).candidates[0]
    assert sure.end_position == unsure.end_position
    assert unsure.score < sure.score


# ---------------------------------------------------------------------------
# Off-passage input and boundaries
# ---------------------------------------------------------------------------


def test_off_passage_words_give_no_candidate_and_a_high_off_score(
    fatiha: AssembledPassage,
) -> None:
    f = Feeder(fatiha)
    h = f.send(["hello", "world"])
    assert h.candidates == ()
    assert h.off_passage_score == pytest.approx(1.0)
    h = f.words([0, 1])
    assert h.candidates and h.off_passage_score < 1.0


def test_passage_start_end_and_surah_boundaries(juz30: AssembledPassage) -> None:
    f = Feeder(juz30)
    h = f.words(range(0, 4))
    assert h.candidates[0].end_position == 3
    last = juz30.total_words - 1
    end = Feeder(juz30).words(range(last - 5, last + 1))
    assert end.candidates[0].end_position == last
    a = ayah_positions(juz30, "112:4")
    b = ayah_positions(juz30, "113:1")
    across = Feeder(juz30).words(a + b[:3])
    assert across.candidates[0].end_position == b[2]
    assert EvidenceKind.CONTINUOUS_PATH in across.candidates[0].evidence


# ---------------------------------------------------------------------------
# Repeated Ayahs: both copies always remain candidates (D-027)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("copy", ["109:3", "109:5", "83:9", "83:20", "84:2", "84:5"])
def test_both_copies_of_an_identical_ayah_are_candidates(
    juz30: AssembledPassage, copy: str
) -> None:
    f = Feeder(juz30)
    f.silence()
    h = f.words(ayah_positions(juz30, copy))
    index = f.session.repeats
    (group,) = [g for g in index.groups if copy in [c.ayah_id for c in g.copies]]
    for other in group.copies:
        assert any(other.contains(c.end_position) for c in h.candidates), other.ayah_id
    assert h.margin_to_runner_up == pytest.approx(0.0)
    assert EvidenceKind.FOLLOWING_AYAH not in h.candidates[0].evidence
    assert EvidenceKind.SAME_BREATH_PRECEDING not in h.candidates[0].evidence


def test_the_anchor_never_changes_scores(juz30: AssembledPassage) -> None:
    """D-027: the stored position is a window centre only, never evidence."""
    words = ayah_positions(juz30, "109:2") + ayah_positions(juz30, "109:3")

    def run(anchor: AlignmentAnchor) -> AlignmentHypotheses:
        f = Feeder(juz30)
        return f.send([juz30.words[p].display_text for p in words], anchor=anchor)

    near = run(AlignmentAnchor(last_valid_position=words[0], recitation_started=True))
    far = run(AlignmentAnchor(last_valid_position=0, recitation_started=True))
    assert [(c.end_position, c.score) for c in near.candidates] == [
        (c.end_position, c.score) for c in far.candidates
    ]


def test_following_ayah_evidence_is_set_only_after_the_following_words(
    juz30: AssembledPassage,
) -> None:
    f = Feeder(juz30)
    f.silence()
    h = f.words(ayah_positions(juz30, "109:5"))
    assert EvidenceKind.FOLLOWING_AYAH not in h.candidates[0].evidence
    f.silence()
    h = f.words(ayah_positions(juz30, "109:6")[:1])
    assert EvidenceKind.FOLLOWING_AYAH in h.candidates[0].evidence


def test_same_breath_evidence_needs_no_pause(juz30: AssembledPassage) -> None:
    lead = ayah_positions(juz30, "109:2")
    copy = ayah_positions(juz30, "109:3")
    joined = Feeder(juz30)
    h = joined.words(lead + copy)
    assert EvidenceKind.SAME_BREATH_PRECEDING in h.candidates[0].evidence
    paused = Feeder(juz30)
    paused.words(lead)
    paused.silence()
    h = paused.words(copy)
    assert EvidenceKind.SAME_BREATH_PRECEDING not in h.candidates[0].evidence
    boundary = Feeder(juz30)
    boundary.words(lead)
    pause_anchor = AlignmentAnchor(
        last_valid_position=None, recitation_started=True, pause_boundary=True
    )
    h = boundary.send([juz30.words[p].display_text for p in copy], anchor=pause_anchor)
    assert EvidenceKind.SAME_BREATH_PRECEDING not in h.candidates[0].evidence


# ---------------------------------------------------------------------------
# Canonical text and determinism
# ---------------------------------------------------------------------------


def test_aligning_never_changes_the_passage(fatiha: AssembledPassage) -> None:
    before = [dataclasses.astuple(w) for w in fatiha.words]
    f = Feeder(fatiha)
    f.words(range(0, fatiha.total_words))
    f.send(["hello"])
    assert [dataclasses.astuple(w) for w in fatiha.words] == before


def test_alignment_is_deterministic(juz30: AssembledPassage) -> None:
    words = list(range(100, 112))

    def run() -> list[tuple[int, float]]:
        h = Feeder(juz30).words(words)
        return [(c.end_position, c.score) for c in h.candidates]

    assert run() == run()


def test_scores_are_finite(juz30: AssembledPassage) -> None:
    h = Feeder(juz30).words(range(0, 12))
    assert all(np.isfinite(c.score) for c in h.candidates)
