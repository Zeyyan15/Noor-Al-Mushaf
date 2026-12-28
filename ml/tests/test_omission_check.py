"""Issue 2 P3 (D-062): whole-Ayah omission check on synthetic frame posteriors.

Al-Fatiha: Ayah 1 = positions 0-3, Ayah 2 = 4-7, Ayah 3 = 8-9, Ayah 4 = 10-12.
Synthetic frames check the logic only; real thresholds come from validation audio.
"""

from __future__ import annotations

import numpy as np
import pytest

from ml.acoustic.letter_units import LETTERS_V1
from ml.acoustic.pronunciation_variants import word_variant_ids
from ml.analysis.omission_check import OmissionCheckConfig, OmissionVerifier
from ml.tests.posterior_script import FRAME_SHIFT_MS, FrameBuilder
from ml.tests.tracking_script import passage
from ml.tracking.contracts import FramePosteriors


@pytest.fixture(scope="module")
def fatiha():
    return passage(1, 1, 1, 7)


class Feed:
    def __init__(self, verifier: OmissionVerifier) -> None:
        self.verifier = verifier
        self.clock = 0.0

    def send(self, rows, *, confirmed=None, covered=(), gap_ms: float = 0.0):
        self.clock += gap_ms
        post = FramePosteriors(
            unit_inventory_id=LETTERS_V1.inventory_id,
            unit_inventory=LETTERS_V1.units,
            blank_index=LETTERS_V1.blank_index,
            frame_shift_ms=FRAME_SHIFT_MS,
            start_ms=int(self.clock),
            log_probs=np.vstack(rows).astype(np.float32),
        )
        self.clock += len(rows) * FRAME_SHIFT_MS
        return self.verifier.observe(post, confirmed_position=confirmed, covered_positions=covered)


def _words(builder: FrameBuilder, p, positions) -> list:
    return [r for i in positions for r in builder.word(p.words[i].display_text)]


def _run(fatiha, *, omit_ayah3: bool, variants=None, gap_ms: float = 0.0, covered=(), config=None):
    builder = FrameBuilder(frames_per_unit=2)
    feed = Feed(OmissionVerifier(fatiha, config=config, word_variants=variants))
    assert feed.send(builder.blank(10) + _words(builder, fatiha, range(0, 6))) == ()
    assert feed.send(_words(builder, fatiha, range(6, 8)), confirmed=5) == ()
    middle = [] if omit_ayah3 else list(range(8, 10))
    found = feed.send(
        _words(builder, fatiha, [*middle, 10, 11]) + builder.blank(10),
        confirmed=10,
        covered=covered,
        gap_ms=gap_ms,
    )
    return feed.verifier, found


def test_a_recited_ayah_is_not_reported(fatiha) -> None:
    verifier, found = _run(fatiha, omit_ayah3=False)
    assert found == ()
    (check,) = verifier.checks
    assert check.ayah_id == "1:3" and check.positions == (8, 9)
    assert check.margin_per_letter is not None and check.margin_per_letter < 0


def test_a_missing_ayah_is_reported_with_its_word_ids(fatiha) -> None:
    verifier, found = _run(fatiha, omit_ayah3=True)
    (check,) = found
    assert check.reported and check.ayah_id == "1:3"
    assert check.word_ids == ("1:3:1", "1:3:2")
    assert check.margin_per_letter >= verifier.config.min_margin_per_letter


def test_same_result_with_pronunciation_variants(fatiha) -> None:
    # Idealised frames give smaller margins than the real-model calibration; the logic is the
    # same, so this test uses its own threshold.
    cfg = OmissionCheckConfig(min_margin_per_letter=2.0)
    assert _run(fatiha, omit_ayah3=False, variants=word_variant_ids, config=cfg)[1] == ()
    found = _run(fatiha, omit_ayah3=True, variants=word_variant_ids, config=cfg)[1]
    assert len(found) == 1


def test_only_the_best_ayah_of_a_jump_is_reported(fatiha) -> None:
    builder = FrameBuilder(frames_per_unit=2)
    feed = Feed(OmissionVerifier(fatiha, config=OmissionCheckConfig(min_margin_per_letter=0.5)))
    feed.send(_words(builder, fatiha, range(0, 4)), confirmed=3)  # end of Ayah 1
    # Ayahs 2 and 3 both missing; the jump lands on Ayah 4.
    found = feed.send(_words(builder, fatiha, [10, 11]) + builder.blank(10), confirmed=10)
    assert len(found) == 1
    assert {c.ayah_id for c in feed.verifier.checks} == {"1:2", "1:3"}
    assert sum(c.reported for c in feed.verifier.checks) == 1


def test_an_ayah_with_a_near_identical_neighbour_is_withheld() -> None:
    # 94:5 and 94:6 differ by one letter: a missing one cannot be told from its twin.
    surah94 = passage(94, 1, 94, 8)
    builder = FrameBuilder(frames_per_unit=2)
    verifier = OmissionVerifier(surah94, config=OmissionCheckConfig(min_margin_per_letter=0.5))
    assert {"94:5", "94:6"} <= verifier._twins
    feed = Feed(verifier)
    first5 = [w.passage_word_index for w in surah94.words if w.ayah_id in ("94:3", "94:4")]
    feed.send(_words(builder, surah94, first5), confirmed=first5[-1])
    after = [w.passage_word_index for w in surah94.words if w.ayah_id in ("94:6", "94:7")]
    found = feed.send(_words(builder, surah94, after) + builder.blank(10), confirmed=after[-1])
    assert found == ()
    assert any(c.abstained == "near-identical neighbour Ayah" for c in verifier.checks)


def test_an_audio_gap_makes_the_check_abstain(fatiha) -> None:
    verifier, found = _run(fatiha, omit_ayah3=True, gap_ms=2000)
    assert found == ()
    (check,) = verifier.checks
    assert check.margin_per_letter is None and check.abstained == "audio gap (catch-up skip)"


def test_a_chunk_without_new_frames_is_not_a_gap(fatiha) -> None:
    builder = FrameBuilder(frames_per_unit=2)
    feed = Feed(OmissionVerifier(fatiha))
    feed.send(_words(builder, fatiha, range(0, 6)))
    feed.send(_words(builder, fatiha, range(6, 8)), confirmed=5)
    assert feed.verifier.observe(None, confirmed_position=None) == ()
    found = feed.send(_words(builder, fatiha, [10, 11]) + builder.blank(10), confirmed=10)
    assert len(found) == 1 and feed.verifier.checks[0].abstained is None


def test_an_ayah_the_path_covered_is_not_checked(fatiha) -> None:
    verifier, found = _run(fatiha, omit_ayah3=True, covered=(9,))
    assert found == () and verifier.checks == []


def test_no_check_without_a_jump_over_a_whole_ayah(fatiha) -> None:
    builder = FrameBuilder(frames_per_unit=2)
    feed = Feed(OmissionVerifier(fatiha))
    feed.send(_words(builder, fatiha, range(0, 4)), confirmed=2)
    feed.send(_words(builder, fatiha, range(4, 7)), confirmed=6)  # within Ayahs 1-2
    feed.send(_words(builder, fatiha, range(7, 9)), confirmed=4)  # going back
    assert feed.verifier.checks == []


def test_a_threshold_above_the_margin_reports_nothing(fatiha) -> None:
    builder = FrameBuilder(frames_per_unit=2)
    cfg = OmissionCheckConfig(min_margin_per_letter=1e6)
    feed = Feed(OmissionVerifier(fatiha, config=cfg))
    feed.send(_words(builder, fatiha, range(0, 6)))
    feed.send(_words(builder, fatiha, range(6, 8)), confirmed=5)
    assert feed.send(_words(builder, fatiha, [10, 11]) + builder.blank(10), confirmed=10) == ()
    assert feed.verifier.checks[0].margin_per_letter is not None


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        OmissionCheckConfig(min_margin_per_letter=float("nan"))
    with pytest.raises(ValueError):
        OmissionCheckConfig(buffer_s=0)
    with pytest.raises(ValueError):
        OmissionCheckConfig(lead_words=-1)
