"""Raw letters heard (D-060): display only, greedy CTC, never fabricated."""

from __future__ import annotations

import numpy as np

from backend.app.services.heard_letters import greedy_letters
from ml.tracking.contracts import FramePosteriors

UNITS = ("<blank>", "|", "ب", "س", "م")


def _posteriors(path: list[int]) -> FramePosteriors:
    rows = np.full((len(path), len(UNITS)), -10.0, dtype=np.float32)
    for t, u in enumerate(path):
        rows[t, u] = -0.01
    return FramePosteriors(
        unit_inventory_id="test",
        unit_inventory=UNITS,
        blank_index=0,
        frame_shift_ms=20,
        start_ms=0,
        log_probs=rows,
    )


def test_repeats_collapse_blanks_drop_and_separator_is_a_space() -> None:
    # b b <blank> s s m | | b  -> "بسم ب"
    assert greedy_letters(_posteriors([2, 2, 0, 3, 3, 4, 1, 1, 2])) == "بسم ب"


def test_a_blank_between_repeats_keeps_both_letters() -> None:
    assert greedy_letters(_posteriors([4, 0, 4])) == "مم"


def test_silence_is_empty_and_no_frames_is_none() -> None:
    assert greedy_letters(_posteriors([0, 0, 1, 0])) == ""
    assert greedy_letters(None) is None
