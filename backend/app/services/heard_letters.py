"""What the model heard, as raw letters (issue 2, D-060).

Greedy CTC reading of one chunk's new posterior frames: the most likely unit per
frame, repeats collapsed, blanks dropped, the word separator shown as a space. It
is **not** a confirmed reading and never feeds tracking: the aligner and tracker
use the posteriors themselves. It exists so the learner can see, next to an
expected Quran word, what the model heard around that point.
"""

from __future__ import annotations

import numpy as np

from ml.tracking.contracts import FramePosteriors

MAX_HEARD_LETTERS = 200
"""Upper bound on one chunk's letters (a 5 s step yields far fewer)."""


def greedy_letters(posteriors: FramePosteriors | None) -> str | None:
    """Raw letters for these frames, or None when there are no frames."""
    if posteriors is None or posteriors.num_frames == 0:
        return None
    labels = posteriors.unit_inventory
    blank = posteriors.blank_index
    best = np.argmax(np.asarray(posteriors.log_probs), axis=1)
    out: list[str] = []
    previous = -1
    for index in best.tolist():
        if index != previous and index != blank:
            label = labels[index]
            if label == "|":
                if out and out[-1] != " ":
                    out.append(" ")
            elif not label.startswith("<"):
                out.append(label)
        previous = index
    return "".join(out).strip()[:MAX_HEARD_LETTERS]
