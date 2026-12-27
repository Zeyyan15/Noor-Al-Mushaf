"""Offline check of the Tajweed length measurement on expert validation recitation.

``python -m ml.analysis.tajweed_study [--per-reciter N]``

Question asked: does the duration measurement in ``ml.analysis.tajweed`` recover madd
lengths that are *known in advance*? The three validation Mushafs (reciters 4, 12, 27)
declare their madd lengths in the dataset's ``moshaf_metadata``:

* madd muttasil: 4 counts for all three;
* madd munfasil: 2 counts for Mushafs 4.0 and 27.0, 4 counts for Mushaf 12.0.

So, without any learner audio, the study measures:

1. how often the prototype rule (``POSSIBLE_ISSUE`` below the midpoint) wrongly flags an
   expert's correct 4-count madd (false alarms on correct recitation);
2. how well the measurement separates 2-count from 4-count munfasil (a real "short
   versus correct" contrast between reciters), as AUC and as the share of 2-count
   munfasil that a 4-count style would flag;
3. the measured ghunnah length and the qalqalah energy rebound on expert audio.

Settings are fixed **before** the run (``MEASUREMENT``, ``ASSESSMENT``) and recorded in
the output; nothing is fitted. Expert recitation contains no real learner mistakes, so
this is evidence about the *measurement*, not proof that learner errors are detected.

Data and rules: validation shards only (``RunPurpose.VALIDATION_DIAGNOSTIC``, under
``D-043`` academic analysis and the ``D-048`` validation download), the 120 annotation
clips held out, model C1 for offline research inference (``D-044``). Audio stays in
memory. The output (``reports/tajweed/``, gitignored) holds counts and statistics only:
no audio, no Arabic text.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml.acoustic import e0_execute as ex
from ml.acoustic.ctc_vocab import map_log_probs
from ml.acoustic.e0_tune import _headline_uids
from ml.acoustic.eval_inputs import PassageMode
from ml.acoustic.run_guard import RunPurpose
from ml.analysis.forced_alignment import AlignmentError, force_align
from ml.analysis.tajweed import (
    AssessmentSettings,
    MeasurementSettings,
    Outcome,
    Rule,
    TempoCalibration,
    assess,
    frame_energy_db,
    measure_sites,
    passage_rule_sites,
)

OUT_DIR = ex.ROOT / "reports" / "tajweed"
MEASUREMENT = MeasurementSettings(pause_floor_db=35.0, max_pause_frames=8, qalqalah_window_frames=8)
CALIBRATION_MIN = 3
EXPECTED = {  # from moshaf_metadata (madd_mottasel_len, madd_monfasel_len)
    "4.0": {Rule.MADD_MUTTASIL: 4, Rule.MADD_MUNFASIL: 2},
    "12.0": {Rule.MADD_MUTTASIL: 4, Rule.MADD_MUNFASIL: 4},
    "27.0": {Rule.MADD_MUTTASIL: 4, Rule.MADD_MUNFASIL: 2},
}


def _assessment(munfasil: float | None) -> AssessmentSettings:
    return AssessmentSettings(
        muttasil_counts=4,
        lazim_counts=6,
        ghunnah_counts=2,
        munfasil_counts=munfasil,
        assess_ghunnah=True,
    )


def _auc(low: Sequence[float], high: Sequence[float]) -> float | None:
    """P(a 4-count value > a 2-count value), ties counted half."""
    if not low or not high:
        return None
    wins = sum((h > lo) + 0.5 * (h == lo) for h in high for lo in low)
    return wins / (len(low) * len(high))


def _summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None}
    q = np.percentile(values, [25, 50, 75])
    return {
        "n": len(values),
        "median": round(float(q[1]), 2),
        "q1": round(float(q[0]), 2),
        "q3": round(float(q[2]), 2),
    }


def run(per_reciter: int | None) -> Path:
    started = time.perf_counter()
    setup = ex._setup(RunPurpose.VALIDATION_DIAGNOSTIC, "validation")
    held_out = _headline_uids()
    clips = [
        c
        for c in ex._t1(PassageMode.SURAH, setup.catalog)
        if c.split == "validation"
        and c.segment_uid not in held_out
        and (r := setup.readers.get(c.moshaf_id)) is not None
        and c.segment_index in r.segment_indexes
    ]
    clips.sort(key=lambda c: (c.moshaf_id, c.segment_index))
    if per_reciter is not None:
        kept: dict[str, int] = defaultdict(int)
        chosen = []
        for c in clips:
            if kept[c.moshaf_id] < per_reciter:
                chosen.append(c)
                kept[c.moshaf_id] += 1
        clips = chosen

    shift = setup.model.info.frame_shift_ms
    calibrations = {m: TempoCalibration(min_samples=CALIBRATION_MIN) for m in EXPECTED}
    counts: dict[tuple[str, Rule], list[float]] = defaultdict(list)
    rebounds: dict[str, list[float]] = defaultdict(list)
    outcomes: dict[tuple[str, Rule, str], int] = defaultdict(int)
    style4: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    status: dict[str, int] = defaultdict(int)
    natural_loo: dict[str, list[float]] = defaultdict(list)

    for n, c in enumerate(clips, 1):
        passage = setup.catalog.passage_for(c.surah_number, PassageMode.SURAH)
        texts = {w.word_id: w.display_text for w in passage.words}
        words = [(wid, texts[wid]) for wid in c.word_ids]
        sites = passage_rule_sites(words)
        if not sites:
            status["no_sites"] += 1
            continue
        samples = setup.readers[c.moshaf_id].samples(c.segment_index)
        rows = setup.model.log_probs(samples)
        posteriors, _ = map_log_probs(setup.mapping, rows, frame_shift_ms=shift, start_ms=0)
        try:
            alignment = force_align(
                posteriors.log_probs,
                [(wid, pos, t) for (wid, t), pos in zip(words, c.positions, strict=True)],
                frame_shift_ms=shift,
            )
        except AlignmentError:
            status["alignment_failed"] += 1
            continue
        energy = frame_energy_db(samples, frame_ms=shift)
        energy = (
            energy[: alignment.frames]
            if energy.size >= alignment.frames
            else np.pad(energy, (0, alignment.frames - energy.size), constant_values=-200.0)
        )
        measurements = measure_sites(sites, alignment, energy, MEASUREMENT)
        cal = calibrations[c.moshaf_id]
        before = list(cal.intervals_ms)
        # leave-one-out spread of natural madds against the reciter's earlier ones
        if len(before) >= CALIBRATION_MIN:
            ref = statistics.median(before) / 2
            natural_loo[c.moshaf_id].extend(
                m.interval_ms / ref
                for m in measurements
                if m.site.rule is Rule.MADD_NATURAL and m.usable and m.interval_ms
            )
        cal.add(measurements)
        for m in measurements:
            if m.site.rule is Rule.QALQALAH and m.usable and m.rebound_db is not None:
                rebounds[c.moshaf_id].append(m.rebound_db)
        expected_munfasil = EXPECTED[c.moshaf_id][Rule.MADD_MUNFASIL]
        for r in assess(measurements, cal, _assessment(expected_munfasil)):
            outcomes[(c.moshaf_id, r.rule, r.outcome.value)] += 1
            if r.measured_counts is not None:
                counts[(c.moshaf_id, r.rule)].append(r.measured_counts)
        for r in assess(measurements, cal, _assessment(4)):  # a 4-count style for everyone
            if r.rule is Rule.MADD_MUNFASIL and r.outcome is not Outcome.NOT_ASSESSED:
                style4[c.moshaf_id][r.outcome.value] += 1
        status["analysed"] += 1
        if n % 100 == 0:
            print(f"{n}/{len(clips)} clips", flush=True)

    munfasil2 = [v for m in ("4.0", "27.0") for v in counts[(m, Rule.MADD_MUNFASIL)]]
    munfasil4 = counts[("12.0", Rule.MADD_MUNFASIL)]
    result = {
        "kind": "tajweed_length_measurement_study",
        "data": "validation reciters 4, 12, 27 (expert recitation); 120 annotation clips held out",
        "approvals": ["D-043", "D-044", "D-048"],
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "clips": len(clips),
        "status": dict(status),
        "settings": {
            "measurement": asdict(MEASUREMENT),
            "calibration_min_natural_madds": CALIBRATION_MIN,
            "decision": "POSSIBLE_ISSUE when measured counts < (2 + required) / 2",
        },
        "measured_counts": {
            f"{m}/{rule.value}": _summary(v) for (m, rule), v in sorted(counts.items())
        },
        "natural_madd_leave_one_out_counts": {
            m: _summary(vals) for m, vals in sorted(natural_loo.items())
        },
        "outcomes": {f"{m}/{rule.value}/{o}": n for (m, rule, o), n in sorted(outcomes.items())},
        "munfasil_auc_4_vs_2_counts": _auc(munfasil2, munfasil4),
        "munfasil_under_4_count_style": {m: dict(v) for m, v in sorted(style4.items())},
        "qalqalah_rebound_db": {m: _summary(v) for m, v in sorted(rebounds.items())},
        "elapsed_s": round(time.perf_counter() - started, 1),
        "limitations": [
            "Expert recitation only: no learner mistakes, so this does not measure detection "
            "of real learner errors.",
            "Lengths come from CTC letter onsets, which are approximate.",
            "Not validated by qualified Tajweed reviewers.",
        ],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = OUT_DIR / f"tajweed-study-{stamp}.json"
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-reciter", type=int, default=None)
    args = parser.parse_args(argv)
    path = run(args.per_reciter)
    print(f"written: {path}")
    print(path.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
