"""E0 execution: the training-reciter smoke test and the validation diagnostics (``D-048``).

``python -m ml.acoustic.e0_execute smoke``     roadmap step 9 (``D-043`` (3)); training shards.
``python -m ml.acoustic.e0_execute validate``  roadmap steps 10-11 without the headline (A-4).

What runs:

- Clips come from the S5 T1 builder (``build_t1_inputs``) over the frozen split manifest, and
  their audio from ``MuaalemShardReader`` (F-10), which checks the access guard before a shard
  is opened. Test-reciter shards are never constructed into a reader here.
- The model is C1 through ``TransformersCtcLoader`` (every ``D-044`` check), the mapping is
  ``build_vocabulary_mapping`` of the C1 vocabulary, and the runner, aligner and tracker are
  the existing ones with **default (untuned) configurations**. Nothing is tuned here.
- Validation scoring uses only fully defined pieces: T1 clip-end against the **dataset
  reference**, T3 off-passage negatives, the ``D-027`` table, corpus CER/LER/WER (diagnostic)
  and offline timing. The headline needs manual references (A-4) and is reported as not
  computed. Target statements are always ``NOT_EVALUATED``.

Outputs (``reports/e0/``, gitignored): a JSON run record (``experiment_record``) and a Markdown
report per run. Neither holds audio or Arabic text. Decoded audio stays in memory.

Model log-probabilities are computed once per clip and reused for the second passage mode and
the T3 negatives (``CachedModel``). Timing figures therefore come from the first pass only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml.acoustic.ctc_vocab import build_vocabulary_mapping, jonatasgrosman_vocabulary
from ml.acoustic.e0_evaluation import (
    aggregate_recognition,
    d027_table,
    position_distance_stats,
    render_e0_report,
    score_clip_end,
    score_off_passage,
    summarise_off_passage,
)
from ml.acoustic.e0_parameters import D045_SCORING_PARAMETERS
from ml.acoustic.e0_runner import E0Clip, E0ClipRecord, E0Runner, ModelInfo
from ml.acoustic.eval_inputs import (
    ClipInput,
    ExpectedOutcome,
    PassageCatalog,
    PassageMode,
    Scope,
    build_t1_inputs,
    build_t3_inputs,
    iter_manifest_rows,
    load_and_check_allocation,
    load_quarantined_uids,
)
from ml.acoustic.experiment_record import (
    DataRef,
    ModelRef,
    RunRecord,
    code_file_hashes,
    not_evaluated,
    write_run_record,
)
from ml.acoustic.letter_units import LETTERS_V1
from ml.acoustic.metrics import DataKind
from ml.acoustic.model_loader import (
    JONATASGROSMAN_XLSR53_AR_SAFETENSORS as C1,
)
from ml.acoustic.model_loader import (
    TransformersCtcLoader,
)
from ml.acoustic.protocol_stats import (
    Unit,
    file_sha256,
    grouped_rate,
    latency_summary,
)
from ml.acoustic.run_guard import ClipAccessGuard, RunPurpose
from ml.acoustic.scoring_points import Outcome, ScoringPointClassifier, summarise
from ml.acoustic.training_smoke import training_smoke_report
from ml.data.audio_storage import StorageManifest
from ml.data.muaalem_audio import MuaalemShardReader, moshaf_reciters
from ml.data.mualem_split import RECITER_SPLIT

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed" / "muaalem"
MANIFEST = PROCESSED / "mualem_split_v1.jsonl"
SUMMARY = PROCESSED / "mualem_split_v1.summary.json"
QUARANTINE = PROCESSED / "quarantine.jsonl"
STORAGE = ROOT / "data" / "manifests" / "private" / "muaalem-annotated-v3.storage.jsonl"
DATASET_DIR = ROOT / "data" / "raw" / "muaalem" / "muaalem-annotated-v3"
WEIGHTS = ROOT / "weights" / "jonatasgrosman-xlsr53-ar" / C1.revision
REPORTS = ROOT / "reports" / "e0"
CHUNK_MS = 500  # equals the D-045 grid interval, so each grid point is a chunk end
SEED = 20261226
AUDIO_STATUS = "D-043 P-R (user-reported): non-commercial academic research"
DURATION_TOLERANCE_S = 0.05
CODE_FILES = (
    "ml/acoustic/e0_execute.py",
    "ml/acoustic/e0_runner.py",
    "ml/acoustic/e0_evaluation.py",
    "ml/acoustic/e0_parameters.py",
    "ml/acoustic/ctc_vocab.py",
    "ml/acoustic/posterior_aligner.py",
    "ml/acoustic/scoring_points.py",
    "ml/acoustic/model_loader.py",
    "ml/acoustic/eval_inputs.py",
    "ml/data/muaalem_audio.py",
    "ml/tracking/word_tracker.py",
)
COMMON_LIMITATIONS = (
    "C1 was fine-tuned on Common Voice Arabic (modern standard Arabic read speech), not on "
    "Quran recitation; the comparison is in S1 letters, without diacritics.",
    "Aligner and tracker use their default, untuned configurations.",
    "Offline full-clip inference on a 2-core laptop CPU; not streaming and not D-026 latency.",
    "Only the local Juz 30 shard of each Mushaf is on disk; Al-Fatiha is not covered.",
)


class CachedModel:
    """Wraps a model; log-probabilities are computed once per distinct sample array."""

    def __init__(self, model) -> None:
        self._model = model
        self._cache: dict[str, np.ndarray] = {}
        self.non_finite_outputs = 0

    @property
    def info(self) -> ModelInfo:
        return self._model.info

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        key = hashlib.sha1(np.ascontiguousarray(samples).tobytes()).hexdigest()
        if key not in self._cache:
            out = np.asarray(self._model.log_probs(samples), dtype=np.float32)
            if not np.all(np.isfinite(out)):
                self.non_finite_outputs += 1
            self._cache[key] = out
        return self._cache[key]


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _hardware() -> str:
    import torch  # noqa: PLC0415

    return (
        f"{platform.processor() or platform.machine()}; {platform.system()} {platform.release()}; "
        f"torch {torch.__version__} CPU, {torch.get_num_threads()} threads"
    )


def _local_shards(storage: StorageManifest) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for entry in storage.entries():
        parts = entry.path.split("/")
        folder = parts[-2] if len(parts) >= 2 else ""
        if (
            folder.startswith("moshaf_")
            and folder != "moshaf_metadata"
            and entry.path.endswith(".parquet")
        ):
            moshaf = folder.removeprefix("moshaf_")
            if moshaf in out:
                raise SystemExit(f"more than one local shard for Mushaf {moshaf}")
            out[moshaf] = ROOT / entry.path
    return out


def _t1(mode: PassageMode, catalog: PassageCatalog) -> list[ClipInput]:
    build = build_t1_inputs(
        iter_manifest_rows(MANIFEST),
        scope=Scope.MVP,
        passage_mode=mode,
        quarantined_uids=load_quarantined_uids(QUARANTINE),
        allocation=load_and_check_allocation(SUMMARY),
        catalog=catalog,
    )
    return list(build.records)


def _units(clip: ClipInput) -> list[str]:
    return [LETTERS_V1.units[i] for i in clip.unit_ids]


@dataclass
class Setup:
    purpose: RunPurpose
    guard: ClipAccessGuard
    readers: dict[str, MuaalemShardReader]
    model: CachedModel
    mapping: object
    catalog: PassageCatalog = field(default_factory=PassageCatalog)


def _setup(purpose: RunPurpose, split: str) -> Setup:
    storage = StorageManifest(STORAGE, ROOT)
    reciters = moshaf_reciters(MANIFEST)
    guard = ClipAccessGuard(purpose)
    readers = {}
    for moshaf, path in sorted(_local_shards(storage).items()):
        if RECITER_SPLIT.get(reciters.get(moshaf, -1)) != split:
            continue  # other splits' shards are never opened (test shards included)
        readers[moshaf] = MuaalemShardReader(
            path,
            moshaf_id=moshaf,
            reciters=reciters,
            guard=guard,
            storage=storage,
            project_root=ROOT,
        )
    vocabulary = jonatasgrosman_vocabulary()
    model = CachedModel(TransformersCtcLoader(vocabulary).load(C1, WEIGHTS))
    return Setup(purpose, guard, readers, model, build_vocabulary_mapping(vocabulary))


def _clip(c: ClipInput, reader: MuaalemShardReader, passage) -> E0Clip:
    return E0Clip(c.segment_uid, c.reciter_id, passage, lambda: reader.samples(c.segment_index))


def _record(
    setup: Setup,
    *,
    run_id: str,
    split: str,
    clips: Sequence[ClipInput],
    parameters: dict,
    scoring: dict | None,
    duration_s: float,
    metrics: dict,
    limitations: Sequence[str],
) -> RunRecord:
    paths = [ROOT / p for p in CODE_FILES]
    return RunRecord(
        run_id=run_id,
        created_at=_now(),
        purpose=setup.purpose,
        data_kind=setup.guard.data_kind,
        model=ModelRef(
            C1.model_id, C1.revision, C1.weight_sha256, C1.licence_ref, False, C1.vocabulary_id
        ),
        data=DataRef(
            "obadx/muaalem-annotated-v3",
            "8e3fe50ec5efcc4beab054acdbd0178bc690c246",
            file_sha256(MANIFEST),
            split,
            tuple(sorted({c.reciter_id for c in clips})),
            len(clips),
            AUDIO_STATUS,
            None,
        ),
        mapping_id=setup.mapping.mapping_id,
        inventory_id=LETTERS_V1.inventory_id,
        parameters=parameters,
        scoring_parameters=scoring,
        config_hash=None,
        seed=SEED,
        hardware=_hardware(),
        code_file_hashes=code_file_hashes(paths, ROOT),
        duration_s=round(duration_s, 1),
        metrics=metrics,
        limitations=tuple(limitations),
        accuracy_target=not_evaluated(
            "E0 runs are diagnostics on non-test data; the 85% target is evaluated only by a "
            "registered FROZEN_TEST run against manual references (D-040)"
        ),
        latency_target=not_evaluated(
            "offline full-clip timing only; D-026 end-to-end latency was not measured"
        ),
        used_for_tuning=False,
        end_to_end_latency_measured=False,
    )


def _duration_mismatches(records: Sequence[E0ClipRecord], clips: dict[str, ClipInput]) -> int:
    return sum(
        abs(r.audio_seconds - clips[r.clip_id].duration_s) > DURATION_TOLERANCE_S for r in records
    )


def _timing(records: Sequence[E0ClipRecord]) -> tuple[list[str], dict]:
    audio = sum(r.audio_seconds for r in records)
    model_s = sum(r.model_ms for r in records) / 1000.0
    chunk_ms = [c.mapping_ms + c.align_ms for r in records for c in r.timeline]
    clip_ms = [r.model_ms for r in records]
    chunks = latency_summary(chunk_ms, note="per chunk: mapping + aligner + tracker, offline CPU")
    model = latency_summary(clip_ms, note="per clip: model forward pass, full clip, offline CPU")
    lines = [
        f"model real-time factor (offline, full clip): {model_s / audio:.3f} over {audio:.0f} s",
        f"model per clip: p50 {model.p50_ms:.0f} ms, p95 {model.p95_ms:.0f} ms, max "
        f"{model.max_ms:.0f} ms (n={model.count})",
        f"mapping + aligner + tracker per {CHUNK_MS} ms chunk: p50 {chunks.p50_ms:.1f} ms, "
        f"p95 {chunks.p95_ms:.1f} ms, max {chunks.max_ms:.1f} ms (n={chunks.count})",
        "not D-026: no buffering, no streaming encoder, no network or interface time",
    ]
    metrics = {
        "audio_seconds": round(audio, 1),
        "model_real_time_factor": round(model_s / audio, 4),
        "model_clip_ms_p50": round(model.p50_ms, 1),
        "model_clip_ms_p95": round(model.p95_ms, 1),
        "chunk_align_ms_p50": round(chunks.p50_ms, 2),
        "chunk_align_ms_p95": round(chunks.p95_ms, 2),
        "chunk_align_ms_max": round(chunks.max_ms, 2),
    }
    return lines, metrics


def _parameters() -> dict:
    return {
        "chunk_ms": CHUNK_MS,
        "aligner_config": "PosteriorAlignerConfig() defaults (untuned)",
        "tracker_config": "TrackerConfig() defaults (untuned)",
        "inference": "offline, full clip, CPU",
        "mapping": "build_vocabulary_mapping(C1 vocabulary, LETTERS_V1) defaults",
    }


# -- smoke test ------------------------------------------------------------------------------


def smoke(per_mushaf: int) -> Path:
    started = time.perf_counter()
    setup = _setup(RunPurpose.TRAINING_RECITER_DIAGNOSTIC, "train")
    if not setup.readers:
        raise SystemExit("no local training shard")
    rng = random.Random(SEED)
    chosen: list[ClipInput] = []
    for moshaf, reader in setup.readers.items():
        pool = [
            c
            for c in _t1(PassageMode.SURAH, setup.catalog)
            if c.split == "train"
            and c.moshaf_id == moshaf
            and c.segment_index in reader.segment_indexes
            and c.expected_outcome is ExpectedOutcome.POSITION
        ]
        chosen += rng.sample(pool, min(per_mushaf, len(pool)))
    clips = [
        _clip(
            c,
            setup.readers[c.moshaf_id],
            setup.catalog.passage_for(c.surah_number, PassageMode.SURAH),
        )
        for c in chosen
    ]
    runner = E0Runner(
        setup.model, setup.mapping, data_kind=None, chunk_ms=CHUNK_MS, guard=setup.guard
    )
    records = runner.run(clips)
    report = training_smoke_report(records, {c.segment_uid: _units(c) for c in chosen})
    timing_lines, timing = _timing(records)
    by_uid = {c.segment_uid: c for c in chosen}
    metrics = {
        "clips": len(records),
        "non_finite_model_outputs": setup.model.non_finite_outputs,
        "duration_mismatches_over_50ms": _duration_mismatches(records, by_uid),
        "diagnostic_letter_error_rate_vs_dataset_text": round(
            report.diagnostic_letter_error_rate or 0.0, 4
        ),
        "chunks": sum(c.chunks for c in report.clips),
        "confirmed_chunks": sum(c.confirmed_chunks for c in report.clips),
        "failed_chunks": sum(c.failed_chunks for c in report.clips),
        **timing,
    }
    run_id = f"e0-smoke-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    record = _record(
        setup,
        run_id=run_id,
        split="train",
        clips=chosen,
        parameters={**_parameters(), "clips_per_mushaf": per_mushaf, "passage_mode": "surah"},
        scoring=None,
        duration_s=time.perf_counter() - started,
        metrics=metrics,
        limitations=COMMON_LIMITATIONS
        + ("Training reciters: pipeline health only; no generalisation, tuning or target use.",),
    )
    path = write_run_record(record, REPORTS)
    text = "\n".join(
        [
            f"# E0 smoke test: {run_id}",
            "",
            *[f"- {line}" for line in report.lines()],
            "",
            "## Timing (offline)",
            *[f"- {line}" for line in timing_lines],
            "",
            f"- non-finite model outputs: {setup.model.non_finite_outputs}",
            f"- clips whose decoded length differs from the manifest by > 50 ms: "
            f"{metrics['duration_mismatches_over_50ms']}",
            f"- run record: {path.name}",
        ]
    )
    (REPORTS / f"{run_id}.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return path


# -- validation diagnostics ------------------------------------------------------------------


def _classifiers(catalog: PassageCatalog) -> dict[str, ScoringPointClassifier]:
    cache: dict[str, ScoringPointClassifier] = {}

    def get(passage) -> ScoringPointClassifier:
        if passage.passage_id not in cache:
            info = catalog.info(passage.passage_id)
            cache[passage.passage_id] = ScoringPointClassifier(
                passage,
                parameters=D045_SCORING_PARAMETERS,
                unscored_positions=info.unscored_positions,
            )
        return cache[passage.passage_id]

    return get  # type: ignore[return-value]


SUPPLEMENTARY_LABEL = (
    "supplementary diagnostic (not an S6 class; dataset reference, not compared with any target)"
)


def _whole_clip(records, by_uid, passages, classifier_for) -> dict[str, object]:
    """Diagnostics over each clip's whole timeline, beside the S6 §2.2 final-output figure.

    - ``retained_end``: the last valid highlight when the clip ends (what the reader still
      shows; A8 retains it through ``WAITING``) against the clip's end word, non-identical
      clips only: exact, within 1 word, further, or none.
    - ``confirmations``: every ``POSITION_AVAILABLE`` chunk, inside or outside the clip's
      dataset word range (outside = confirmed somewhere the clip does not cover).
    - ``identical_clip_confirmations``: identical-Ayah clips with *any* confirmation inside
      their own group's copies during the clip. ``D-027`` requires ``UNCERTAIN`` for a lone
      copy, so each such clip is a safety finding even if the clip ends on ``WAITING``.
    """
    retained: Counter[str] = Counter()
    inside = outside = 0
    identical_clips = identical_confirmed = 0
    for r in records:
        clip = by_uid[r.clip_id]
        confirmed = r.confirmed_positions
        inside += sum(clip.start_position <= p <= clip.end_position for p in confirmed)
        outside += sum(not clip.start_position <= p <= clip.end_position for p in confirmed)
        if clip.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH:
            identical_clips += 1
            index = classifier_for(passages[r.clip_id]).identical_index
            group = index.copy_at(clip.start_position)
            if any(
                (hit := index.copy_at(p)) is not None and group is not None and hit[0] == group[0]
                for p in confirmed
            ):
                identical_confirmed += 1
            continue
        last = r.timeline[-1].last_valid_position if r.timeline else None
        if last is None:
            retained["none"] += 1
        elif last == clip.end_position:
            retained["exact"] += 1
        elif abs(last - clip.end_position) <= 1:
            retained["within_1"] += 1
        else:
            retained["further"] += 1
    return {
        "label": SUPPLEMENTARY_LABEL,
        "retained_end": dict(retained),
        "confirmed_chunks_inside_clip_range": inside,
        "confirmed_chunks_outside_clip_range": outside,
        "identical_clips": identical_clips,
        "identical_clips_with_any_confirmation_in_their_group": identical_confirmed,
    }


def validate(limit_per_reciter: int | None) -> Path:
    started = time.perf_counter()
    setup = _setup(RunPurpose.VALIDATION_DIAGNOSTIC, "validation")
    kind = DataKind.VALIDATION
    classifier_for = _classifiers(setup.catalog)
    runner = E0Runner(
        setup.model, setup.mapping, data_kind=kind, chunk_ms=CHUNK_MS, guard=setup.guard
    )

    sections: dict[str, dict] = {}
    excluded: Counter[str] = Counter()
    first_pass: list[E0ClipRecord] = []
    surah_inputs: list[ClipInput] = []
    for mode in (PassageMode.SURAH, PassageMode.JUZ30):
        inputs = [c for c in _t1(mode, setup.catalog) if c.split == "validation"]
        kept: list[ClipInput] = []
        for c in inputs:
            reader = setup.readers.get(c.moshaf_id)
            if reader is None or c.segment_index not in reader.segment_indexes:
                if mode is PassageMode.SURAH:
                    excluded["not in a local shard (outside Juz 30)"] += 1
                continue
            kept.append(c)
        if limit_per_reciter:
            rng = random.Random(SEED)
            kept = [
                c
                for r in sorted({c.reciter_id for c in kept})
                for c in sorted(
                    rng.sample(
                        [x for x in kept if x.reciter_id == r],
                        min(limit_per_reciter, sum(x.reciter_id == r for x in kept)),
                    ),
                    key=lambda x: x.sort_key,
                )
            ]
        passages = {c.segment_uid: setup.catalog.passage_for(c.surah_number, mode) for c in kept}
        t0 = time.perf_counter()
        records = runner.run(
            [_clip(c, setup.readers[c.moshaf_id], passages[c.segment_uid]) for c in kept]
        )
        elapsed = time.perf_counter() - t0
        if mode is PassageMode.SURAH:
            first_pass, surah_inputs = records, kept
        by_uid = {c.segment_uid: c for c in kept}
        points = [  # D-049: the retained highlight counts at clip end
            score_clip_end(
                classifier_for(passages[r.clip_id]), r, by_uid[r.clip_id], retained_highlight=True
            )
            for r in records
        ]
        literal_points = [  # literal S6 §2.2 reading, reported beside it
            score_clip_end(
                classifier_for(passages[r.clip_id]), r, by_uid[r.clip_id], retained_highlight=False
            )
            for r in records
        ]
        summary = summarise(points, data_kind=kind, parameters=D045_SCORING_PARAMETERS)
        literal = summarise(literal_points, data_kind=kind, parameters=D045_SCORING_PARAMETERS)
        pairs = []
        for pid in sorted({p.passage_id for p in passages.values()}):
            clf = next(classifier_for(p) for p in passages.values() if p.passage_id == pid)
            rows = d027_table(
                [
                    p
                    for p, r in zip(points, records, strict=True)
                    if passages[r.clip_id].passage_id == pid
                ],
                clf,
            )
            pairs += [row for row in rows if row.pair not in {x.pair for x in pairs}]
        sections[mode.value] = {
            "records": records,
            "inputs": kept,
            "points": points,
            "summary": summary,
            "literal": literal,
            "literal_points": literal_points,
            "pairs": tuple(pairs),
            "seconds": elapsed,
            "whole": _whole_clip(records, by_uid, passages, classifier_for),
        }

    # T3: each Surah-mode clip against a wrong Surah passage that cannot contain it.
    negatives, skips = build_t3_inputs(surah_inputs, catalog=setup.catalog)
    by_uid = {c.segment_uid: c for c in surah_inputs}
    t3_records = runner.run(
        [
            _clip(
                by_uid[n.segment_uid],
                setup.readers[by_uid[n.segment_uid].moshaf_id],
                setup.catalog.surah_passage(int(n.negative_passage_id.split(":")[0])),
            )
            for n in negatives
        ]
    )
    off = summarise_off_passage(
        [score_off_passage(r, n) for r, n in zip(t3_records, negatives, strict=True)],
        data_kind=kind,
        skipped_without_negative=len(skips),
    )

    recognition = aggregate_recognition(
        [(_units(by_uid[r.clip_id]), list(r.transcript.letter_units())) for r in first_pass],
        data_kind=kind,
    )
    timing_lines, timing = _timing(first_pass)
    surah = sections["surah"]
    grouped = {}
    for name, key in (
        ("clip-end exact, by reciter", "reciter_id"),
        ("clip-end exact, by Surah", "surah_number"),
    ):
        units = [
            Unit(getattr(by_uid[p.clip_id], key), p.clip_id, p.outcome is Outcome.CORRECT)
            for p in surah["points"]
        ]
        grouped[name] = grouped_rate(units, data_kind=kind)
    distance = position_distance_stats(list(surah["summary"].position_errors))

    metrics: dict[str, object] = {
        "clips_surah_mode": len(surah["records"]),
        "clips_juz30_mode": len(sections["juz30"]["records"]),
        "excluded": dict(excluded),
        "non_finite_model_outputs": setup.model.non_finite_outputs,
        "duration_mismatches_over_50ms": _duration_mismatches(first_pass, by_uid),
        **timing,
        "t3_negatives": off.negatives,
        "t3_false_confirmation_rate": off.false_confirmation_rate,
        "t3_skipped": len(skips),
        "t3_counts": {k.value: v for k, v in off.counts.items()},
        "cer": recognition.cer,
        "ler": recognition.ler,
        "wer": recognition.wer,
        "exact_word_accuracy": recognition.exact_word_accuracy,
        "position_error_abs_median": distance.median_abs,
        "position_error_abs_p95": distance.p95_abs,
    }
    for mode, s in sections.items():
        summary = s["summary"]
        metrics[f"clip_end_{mode}"] = {
            "scored": summary.scored,
            "confirmed": summary.confirmed,
            "accuracy": summary.accuracy,
            "coverage": summary.coverage,
            "confirmed_only_accuracy": summary.confirmed_only_accuracy,
            "false_confirmation_rate": summary.false_confirmation_rate,
            "uncertain_rate": summary.uncertain_rate,
            "within_k_accuracy": summary.within_k_accuracy,
            "d027_violations": sum(r.violations for r in s["pairs"]),
            "counts": {
                c.value: {o.value: n for o, n in row.items()} for c, row in summary.counts.items()
            },
            "d027_pairs": {r.pair: {o.value: n for o, n in r.counts.items()} for r in s["pairs"]},
            "seconds": round(s["seconds"], 1),
            "whole_clip": s["whole"],
            "s6_literal_final_output": {
                "accuracy": s["literal"].accuracy,
                "coverage": s["literal"].coverage,
                "counts": {
                    c.value: {o.value: n for o, n in row.items()}
                    for c, row in s["literal"].counts.items()
                },
            },
        }

    run_id = f"e0-validation-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    record = _record(
        setup,
        run_id=run_id,
        split="validation",
        clips=surah["inputs"],
        parameters={
            **_parameters(),
            "passage_modes": ["surah", "juz30"],
            "limit_per_reciter": limit_per_reciter,
        },
        scoring=D045_SCORING_PARAMETERS.to_dict(),
        duration_s=time.perf_counter() - started,
        metrics=metrics,
        limitations=COMMON_LIMITATIONS
        + (
            "No manual references yet (A-4): the headline is not computed; T1 clip-end figures "
            "use the dataset's clip ranges, not manual word timings.",
            "Three validation reciters only; bootstrap intervals are not reported (S6 §10 caveat).",
            "T1 clip-end follows D-049: a final WAITING or PAUSED is scored by the retained "
            "highlight; the literal S6 §2.2 final-output figure is reported beside it.",
            "T1 clip-end scores one point per single-Ayah clip, at its end; it says nothing "
            "about positions during the clip (that needs the manual-reference headline).",
        ),
    )
    path = write_run_record(record, REPORTS)
    _write_clip_outcomes(REPORTS / f"{run_id}.clips.jsonl", sections, t3_records, negatives)
    text = render_e0_report(
        record,
        headline=None,
        headline_missing_reason="manual word references are not available (A-4 annotators not "
        "arranged); the dataset-reference figures below are secondary diagnostics",
        clip_end=surah["summary"],
        pairs=sections["juz30"]["pairs"],
        off_passage=off,
        recognition=recognition,
        timing_lines=timing_lines,
        grouped=grouped,
    )
    juz = sections["juz30"]["summary"]
    extra = [
        "",
        "## Appendix: Juz 30 passage mode (clip located in all of 78:1-114:6)",
        f"- scored {juz.scored}, confirmed {juz.confirmed}, exact {_pct(juz.accuracy)}, coverage "
        f"{_pct(juz.coverage)}, confirmed-only {_pct(juz.confirmed_only_accuracy)}, FCR "
        f"{_pct(juz.false_confirmation_rate)}",
        "- the D-027 table in section 3 is from this mode (all six pairs exist only here)",
        "",
        "## Appendix: clip-end rule (D-049)",
        "- section 2's clip-end figures count the retained highlight when a clip ends on "
        "WAITING or PAUSED (D-049); UNCERTAIN, OFF_PASSAGE and failures keep their S6 classes",
        *[
            f"- literal S6 §2.2 reading (final output only), {mode} mode: exact "
            f"{_pct(s['literal'].accuracy)}, coverage {_pct(s['literal'].coverage)}"
            for mode, s in sections.items()
        ],
        "",
        "## Appendix: Surah passage mode D-027 rows",
        *[
            f"- {r.pair}: {r.points} points, {r.violations} violations, counts "
            f"{ {o.value: n for o, n in r.counts.items()} }"
            for r in surah["pairs"]
        ],
        "",
        f"## Appendix: whole-clip diagnostics ({SUPPLEMENTARY_LABEL})",
        *[
            f"- {mode} mode: {json.dumps({k: v for k, v in s['whole'].items() if k != 'label'})}"
            for mode, s in sections.items()
        ],
        "",
        f"- position error (confirmed, Surah mode): {distance.count_by_distance}",
        f"- run record: {path.name}",
    ]
    (REPORTS / f"{run_id}.md").write_text(text + "\n".join(extra) + "\n", encoding="utf-8")
    print(text + "\n".join(extra))
    return path


def _timeline_rows(record: E0ClipRecord) -> list[list[object]]:
    return [
        [c.audio_end_ms, c.status.value, c.position, c.last_valid_position] for c in record.timeline
    ]


def _write_clip_outcomes(path: Path, sections, t3_records, negatives) -> None:
    """One JSON line per clip and mode: IDs, statuses and positions only (no audio, no text).

    Kept so the clip-end scoring can be recomputed without rerunning the model."""
    with path.open("x", encoding="utf-8") as out:
        for mode, s in sections.items():
            by_uid = {c.segment_uid: c for c in s["inputs"]}
            for r, point, lit in zip(s["records"], s["points"], s["literal_points"], strict=True):
                c = by_uid[r.clip_id]
                row = {
                    "test": "T1",
                    "mode": mode,
                    "clip_id": r.clip_id,
                    "reciter_id": r.reciter_id,
                    "surah": c.surah_number,
                    "ayah": c.ayah_number,
                    "start_position": c.start_position,
                    "end_position": c.end_position,
                    "expected": c.expected_outcome.value,
                    "outcome_d049": point.outcome.value,
                    "outcome_s6_literal": lit.outcome.value,
                    "audio_s": round(r.audio_seconds, 3),
                    "model_ms": round(r.model_ms, 1),
                    "timeline": _timeline_rows(r),
                }
                out.write(json.dumps(row) + "\n")
        for r, n in zip(t3_records, negatives, strict=True):
            row = {
                "test": "T3",
                "clip_id": r.clip_id,
                "reciter_id": r.reciter_id,
                "negative_passage_id": n.negative_passage_id,
                "timeline": _timeline_rows(r),
            }
            out.write(json.dumps(row) + "\n")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("smoke", help="training-reciter smoke test (D-043 (3))")
    s.add_argument("--per-mushaf", type=int, default=5)
    v = sub.add_parser("validate", help="validation diagnostics (no headline until A-4)")
    v.add_argument("--limit-per-reciter", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command == "smoke":
        smoke(args.per_mushaf)
    else:
        validate(args.limit_per_reciter)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
