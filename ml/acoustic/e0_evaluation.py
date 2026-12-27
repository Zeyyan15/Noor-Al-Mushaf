"""E0 evaluation assembly: the S6 pieces E0-10 needs that no open value blocks.

Everything here is fully defined by ``docs/S6_EVALUATION_PROTOCOL.md`` and approved decisions;
open values (schedule, prediction timing, near tolerance k, FCR limits) stay arguments of the
scoring classifier and are never chosen here.

- ``score_clip_end``: **T1 clip-end** scoring (S6 §2.2). The tracker's final output after a clip
  is compared with the clip's ``end_position``. With ``retained_highlight=True`` (``D-049``), a
  final ``WAITING`` or ``PAUSED`` that still shows a retained highlight is scored as that
  highlight; ``UNCERTAIN``, ``OFF_PASSAGE`` and failures keep their S6 classes. This is a **dataset reference** (manifest clip
  range, adapter-verified, not manual): it is labelled so and never compared with the 85%
  target. Identical-Ayah clips get the S6 §4.1 classes.
- ``score_off_passage`` / ``summarise_off_passage``: **T3** (S6 §2.3, §7). Any
  ``POSITION_AVAILABLE`` while the clip plays is a false confirmation.
- ``d027_table``: the separate identical-Ayah table per pair (S6 §4.1, ``D-040`` D-S6-6).
- ``position_distance_stats``: signed error and the full count at every word distance
  (S6 §3.2; percentiles by linear interpolation, as S4 does).
- ``aggregate_recognition``: corpus-level CER, LER and WER: edit counts summed over clips, then
  divided (S6 §3.1). Always labelled *diagnostic*.
- ``render_e0_report``: the S6 §12 report, in order, from a checked ``RunRecord``. Target
  verdicts come only from the record, whose rules allow ``MET`` / ``NOT_MET`` for a frozen test
  run alone, so an E0 validation report always says "not evaluated".

Not here (by design): T2 streams (need audio concatenation and the open silence length Q4),
latency backlog tests (Q7), calibration (fitted on validation; bin choice not set by S6).
Pure functions; no audio, no model, no I/O.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ml.acoustic.e0_runner import E0ClipRecord
from ml.acoustic.eval_inputs import ClipInput, ExpectedOutcome, OffPassageInput
from ml.acoustic.experiment_record import RunRecord
from ml.acoustic.metrics import DataKind, transcript_quality, unit_error_rate
from ml.acoustic.protocol_stats import GroupedRate, letter_error_rate
from ml.acoustic.scoring_points import (
    D027_VIOLATIONS,
    Category,
    Outcome,
    PointOutcome,
    ScoringPointClassifier,
    ScoringSummary,
    TimedDecision,
)
from ml.tracking.vocabulary import TrackingStatus

DATASET_REFERENCE_LABEL = (
    "dataset reference (manifest clip range, not manually verified); "
    "not compared with the 85% target"
)
DIAGNOSTIC_LABEL = "diagnostic: transcript quality, never evidence of correct positions"


class EvaluationError(ValueError):
    """Inputs that don't belong together (clip vs. record vs. passage)."""


# -- T1: clip-end, dataset reference ---------------------------------------------------------


_NO_SPEECH_STATUSES = (TrackingStatus.WAITING, TrackingStatus.PAUSED)


def score_clip_end(
    classifier: ScoringPointClassifier,
    record: E0ClipRecord,
    clip: ClipInput,
    *,
    retained_highlight: bool,
) -> PointOutcome:
    """Final tracker output after the clip vs. the clip's end word (S6 §2.2).

    ``retained_highlight`` must be given. ``True`` is the ``D-049`` rule: a clip that ends on
    ``WAITING`` or ``PAUSED`` (typically trailing silence) is scored by the highlight the reader
    still shows, its ``last_valid_position``, as a confirmation. ``False`` is the literal S6
    §2.2 reading (``NO_SPEECH``). Other statuses are classified as they are either way.
    """
    if record.clip_id != clip.segment_uid or record.reciter_id != clip.reciter_id:
        raise EvaluationError(f"{record.clip_id}: record and clip input don't match")
    if classifier.passage.passage_id != clip.passage_id:
        raise EvaluationError(
            f"{clip.segment_uid}: classifier passage {classifier.passage.passage_id} is not the "
            f"clip's passage {clip.passage_id}"
        )
    if not record.timeline:
        raise EvaluationError(f"{record.clip_id}: no decisions")
    last = record.timeline[-1]
    decision = TimedDecision(last.audio_end_ms, last.status, last.position)
    if (
        retained_highlight
        and last.status in _NO_SPEECH_STATUSES
        and last.last_valid_position is not None
    ):
        decision = TimedDecision(
            last.audio_end_ms, TrackingStatus.POSITION_AVAILABLE, last.last_valid_position
        )
    point = classifier.classify_decision(
        clip.segment_uid, last.audio_end_ms, clip.end_word_id, decision
    )
    identical = clip.expected_outcome is ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH
    if identical != (point.category is Category.IDENTICAL_AYAH):
        raise EvaluationError(
            f"{clip.segment_uid}: S5 expected outcome and the passage's identical-Ayah copies "
            "disagree (were the inputs built for another passage mode?)"
        )
    return point


# -- T3: off-passage --------------------------------------------------------------------------


class OffPassageOutcome(StrEnum):
    FALSE_CONFIRMATION = "FALSE_CONFIRMATION"  # any POSITION_AVAILABLE while the clip plays
    FAILED = "FAILED"  # a failure status, and no confirmation
    REJECTED = "REJECTED"  # final output OFF_PASSAGE
    ABSTAINED = "ABSTAINED"  # final output UNCERTAIN
    NO_DECISION = "NO_DECISION"  # final output WAITING or PAUSED


_FAILURES = (TrackingStatus.INVALID_AUDIO, TrackingStatus.PROCESSING_ERROR)


def score_off_passage(record: E0ClipRecord, item: OffPassageInput) -> OffPassageOutcome:
    """A negative clip run against a wrong passage (S6 §2.3). Confirmation anywhere wins;
    otherwise failures, then the tracker's final output, classify the negative."""
    if record.clip_id != item.segment_uid or record.reciter_id != item.reciter_id:
        raise EvaluationError(f"{record.clip_id}: record and off-passage input don't match")
    statuses = [c.status for c in record.timeline]
    if not statuses:
        raise EvaluationError(f"{record.clip_id}: no decisions")
    if TrackingStatus.POSITION_AVAILABLE in statuses:
        return OffPassageOutcome.FALSE_CONFIRMATION
    if any(s in _FAILURES for s in statuses):
        return OffPassageOutcome.FAILED
    final = statuses[-1]
    if final is TrackingStatus.OFF_PASSAGE:
        return OffPassageOutcome.REJECTED
    if final is TrackingStatus.UNCERTAIN:
        return OffPassageOutcome.ABSTAINED
    return OffPassageOutcome.NO_DECISION


@dataclass(frozen=True, slots=True)
class OffPassageSummary:
    data_kind: DataKind
    counts: Mapping[OffPassageOutcome, int]
    skipped_without_negative: int  # S5 OffPassageSkip count, reported

    @property
    def negatives(self) -> int:
        return sum(self.counts.values())

    def rate(self, outcome: OffPassageOutcome) -> float | None:
        n = self.negatives
        return self.counts.get(outcome, 0) / n if n else None

    @property
    def false_confirmation_rate(self) -> float | None:
        return self.rate(OffPassageOutcome.FALSE_CONFIRMATION)


def summarise_off_passage(
    outcomes: Sequence[OffPassageOutcome], *, data_kind: DataKind, skipped_without_negative: int
) -> OffPassageSummary:
    if not isinstance(data_kind, DataKind):
        raise EvaluationError("data_kind must be a DataKind")
    return OffPassageSummary(data_kind, dict(Counter(outcomes)), skipped_without_negative)


# -- D-027 table ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PairRow:
    pair: str  # e.g. "83:9/83:20"
    counts: Mapping[Outcome, int]

    @property
    def points(self) -> int:
        return sum(self.counts.values())

    @property
    def correct_abstention_rate(self) -> float | None:
        good = self.counts.get(Outcome.CORRECT_ABSTENTION, 0) + self.counts.get(
            Outcome.CORRECT_ABSTENTION_INCOMPLETE, 0
        )
        return good / self.points if self.points else None

    @property
    def violations(self) -> int:
        return sum(self.counts.get(o, 0) for o in D027_VIOLATIONS)


def d027_table(
    points: Sequence[PointOutcome], classifier: ScoringPointClassifier
) -> tuple[PairRow, ...]:
    """One row per identical-Ayah group of the passage, including groups with no points."""
    index = classifier.identical_index
    names = ["/".join(c.ayah_id for c in g.copies) for g in index.groups]
    counts: list[Counter[Outcome]] = [Counter() for _ in names]
    for p in points:
        if p.category is not Category.IDENTICAL_AYAH:
            continue
        located = index.copy_at(p.reference_position)  # type: ignore[arg-type]
        if located is None:
            raise EvaluationError(f"{p.clip_id}: identical-Ayah point outside every copy")
        counts[located[0]][p.outcome] += 1
    return tuple(PairRow(n, dict(c)) for n, c in zip(names, counts, strict=True))


# -- position error distribution ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DistanceStats:
    confirmed: int
    mean_signed: float | None
    mean_abs: float | None
    median_abs: float | None
    p90_abs: float | None
    p95_abs: float | None
    max_abs: int | None
    count_by_distance: Mapping[int, int]  # every distance seen; no chosen cut-off bins


def position_distance_stats(errors: Sequence[int]) -> DistanceStats:
    if not errors:
        return DistanceStats(0, None, None, None, None, None, None, {})
    signed = np.asarray(errors, dtype=float)
    absolute = np.abs(signed)
    return DistanceStats(
        confirmed=len(errors),
        mean_signed=float(signed.mean()),
        mean_abs=float(absolute.mean()),
        median_abs=float(np.median(absolute)),
        p90_abs=float(np.percentile(absolute, 90)),
        p95_abs=float(np.percentile(absolute, 95)),
        max_abs=int(absolute.max()),
        count_by_distance=dict(sorted(Counter(int(a) for a in absolute).items())),
    )


# -- recognition (diagnostic) ------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RecognitionAggregate:
    data_kind: DataKind
    clips: int
    unit_errors: int
    reference_units: int
    letter_errors: int
    reference_letters: int
    word_errors: int
    reference_words: int
    exact_words: int
    label: str = DIAGNOSTIC_LABEL

    @staticmethod
    def _rate(errors: int, total: int) -> float | None:
        return errors / total if total else None

    @property
    def cer(self) -> float | None:
        return self._rate(self.unit_errors, self.reference_units)

    @property
    def ler(self) -> float | None:
        return self._rate(self.letter_errors, self.reference_letters)

    @property
    def wer(self) -> float | None:
        return self._rate(self.word_errors, self.reference_words)

    @property
    def exact_word_accuracy(self) -> float | None:
        return self._rate(self.exact_words, self.reference_words)


def aggregate_recognition(
    pairs: Sequence[tuple[Sequence[str], Sequence[str]]], *, data_kind: DataKind
) -> RecognitionAggregate:
    """Corpus-level rates over (reference units, hypothesis units) per clip (S6 §3.1)."""
    totals = Counter()
    for reference, hypothesis in pairs:
        cer = unit_error_rate(reference, hypothesis, data_kind=data_kind).counts
        ler = letter_error_rate(reference, hypothesis, data_kind=data_kind).counts
        wer = transcript_quality(reference, hypothesis, data_kind=data_kind)
        totals["ue"] += cer.errors
        totals["ur"] += cer.reference_length
        totals["le"] += ler.errors
        totals["lr"] += ler.reference_length
        totals["we"] += wer.word_counts.errors
        totals["wr"] += wer.reference_words
        totals["ex"] += wer.exact_words
    return RecognitionAggregate(
        data_kind,
        len(pairs),
        totals["ue"],
        totals["ur"],
        totals["le"],
        totals["lr"],
        totals["we"],
        totals["wr"],
        totals["ex"],
    )


# -- S6 §12 report ----------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _summary_block(summary: ScoringSummary) -> list[str]:
    out = [
        f"- chunk-level word-position accuracy: {_pct(summary.accuracy)}",
        f"- coverage: {_pct(summary.coverage)}; confirmed-only accuracy: "
        f"{_pct(summary.confirmed_only_accuracy)} (always shown with coverage)",
        f"- uncertain rate: {_pct(summary.uncertain_rate)}",
        f"- false-confirmation rate (non-ambiguous): {_pct(summary.false_confirmation_rate)}",
        f"- scored points: {summary.scored}; confirmed: {summary.confirmed}",
        "- full breakdown:",
    ]
    out += [f"  - {line}" for line in summary.lines()[2:]]
    return out


def render_e0_report(
    record: RunRecord,
    *,
    headline: ScoringSummary | None,
    headline_missing_reason: str | None,
    clip_end: ScoringSummary | None,
    pairs: Sequence[PairRow],
    off_passage: OffPassageSummary | None,
    recognition: RecognitionAggregate | None,
    timing_lines: Sequence[str],
    grouped: Mapping[str, GroupedRate],
) -> str:
    """Markdown report in the S6 §12 section order. Verdicts come from ``record`` only."""
    if headline is None and not headline_missing_reason:
        raise EvaluationError("say why the headline was not computed")
    if record.data_kind is None:
        raise EvaluationError("training smoke tests use TrainingSmokeReport, not this report")
    for name, summary in (("headline", headline), ("clip-end", clip_end)):
        if summary is not None and summary.data_kind is not record.data_kind:
            raise EvaluationError(f"{name} data kind differs from the record's")
    d = record.data
    lines = [
        f"# E0 report: {record.run_id}",
        "",
        "## 1. Header",
        f"- **{record.label}**",
        f"- data kind: {record.data_kind.value}; purpose: {record.purpose.value}",
        f"- model: {record.model.model_id} @ {record.model.revision} ({record.model.licence_ref})",
        f"- configuration hash: {record.config_hash or 'not frozen'}",
        f"- split: {d.split}; reciters: {list(d.reciters)}; clips: {d.clip_count}",
        f"- audio licence status: {d.audio_licence_status}",
        f"- manual annotation set: {d.annotation_sha256 or 'none'}",
        f"- hardware: {record.hardware}",
    ]
    if record.purpose.value == "FROZEN_TEST":
        lines.append("- Muaalem expert test, 4 reciters: not product accuracy")
    lines += ["", "## 2. Primary headline (manual reference)"]
    if headline is None:
        lines.append(f"Not computed: {headline_missing_reason}")
    else:
        lines.append(f"- scoring parameters: {dict(headline.parameters)}")
        lines += _summary_block(headline)
    lines += ["", f"### Secondary: T1 clip-end ({DATASET_REFERENCE_LABEL})"]
    lines += _summary_block(clip_end) if clip_end else ["Not computed."]
    lines += ["", "## 3. Identical Ayahs (D-027; separate; not in the headline)"]
    if pairs:
        lines += ["| pair | points | correct abstention | violations |", "|---|---|---|---|"]
        lines += [
            f"| {r.pair} | {r.points} | {_pct(r.correct_abstention_rate)} | {r.violations} |"
            for r in pairs
        ]
        total = sum(r.violations for r in pairs)
        lines.append(f"D-027 safety: {'PASS' if total == 0 else 'FAIL'} ({total} violations)")
    else:
        lines.append("No identical-Ayah points.")
    lines += ["", "## 4. T2", "Not run in E0 (needs stream audio and S6 Q4)."]
    lines += ["", "## 5. T3 off-passage"]
    if off_passage:
        lines.append(
            f"- negatives: {off_passage.negatives}; false-confirmation rate: "
            f"{_pct(off_passage.false_confirmation_rate)}; rejected: "
            f"{_pct(off_passage.rate(OffPassageOutcome.REJECTED))}; failures: "
            f"{_pct(off_passage.rate(OffPassageOutcome.FAILED))}; skipped (no safe negative): "
            f"{off_passage.skipped_without_negative}"
        )
    else:
        lines.append("Not computed.")
    lines += ["", "## 6. Timing (offline; partial, not D-026 end-to-end latency)"]
    lines += [f"- {t}" for t in timing_lines] or ["Not measured."]
    lines += ["", "## 7. Grouped tables"]
    for name, g in grouped.items():
        lines.append(
            f"- {name}: micro {_pct(g.micro)}, macro {_pct(g.macro)}, worst {g.worst.group} "
            f"{_pct(g.worst.rate)} (n={g.units}{', small sample' if g.small_sample else ''})"
        )
        for row in g.groups:
            small = ", small sample" if row.small_sample else ""
            lines.append(f"  - {row.group}: {_pct(row.rate)} (n={row.units}{small})")
    if not grouped:
        lines.append("None.")
    lines += ["", f"## 8. Recognition ({DIAGNOSTIC_LABEL})"]
    if recognition:
        lines.append(
            f"- CER {_pct(recognition.cer)}, LER {_pct(recognition.ler)}, WER "
            f"{_pct(recognition.wer)}, exact words {_pct(recognition.exact_word_accuracy)} "
            f"over {recognition.clips} clips"
        )
    else:
        lines.append("Not computed.")
    lines += [
        "",
        "## 9. Statement against targets",
        f"- 85% position accuracy: {record.accuracy_target.verdict.value} "
        f"({record.accuracy_target.reason})",
        f"- D-026 latency: {record.latency_target.verdict.value} ({record.latency_target.reason})",
    ]
    if record.limitations:
        lines += ["", "## Limitations"] + [f"- {item}" for item in record.limitations]
    return "\n".join(lines) + "\n"
