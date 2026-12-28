"""Word tracker (Implementation Phase 1, milestone A4).

Implements ``WordTracker`` / ``TrackingSession`` (``ml/tracking/contracts.py``):
alignment hypotheses in, one ``TrackingDecision`` per chunk out. It depends only
on ``AlignmentHypotheses`` and the frozen passage, never on a recognition model
or on how the aligner works inside.

Decision order for one update:
1. A candidate path exists, and the newest audio completed a matched word. If
   there is no candidate:
   - no words were evaluated (silence, or a word still being heard): ``WAITING``;
   - words were evaluated but matched nothing: ``UNCERTAIN`` (``NO_CANDIDATE``),
     or ``OFF_PASSAGE`` once the off-passage share stays high for
     ``off_passage_updates`` updates in a row.
2. ``D-027`` identical Ayahs: if the best path covers a repeated-Ayah copy, it
   must carry ``FOLLOWING_AYAH`` or ``SAME_BREATH_PRECEDING`` evidence, and beat
   the best path through every other copy (with a different end) by
   ``min_repeat_margin``. Otherwise ``UNCERTAIN`` (``IDENTICAL_AYAH_UNRESOLVED``).
   Continuity with the stored position is never evidence, and a copy is never
   shown first and corrected later.
3. Confidence ``min_score`` (τ) and margin ``min_margin`` (μ) to the best
   candidate with a different end; stricter values for skips and for large
   jumps from the last valid position. L2 (``D-054``, off unless
   ``normalised_min_mean`` is set) may replace τ for ordinary candidates only.
4. A word that matched poorly (substitution) is passed only when at least
   ``resync_words`` matched words follow it (design §4.4 step 5).
5. Otherwise the best end position is confirmed: ``POSITION_AVAILABLE``.

``D-006``: every other status keeps the last valid position and word ID. Only
``POSITION_AVAILABLE`` moves the highlight; a restart may move it back.
``PAUSED`` comes only from ``pause()`` (``D-033``).

What a confirmed position means: the newest recognised words line up with the
passage there. It is not a judgement of recitation quality or proficiency
(``D-007``), and scores are uncalibrated (``score_calibrated`` is false).
Every threshold here is an untuned placeholder (design §4.4).
"""

from __future__ import annotations

from dataclasses import dataclass

from ml.data.quran_passages import AssembledPassage
from ml.tracking.contracts import (
    AlignmentAnchor,
    AlignmentCandidate,
    AlignmentHypotheses,
    ComponentInfo,
    ContractViolation,
    TrackingDecision,
    TrackingEventDetail,
    check_decision_against_passage,
    check_hypotheses_within_passage,
)
from ml.tracking.identical_ayahs import IdenticalAyahIndex, build_identical_ayah_index
from ml.tracking.vocabulary import (
    AudioActivity,
    ErrorCode,
    EvidenceKind,
    TrackingEvent,
    TrackingStatus,
    UncertaintyReason,
)

TRACKER_COMPONENT = ComponentInfo(component_id="passage-word-tracker", version="a4.2")

_FAILURE_STATUSES = frozenset({TrackingStatus.INVALID_AUDIO, TrackingStatus.PROCESSING_ERROR})
_REPEAT_EVIDENCE = frozenset({EvidenceKind.FOLLOWING_AYAH, EvidenceKind.SAME_BREATH_PRECEDING})


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Tracker thresholds (uncalibrated score units). Untuned placeholders."""

    min_score: float = 2.0
    min_margin: float = 1.0
    min_repeat_margin: float = 2.0
    skip_min_score: float = 2.5
    skip_min_margin: float = 1.5
    jump_words: int = 40
    jump_min_score: float = 3.0
    resync_words: int = 2
    off_passage_ratio: float = 0.75
    off_passage_updates: int = 2
    # L2 (D-054), off by default: evidence-normalised confirmation. When
    # ``normalised_min_mean`` is set, an ordinary candidate (no skip, no large jump,
    # no identical-Ayah copy) below ``min_score`` may still be confirmed when its
    # score is at least ``normalised_min_score`` and its mean credit per covered
    # word (score / covered words) is at least ``normalised_min_mean``. Margins,
    # skip, jump and D-027 thresholds are unchanged.
    normalised_min_mean: float | None = None
    normalised_min_score: float = 0.0

    def __post_init__(self) -> None:
        for name in ("min_score", "min_margin", "skip_min_score", "jump_min_score"):
            if getattr(self, name) < 0:
                raise ContractViolation(f"{name} must be >= 0")
        if self.min_repeat_margin <= self.min_margin:
            raise ContractViolation("min_repeat_margin must be stricter than min_margin (D-027)")
        if self.skip_min_score < self.min_score or self.skip_min_margin < self.min_margin:
            raise ContractViolation("skip thresholds must be at least as strict as the normal ones")
        if self.jump_min_score < self.min_score:
            raise ContractViolation("jump_min_score must be at least min_score")
        for name in ("jump_words", "resync_words", "off_passage_updates"):
            if getattr(self, name) < 1:
                raise ContractViolation(f"{name} must be >= 1")
        if not 0.0 < self.off_passage_ratio <= 1.0:
            raise ContractViolation("off_passage_ratio must be in (0, 1]")
        if self.normalised_min_mean is not None:
            if not 0.0 < self.normalised_min_mean <= 1.0:
                raise ContractViolation("normalised_min_mean must be in (0, 1]")
            if not 0.0 < self.normalised_min_score <= self.min_score:
                raise ContractViolation("normalised_min_score must be in (0, min_score]")


class PassageWordTracker:
    """``WordTracker`` that applies thresholds, ``D-006`` and ``D-027``."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()

    @property
    def component(self) -> ComponentInfo:
        return TRACKER_COMPONENT

    def start(
        self, passage: AssembledPassage, *, resume_from_position: int | None = None
    ) -> PassageTrackingSession:
        return PassageTrackingSession(passage, self.config, resume_from_position)


class PassageTrackingSession:
    """Per-session tracker state for one passage."""

    def __init__(
        self,
        passage: AssembledPassage,
        config: TrackerConfig,
        resume_from_position: int | None = None,
    ) -> None:
        if resume_from_position is not None and not (
            isinstance(resume_from_position, int)
            and not isinstance(resume_from_position, bool)
            and 0 <= resume_from_position < passage.total_words
        ):
            raise ContractViolation("resume_from_position must be a position inside the passage")
        self.passage = passage
        self.config = config
        self.repeats: IdenticalAyahIndex = build_identical_ayah_index(passage)
        # A resumed position is a highlight to keep, never evidence (A1 §3.5).
        self._last_valid = resume_from_position
        self._status = TrackingStatus.WAITING
        self._paused = False
        self._pause_boundary = False
        self._recitation_started = False
        self._last_sequence: int | None = None
        self._off_streak = 0

    # -- state ------------------------------------------------------------------------

    @property
    def last_valid_position(self) -> int | None:
        return self._last_valid

    @property
    def current_status(self) -> TrackingStatus:
        return self._status

    def anchor(self) -> AlignmentAnchor:
        return AlignmentAnchor(
            last_valid_position=self._last_valid,
            recitation_started=self._recitation_started,
            pause_boundary=self._pause_boundary,
        )

    def pause(self) -> None:
        if self._paused:
            raise ContractViolation("the session is already paused")
        self._paused = True
        self._status = TrackingStatus.PAUSED

    def resume(self) -> None:
        if not self._paused:
            raise ContractViolation("the session is not paused")
        self._paused = False
        self._pause_boundary = True
        self._status = TrackingStatus.WAITING

    # -- updates ------------------------------------------------------------------------

    def update(self, hypotheses: AlignmentHypotheses) -> TrackingDecision:
        if not isinstance(hypotheses, AlignmentHypotheses):
            raise ContractViolation("update() needs AlignmentHypotheses")
        if self._paused:
            raise ContractViolation("no audio is processed while paused; call resume() first")
        violations = check_hypotheses_within_passage(hypotheses, self.passage)
        if violations:
            raise ContractViolation("; ".join(violations))
        self._check_sequence(hypotheses.sequence_number)
        self._pause_boundary = False
        if hypotheses.audio_activity is AudioActivity.SPEECH:
            self._recitation_started = True
        decision = self._decide(hypotheses)
        self._status = decision.status
        return decision

    def record_failure(
        self, sequence_number: int, status: TrackingStatus, error_code: ErrorCode
    ) -> TrackingDecision:
        if status not in _FAILURE_STATUSES:
            raise ContractViolation("record_failure() takes INVALID_AUDIO or PROCESSING_ERROR")
        self._check_sequence(sequence_number)
        decision = self._retain(sequence_number, status, error_code=error_code)
        self._status = status
        return decision

    def _check_sequence(self, sequence_number: int) -> None:
        if not isinstance(sequence_number, int) or isinstance(sequence_number, bool):
            raise ContractViolation("sequence_number must be an int")
        if self._last_sequence is not None and sequence_number <= self._last_sequence:
            raise ContractViolation("sequence numbers must increase")
        self._last_sequence = sequence_number

    # -- decision -----------------------------------------------------------------------

    def _decide(self, h: AlignmentHypotheses) -> TrackingDecision:
        seq = h.sequence_number
        if not h.candidates:
            if h.off_passage_score is None:
                return self._retain(seq, TrackingStatus.WAITING)
            return self._not_confirmed(h, UncertaintyReason.NO_CANDIDATE, None)

        cfg = self.config
        best = h.candidates[0]
        repeat_copies = self._covered_copies(best)
        if repeat_copies:
            if not best.evidence & _REPEAT_EVIDENCE:
                return self._not_confirmed(h, UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED, best)
            repeat_margin = self._repeat_margin(h, best, repeat_copies)
            if (
                best.score < cfg.min_score
                or (h.margin_to_runner_up is not None and h.margin_to_runner_up < cfg.min_margin)
                or (repeat_margin is not None and repeat_margin < cfg.min_repeat_margin)
            ):
                return self._not_confirmed(h, UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED, best)

        skipping = EvidenceKind.SKIP in best.evidence
        jump = (
            self._last_valid is not None
            and abs(best.end_position - self._last_valid) > cfg.jump_words
        )
        needed_score = max(
            cfg.min_score,
            cfg.skip_min_score if skipping else cfg.min_score,
            cfg.jump_min_score if jump else cfg.min_score,
        )
        needed_margin = cfg.skip_min_margin if skipping else cfg.min_margin
        if best.score < needed_score and not (
            needed_score == cfg.min_score and not repeat_copies and self._normalised_ok(best)
        ):
            return self._not_confirmed(h, UncertaintyReason.LOW_CONFIDENCE, best)
        if h.margin_to_runner_up is not None and h.margin_to_runner_up < needed_margin:
            return self._not_confirmed(h, UncertaintyReason.LOW_MARGIN, best)

        low_match = self._low_match_positions(best)
        if low_match:
            after = [p for p in best.covered_positions if p > max(low_match)]
            if len(after) < cfg.resync_words:
                return self._not_confirmed(h, UncertaintyReason.LOW_CONFIDENCE, best)

        return self._confirm(h, best, repeat_copies, low_match)

    def _normalised_ok(self, candidate: AlignmentCandidate) -> bool:
        """L2 (D-054): mean credit per covered word is high enough (off if unset)."""
        cfg = self.config
        if cfg.normalised_min_mean is None or candidate.score < cfg.normalised_min_score:
            return False
        return candidate.score / len(candidate.covered_positions) >= cfg.normalised_min_mean

    def _covered_copies(self, candidate: AlignmentCandidate) -> set[tuple[int, int]]:
        found = {self.repeats.copy_at(p) for p in candidate.covered_positions}
        found.discard(None)
        return found  # type: ignore[return-value]

    def _repeat_margin(
        self,
        h: AlignmentHypotheses,
        best: AlignmentCandidate,
        copies: set[tuple[int, int]],
    ) -> float | None:
        """Gap to the best path that places the audio in another copy (``None``: no rival).

        A rival, for a group the best path touches, is a candidate with a different
        end that either covers a copy the best path does not cover, or attributes its
        newest words to a different copy than the best path does. The second case
        matters when the best path's lead-in already covers the other copy (e.g. a
        same-breath 109:3 → 109:4 → 109:5): a restart into 109:3 is still a rival.
        """
        covered = set(best.covered_positions)
        groups = {g for g, _ in copies}
        uncovered: set[int] = set()
        for group_index in groups:
            for copy in self.repeats.groups[group_index].copies:
                if not covered & set(copy.positions):
                    uncovered.update(copy.positions)
        claimed = {g: self._claimed_copy(best, g) for g in groups}
        scores = [
            c.score
            for c in h.candidates[1:]
            if c.end_position != best.end_position
            and (
                uncovered & set(c.covered_positions)
                or any(
                    (other := self._claimed_copy(c, g)) is not None and other != claimed[g]
                    for g in groups
                )
            )
        ]
        return best.score - max(scores) if scores else None

    def _claimed_copy(self, candidate: AlignmentCandidate, group_index: int) -> int | None:
        """The copy of a group that a candidate's newest words belong to, if any.

        The copy containing the end position; otherwise the covered copy that ends
        nearest before the end position (the path has just left it).
        """
        end = candidate.end_position
        group = self.repeats.groups[group_index]
        covered = set(candidate.covered_positions)
        best_index: int | None = None
        best_last = -1
        for index, copy in enumerate(group.copies):
            if copy.contains(end):
                return index
            if copy.last_position < end and covered & set(copy.positions):
                if copy.last_position > best_last:
                    best_index, best_last = index, copy.last_position
        return best_index

    def _low_match_positions(self, candidate: AlignmentCandidate) -> list[int]:
        """Positions the path passed with a poor match (neither matched nor skipped)."""
        covered = set(candidate.covered_positions)
        skipped = set(candidate.skipped_positions)
        first = min(covered)
        return [
            p for p in range(first, candidate.end_position) if p not in covered and p not in skipped
        ]

    # -- decision builders --------------------------------------------------------------------

    def _confirm(
        self,
        h: AlignmentHypotheses,
        best: AlignmentCandidate,
        repeat_copies: set[tuple[int, int]],
        low_match: list[int],
    ) -> TrackingDecision:
        previous = self._last_valid
        position = best.end_position
        events: list[TrackingEvent] = []
        details: list[TrackingEventDetail] = []
        ids = self.passage.position_to_word_id
        if EvidenceKind.RESTART in best.evidence and previous is not None and position < previous:
            events.append(TrackingEvent.RESTART)
            details.append(
                TrackingEventDetail(
                    TrackingEvent.RESTART,
                    (position,),
                    (ids[position],),
                    from_position=previous,
                    from_word_id=ids[previous],
                )
            )
        newly_passed = range((previous + 1) if previous is not None else 0, position + 1)
        skipped_now = sorted(set(best.skipped_positions) & set(newly_passed))
        if skipped_now:
            events.append(TrackingEvent.SKIP_DETECTED)
            details.append(
                TrackingEventDetail(
                    TrackingEvent.SKIP_DETECTED,
                    tuple(skipped_now),
                    tuple(ids[p] for p in skipped_now),
                )
            )
        low_now = sorted(set(low_match) & set(newly_passed))
        if low_now:
            events.append(TrackingEvent.LOW_MATCH_WORD)
            details.append(
                TrackingEventDetail(
                    TrackingEvent.LOW_MATCH_WORD,
                    tuple(low_now),
                    tuple(ids[p] for p in low_now),
                )
            )
        if repeat_copies and any(
            previous is None or previous < self.repeats.copy(g, c).first_position
            for g, c in repeat_copies
        ):
            events.append(TrackingEvent.AMBIGUITY_RESOLVED)

        word_id = self.passage.position_to_word_id[position]
        self._last_valid = position
        self._off_streak = 0
        decision = TrackingDecision(
            sequence_number=h.sequence_number,
            status=TrackingStatus.POSITION_AVAILABLE,
            position=position,
            word_id=word_id,
            last_valid_position=position,
            last_valid_word_id=word_id,
            score=best.score,
            score_calibrated=False,
            events=tuple(events),
            event_details=tuple(details),
        )
        self._verify(decision)
        return decision

    def _not_confirmed(
        self,
        h: AlignmentHypotheses,
        reason: UncertaintyReason,
        best: AlignmentCandidate | None,
    ) -> TrackingDecision:
        off = h.off_passage_score
        if off is not None and off >= self.config.off_passage_ratio:
            self._off_streak += 1
        else:
            self._off_streak = 0
        if self._off_streak >= self.config.off_passage_updates:
            return self._retain(h.sequence_number, TrackingStatus.OFF_PASSAGE)
        return self._retain(
            h.sequence_number,
            TrackingStatus.UNCERTAIN,
            reason=reason,
            score=best.score if best is not None else None,
        )

    def _retain(
        self,
        sequence_number: int,
        status: TrackingStatus,
        *,
        reason: UncertaintyReason | None = None,
        error_code: ErrorCode | None = None,
        score: float | None = None,
    ) -> TrackingDecision:
        """A non-confirming decision: the last valid highlight is kept (``D-006``)."""
        last = self._last_valid
        decision = TrackingDecision(
            sequence_number=sequence_number,
            status=status,
            position=None,
            word_id=None,
            last_valid_position=last,
            last_valid_word_id=self.passage.position_to_word_id[last] if last is not None else None,
            score=score,
            score_calibrated=False,
            uncertainty_reason=reason,
            error_code=error_code,
        )
        self._verify(decision)
        return decision

    def _verify(self, decision: TrackingDecision) -> None:
        violations = check_decision_against_passage(decision, self.passage)
        if violations:
            raise ContractViolation("; ".join(violations))
