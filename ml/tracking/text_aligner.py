"""Text-token passage aligner (Implementation Phase 1, milestone A4).

Implements ``PassageAligner`` / ``AlignmentSession`` (``ml/tracking/contracts.py``)
for providers that emit text tokens. It is the approach-E / E1-abl family of
``docs/ACOUSTIC_MODEL_EXPERIMENT_DESIGN.md``: local edit-distance alignment over
normalised letters. The frame-posterior aligner of Implementation Phase 2 will
implement the same interface.

Algorithm (one ``update``):
1. Add the result's tokens to the session's ``TokenStream`` and rebuild the
   recognised words. Only complete words are aligned.
2. If no complete word was added or revised, return no candidates and no
   off-passage score: the tracker then reports ``WAITING``.
3. Align the newest ``context_words`` recognised words against **every**
   position of the passage with a word-level dynamic programme (vectorised with
   NumPy). Each recognised word either matches a passage word (score from the
   letter similarity of the two matching texts), or is an insertion (speech not
   in the passage). Arcs between consecutive recognised words:
   - continue to the next passage word;
   - skip ``1..max_skip_words`` passage words (penalty per word);
   - restart: go back up to ``max_back_words`` words, or up to
     ``max_restart_words`` words to an Ayah start (penalty). A longer jump has
     no arc: it needs fresh evidence from a new path;
   - start a new path anywhere (local alignment).
4. Candidates are paths whose newest recognised word matches its passage word
   (similarity >= ``word_match_threshold``). ``end_position`` is that word.

Search window: the whole passage is searched and the entry cost is the same
everywhere, so ``AlignmentAnchor.last_valid_position`` never changes a score.
It is not evidence (``D-027``); no copy of a repeated Ayah is ever pruned.

``D-027`` (identical Ayahs, ``identical_ayahs.py``):
- Across a pause (``NO_SPEECH``, a deliberate user pause, or a timing gap), a
  path may not move into a repeated-Ayah copy from outside that copy. Entering
  the copy after a pause is a fresh entry, which costs the same for every copy.
  So preceding words before a pause never favour one copy (U2).
- ``FOLLOWING_AYAH`` evidence: the path continues, word by word, from the copy
  into the words that distinguish it from the other copies (pauses allowed).
- ``SAME_BREATH_PRECEDING`` evidence: the distinguishing words before the copy
  are each matched on their own similarity, and lead into the copy along
  consecutive passage words with no pause (conditions 2a-2b; the absence of a
  pause alone never sets it, 2c).
- These flags are set only when every repeated copy on the path is resolved
  that way. When the best path covers a copy, the best path through each other
  copy (with a different end) is always added as a competitor.

Scores are uncalibrated: a perfectly matched word adds 1.0, so a score is
roughly "words of evidence minus penalties". Every threshold and penalty in
``AlignerConfig`` is an untuned placeholder; the design says good values are
UNKNOWN until tuned on validation data (§4.4). Passing scripted tests does not
show that real recitation can be recognised.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import numpy as np

from ml.data.quran_passages import AssembledPassage
from ml.tracking.contracts import (
    AlignmentAnchor,
    AlignmentCandidate,
    AlignmentHypotheses,
    ComponentInfo,
    ContractViolation,
    ProviderCapabilities,
    RecognitionResult,
)
from ml.tracking.identical_ayahs import (
    AyahCopy,
    IdenticalAyahIndex,
    build_identical_ayah_index,
)
from ml.tracking.text_matching import (
    MATCHABLE_UNIT_TYPES,
    RecognisedWord,
    TokenStream,
    similarity,
)
from ml.tracking.vocabulary import AudioActivity, EvidenceKind, RecognitionStatus

ALIGNER_COMPONENT = ComponentInfo(component_id="text-token-aligner", version="a4.1")

_MOVE_CONT = 0
_MOVE_ENTRY = 1
_MOVE_SKIP = 2
_MOVE_RESTART = 3
_MOVE_INSERT = 4
_ALIGNED_MOVES = frozenset({_MOVE_CONT, _MOVE_ENTRY, _MOVE_SKIP, _MOVE_RESTART})


@dataclass(frozen=True, slots=True)
class AlignerConfig:
    """Aligner parameters. All values are untuned placeholders (design §4.4)."""

    context_words: int = 12
    word_match_threshold: float = 0.7
    max_skip_words: int = 3
    max_back_words: int = 8
    max_restart_words: int = 30
    skip_penalty: float = 0.6
    restart_penalty: float = 1.0
    insert_penalty: float = 0.7
    entry_penalty: float = 0.0
    pause_gap_ms: int = 400
    max_candidates: int = 5
    off_passage_window: int = 4

    def __post_init__(self) -> None:
        for name in ("context_words", "max_candidates", "off_passage_window", "pause_gap_ms"):
            if getattr(self, name) < 1:
                raise ContractViolation(f"{name} must be >= 1")
        for name in ("max_skip_words", "max_back_words"):
            if getattr(self, name) < 0:
                raise ContractViolation(f"{name} must be >= 0")
        if self.max_restart_words < self.max_back_words:
            raise ContractViolation("max_restart_words must be >= max_back_words")
        if not 0.5 < self.word_match_threshold <= 1.0:
            raise ContractViolation("word_match_threshold must be in (0.5, 1]")
        for name in ("skip_penalty", "restart_penalty", "insert_penalty", "entry_penalty"):
            if getattr(self, name) < 0:
                raise ContractViolation(f"{name} must be >= 0")


@dataclass(frozen=True, slots=True)
class _Step:
    row: int
    position: int
    move: int
    source: int


@dataclass(slots=True)
class _Lattice:
    score: np.ndarray
    move: np.ndarray
    source: np.ndarray
    sims: np.ndarray
    words: list[RecognisedWord]
    pause_before: list[bool] = field(default_factory=list)


class TextTokenAligner:
    """``PassageAligner`` for text-token providers (``CHAR``, ``WORD``, ``SUBWORD``)."""

    def __init__(self, config: AlignerConfig | None = None) -> None:
        self.config = config or AlignerConfig()

    @property
    def component(self) -> ComponentInfo:
        return ALIGNER_COMPONENT

    def accepts(self, capabilities: ProviderCapabilities) -> bool:
        return capabilities.emits_tokens and capabilities.unit_type in MATCHABLE_UNIT_TYPES

    def start(self, passage: AssembledPassage) -> TextAlignmentSession:
        return TextAlignmentSession(passage, self.config)


class TextAlignmentSession:
    """Per-session state of the text-token aligner for one passage."""

    def __init__(self, passage: AssembledPassage, config: AlignerConfig) -> None:
        if passage.total_words < 1 or len(passage.words) != passage.total_words:
            raise ContractViolation("passage has no words")
        self.passage = passage
        self.config = config
        self.repeats: IdenticalAyahIndex = build_identical_ayah_index(passage)
        self._norms = [word.text_norm for word in passage.words]
        unique = sorted(set(self._norms))
        self._unique_norms = unique
        lookup = {norm: index for index, norm in enumerate(unique)}
        self._norm_index = np.array([lookup[n] for n in self._norms], dtype=np.int64)
        self._sim_cache: dict[str, np.ndarray] = {}
        starts = np.zeros(passage.total_words, dtype=bool)
        previous_ayah = None
        for word in passage.words:
            if word.ayah_id != previous_ayah:
                starts[word.passage_word_index] = True
                previous_ayah = word.ayah_id
        self._ayah_start = starts
        self._stream: TokenStream | None = None
        self._evaluated: tuple[tuple[str, bool], ...] | None = None
        self._last_sequence: int | None = None
        self._closed = False

    # -- public API -----------------------------------------------------------

    def update(self, result: RecognitionResult, anchor: AlignmentAnchor) -> AlignmentHypotheses:
        started = time.perf_counter()
        self._check_update(result, anchor)
        if anchor.pause_boundary and self._stream is not None:
            self._stream.mark_pause()

        if result.status is RecognitionStatus.NO_SPEECH:
            if self._stream is not None:
                self._stream.mark_pause()
            activity = AudioActivity.NO_SPEECH
        elif result.tokens:
            activity = AudioActivity.SPEECH
        else:
            activity = AudioActivity.UNKNOWN

        if result.tokens:
            if self._stream is None:
                self._stream = TokenStream(result.tokens[0].unit_type, self.config.pause_gap_ms)
                if anchor.pause_boundary:
                    self._stream.mark_pause()
            self._stream.apply(result.tokens, result.replaces_from_ms)
        elif result.replaces_from_ms is not None and self._stream is not None:
            self._stream.apply((), result.replaces_from_ms)

        complete = self._complete_words()
        signature = tuple((w.norm, w.pause_before) for w in complete)
        if not complete or signature == self._evaluated:
            return self._hypotheses(result, activity, (), None, started)
        self._evaluated = signature

        context = complete[-self.config.context_words :]
        lattice = self._align(context)
        candidates = self._candidates(lattice)
        off_score = self._off_passage_score(lattice)
        return self._hypotheses(result, activity, candidates, off_score, started)

    def close(self) -> None:
        """Discard all recognised text held for this session."""
        self._stream = None
        self._evaluated = None
        self._sim_cache.clear()
        self._closed = True

    # -- input handling ---------------------------------------------------------

    def _check_update(self, result: RecognitionResult, anchor: AlignmentAnchor) -> None:
        if self._closed:
            raise ContractViolation("alignment session is closed")
        if not isinstance(result, RecognitionResult) or not isinstance(anchor, AlignmentAnchor):
            raise ContractViolation("update() needs a RecognitionResult and an AlignmentAnchor")
        if result.status in (RecognitionStatus.ERROR, RecognitionStatus.INVALID_AUDIO):
            raise ContractViolation(
                "failed recognition results are reported with record_failure(), not aligned"
            )
        if self._last_sequence is not None and result.sequence_number <= self._last_sequence:
            raise ContractViolation("sequence numbers must increase")
        self._last_sequence = result.sequence_number

    def _complete_words(self) -> list[RecognisedWord]:
        if self._stream is None:
            return []
        return [word for word in self._stream.words() if word.complete]

    # -- similarity -----------------------------------------------------------------

    def _similarities(self, norm: str) -> np.ndarray:
        cached = self._sim_cache.get(norm)
        if cached is None:
            per_unique = np.array([similarity(norm, u) for u in self._unique_norms])
            cached = per_unique[self._norm_index]
            self._sim_cache[norm] = cached
        return cached

    def _contribution(self, word: RecognisedWord, sims: np.ndarray) -> np.ndarray:
        values = (sims - 0.5) / 0.5
        if word.confidence is not None:
            values = np.where(values > 0, values * word.confidence, values)
        return values

    # -- dynamic programme -----------------------------------------------------------

    def _align(self, words: list[RecognisedWord]) -> _Lattice:
        cfg = self.config
        total = self.passage.total_words
        rows = len(words)
        positions = np.arange(total)
        sims = np.vstack([self._similarities(w.norm) for w in words])
        contrib = np.vstack([self._contribution(w, sims[r]) for r, w in enumerate(words)])
        score = np.full((rows, total), -np.inf)
        move = np.full((rows, total), _MOVE_ENTRY, dtype=np.int8)
        source = np.full((rows, total), -1, dtype=np.int64)
        pause_before = [w.pause_before for w in words]

        score[0] = contrib[0] - cfg.entry_penalty
        for r in range(1, rows):
            prev = score[r - 1]
            options = [
                self._arc(prev, contrib[r], positions - 1, 0.0, _MOVE_CONT),
                (contrib[r] - cfg.entry_penalty, _MOVE_ENTRY, np.full(total, -1)),
            ]
            for skip in range(1, cfg.max_skip_words + 1):
                options.append(
                    self._arc(
                        prev,
                        contrib[r],
                        positions - 1 - skip,
                        cfg.skip_penalty * skip,
                        _MOVE_SKIP,
                    )
                )
            for back in range(0, cfg.max_back_words + 1):
                options.append(
                    self._arc(
                        prev,
                        contrib[r],
                        positions + back,
                        cfg.restart_penalty,
                        _MOVE_RESTART,
                    )
                )
            for back in range(cfg.max_back_words + 1, cfg.max_restart_words + 1):
                # Longer restarts may only land on an Ayah start (design §4.4, back arc).
                src = np.where(self._ayah_start, positions + back, -1)
                options.append(self._arc(prev, contrib[r], src, cfg.restart_penalty, _MOVE_RESTART))
            options.append(self._arc(prev, None, positions, cfg.insert_penalty, _MOVE_INSERT))

            values = np.vstack([o[0] for o in options])
            best = np.argmax(values, axis=0)
            score[r] = values[best, positions]
            move[r] = np.array([o[1] for o in options], dtype=np.int8)[best]
            source[r] = np.vstack([o[2] for o in options])[best, positions]
        return _Lattice(score, move, source, sims, words, pause_before)

    def _arc(
        self,
        prev: np.ndarray,
        contrib: np.ndarray | None,
        src: np.ndarray,
        penalty: float,
        code: int,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Scores for one arc type: ``prev[src[p]] + contrib[p] - penalty`` for each target ``p``.

        ``contrib`` is ``None`` for an insertion (the word matches no passage word).
        """
        total = len(prev)
        valid = (src >= 0) & (src < total)
        values = np.full(total, -np.inf)
        values[valid] = prev[src[valid]]
        values = values - penalty
        if contrib is not None:
            values = values + contrib
        return values, code, np.where(valid, src, -1)

    def _backtrack(self, lattice: _Lattice, end: int) -> list[_Step]:
        steps: list[_Step] = []
        row, position = len(lattice.words) - 1, end
        while row >= 0:
            code = int(lattice.move[row, position])
            src = int(lattice.source[row, position])
            steps.append(_Step(row, position, code, src))
            if code == _MOVE_ENTRY or row == 0:
                break
            position = src
            row -= 1
        steps.reverse()
        return steps

    # -- candidates ---------------------------------------------------------------------

    def _candidates(self, lattice: _Lattice) -> tuple[AlignmentCandidate, ...]:
        last = len(lattice.words) - 1
        final = lattice.score[last]
        threshold = self.config.word_match_threshold
        matched = (
            np.isin(lattice.move[last], list(_ALIGNED_MOVES))
            & (lattice.sims[last] >= threshold)
            & np.isfinite(final)
        )
        if not matched.any():
            return ()
        ranked = [int(p) for p in np.argsort(-np.where(matched, final, -np.inf), kind="stable")]
        ranked = [p for p in ranked if matched[p]]

        chosen: dict[int, AlignmentCandidate] = {}
        for position in ranked[: self.config.max_candidates]:
            candidate = self._candidate(lattice, position)
            if candidate is not None:
                chosen[position] = candidate
        if chosen:
            best = max(chosen.values(), key=lambda c: c.score)
            for competitor in self._other_copy_competitors(lattice, best, matched):
                existing = chosen.get(competitor.end_position)
                if existing is None or competitor.score > existing.score:
                    chosen[competitor.end_position] = competitor
        return tuple(sorted(chosen.values(), key=lambda c: (-c.score, c.end_position)))

    def _other_copy_competitors(
        self,
        lattice: _Lattice,
        best: AlignmentCandidate,
        matched: np.ndarray,
    ) -> list[AlignmentCandidate]:
        """The best path through every other copy of each repeated Ayah ``best`` covers.

        ``D-027``: context before the pause that precedes a copy cannot tell the
        copies apart. Each rival is therefore credited with the same such
        context as ``best`` (never less than its own raw score), so the score
        gap between ``best`` and a rival counts only admissible evidence: the
        copy itself, same-breath preceding words and following words.
        """
        covered = set(best.covered_positions)
        best_steps = self._backtrack(lattice, best.end_position)
        touched_groups = {
            self.repeats.copy_at(p)[0] for p in covered if self.repeats.copy_at(p) is not None
        }
        competitors: list[AlignmentCandidate] = []
        reach = len(lattice.words) + self.config.max_skip_words
        for group_index in sorted(touched_groups):
            for copy in self.repeats.groups[group_index].copies:
                if covered & set(copy.positions):
                    continue
                window = range(copy.first_position, min(len(matched), copy.last_position + reach))
                found: AlignmentCandidate | None = None
                final = lattice.score[-1]
                for position in sorted(window, key=lambda p: (-final[p], p)):
                    if not matched[position] or position == best.end_position:
                        continue
                    candidate = self._candidate(lattice, position)
                    if candidate is not None and set(candidate.covered_positions) & set(
                        copy.positions
                    ):
                        found = candidate
                        break
                if found is None:
                    continue
                best_credit = self._inadmissible_credit(
                    lattice, best_steps, self._covered_copy_in_group(best, group_index)
                )
                rival_steps = self._backtrack(lattice, found.end_position)
                rival_admissible = found.score - self._inadmissible_credit(
                    lattice, rival_steps, copy
                )
                competitors.append(
                    replace(found, score=max(found.score, rival_admissible + best_credit))
                )
        return competitors

    def _covered_copy_in_group(self, candidate: AlignmentCandidate, group_index: int) -> AyahCopy:
        for position in reversed(candidate.covered_positions):
            location = self.repeats.copy_at(position)
            if location is not None and location[0] == group_index:
                return self.repeats.copy(*location)
        raise ContractViolation("candidate does not cover the group")

    def _inadmissible_credit(self, lattice: _Lattice, steps: list[_Step], copy: AyahCopy) -> float:
        """Path score gathered before the copy's admissible context (``D-027``).

        The admissible context starts at the copy's latest entry, extended back
        over preceding words that lead into it in the same breath (consecutive
        passage words, continue moves, no pause). Everything earlier is context
        a stored position could equally supply, so it is not evidence between
        copies.
        """
        inside = [
            i for i, s in enumerate(steps) if s.move in _ALIGNED_MOVES and copy.contains(s.position)
        ]
        if not inside:
            return 0.0
        entry = inside[-1]
        while (
            entry > 0
            and steps[entry - 1].move in _ALIGNED_MOVES
            and copy.contains(steps[entry - 1].position)
        ):
            entry -= 1
        lead = entry
        while (
            lead > 0
            and steps[lead].move == _MOVE_CONT
            and not lattice.pause_before[steps[lead].row]
            and steps[lead - 1].move in _ALIGNED_MOVES
            and steps[lead - 1].position == steps[lead].position - 1
        ):
            lead -= 1
        if lead == 0:
            return 0.0
        before = steps[lead - 1]
        return max(0.0, float(lattice.score[before.row, before.position]))

    def _candidate(self, lattice: _Lattice, end: int) -> AlignmentCandidate | None:
        steps = self._backtrack(lattice, end)
        threshold = self.config.word_match_threshold
        aligned = [s for s in steps if s.move in _ALIGNED_MOVES]
        covered = sorted(
            {s.position for s in aligned if lattice.sims[s.row, s.position] >= threshold}
        )
        if not covered or end not in covered:
            return None
        skipped: set[int] = set()
        restart_from: int | None = None
        for step in aligned:
            if step.move == _MOVE_SKIP:
                skipped.update(range(step.source + 1, step.position))
            elif step.move == _MOVE_RESTART:
                restart_from = step.source
        skipped -= set(covered)
        evidence: set[EvidenceKind] = set()
        if skipped:
            evidence.add(EvidenceKind.SKIP)
        if restart_from is not None:
            evidence.add(EvidenceKind.RESTART)
        if len(aligned) >= 2 and not skipped and restart_from is None:
            evidence.add(EvidenceKind.CONTINUOUS_PATH)
        evidence |= self._repeat_evidence(lattice, steps, set(covered))
        return AlignmentCandidate(
            end_position=end,
            score=float(lattice.score[len(lattice.words) - 1, end]),
            covered_positions=tuple(covered),
            evidence=frozenset(evidence),
            start_position=aligned[0].position,
            skipped_positions=tuple(sorted(skipped)),
            restart_from_position=restart_from,
        )

    # -- D-027 evidence ----------------------------------------------------------------------

    def _repeat_evidence(
        self, lattice: _Lattice, steps: list[_Step], covered: set[int]
    ) -> set[EvidenceKind]:
        copies = sorted({self.repeats.copy_at(p) for p in covered} - {None})
        if not copies:
            return set()
        found: set[EvidenceKind] = set()
        for group_index, copy_index in copies:
            copy = self.repeats.copy(group_index, copy_index)
            if self._has_following_evidence(lattice, steps, copy, group_index, copy_index):
                found.add(EvidenceKind.FOLLOWING_AYAH)
            elif self._has_same_breath_evidence(lattice, steps, copy, group_index, copy_index):
                found.add(EvidenceKind.SAME_BREATH_PRECEDING)
            else:
                return set()  # every repeated copy on the path must be resolved
        return found

    def _matched(self, lattice: _Lattice, step: _Step) -> bool:
        return (
            step.move in _ALIGNED_MOVES
            and lattice.sims[step.row, step.position] >= self.config.word_match_threshold
        )

    def _has_following_evidence(
        self,
        lattice: _Lattice,
        steps: list[_Step],
        copy: AyahCopy,
        group_index: int,
        copy_index: int,
    ) -> bool:
        needed = self.repeats.following_offset(group_index, copy_index)
        if needed is None:
            return False
        for index, step in enumerate(steps):
            if step.position != copy.last_position or not self._matched(lattice, step):
                continue
            run = steps[index + 1 : index + 1 + needed]
            if len(run) == needed and all(
                s.move == _MOVE_CONT
                and s.position == copy.last_position + offset
                and self._matched(lattice, s)
                for offset, s in enumerate(run, start=1)
            ):
                return True
        return False

    def _has_same_breath_evidence(
        self,
        lattice: _Lattice,
        steps: list[_Step],
        copy: AyahCopy,
        group_index: int,
        copy_index: int,
    ) -> bool:
        needed = self.repeats.preceding_offset(group_index, copy_index)
        if needed is None:
            return False
        for index, step in enumerate(steps):
            if (
                step.position != copy.first_position
                or step.move != _MOVE_CONT
                or not self._matched(lattice, step)
                or index < needed
            ):
                continue
            run = steps[index - needed : index]
            leads_in = steps[index - needed + 1 : index + 1]
            if (
                all(
                    s.position == copy.first_position - needed + offset
                    and self._matched(lattice, s)
                    for offset, s in enumerate(run)
                )
                and all(s.move == _MOVE_CONT for s in leads_in)
                and not any(lattice.pause_before[s.row] for s in leads_in)
            ):
                return True
        return False

    # -- outputs -----------------------------------------------------------------------------------

    def _off_passage_score(self, lattice: _Lattice) -> float:
        """Share of the newest words that match no passage word at all."""
        recent = lattice.sims[-self.config.off_passage_window :]
        unmatched = recent.max(axis=1) < self.config.word_match_threshold
        return float(unmatched.mean())

    def _hypotheses(
        self,
        result: RecognitionResult,
        activity: AudioActivity,
        candidates: tuple[AlignmentCandidate, ...],
        off_score: float | None,
        started: float,
    ) -> AlignmentHypotheses:
        margin = None
        if candidates:
            best = candidates[0]
            others = [c.score for c in candidates[1:] if c.end_position != best.end_position]
            if others:
                margin = max(0.0, best.score - max(others))
        return AlignmentHypotheses(
            sequence_number=result.sequence_number,
            aligner=ALIGNER_COMPONENT,
            audio_activity=activity,
            candidates=candidates,
            margin_to_runner_up=margin,
            off_passage_score=off_score,
            alignment_ms=(time.perf_counter() - started) * 1000.0,
        )
