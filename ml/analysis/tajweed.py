"""Tajweed assessment prototype: duration-based rules measured from audio evidence.

What this module does, in three separate steps:

1. **Rule sites from the canonical text** (``find_rule_sites``). The Tanzil Uthmani
   marks say where a rule applies: the maddah sign (U+0653) marks a lengthened
   madd, shadda on noon or meem marks ghunnah, sukun on ق ط ب ج د marks qalqalah.
   The text is only read, never changed; sites are tied to stable word IDs and to
   the letter index inside the word's S1 letter units.
2. **Measurement from audio** (``measure_sites``). The CTC forced alignment of the
   recited words gives each letter's first frame. A madd's length is the time from
   its madd letter's onset to the next letter's onset (inter-onset interval, IOI).
   That length is expressed in *counts* (harakat) by comparing it with the same
   reciter's own natural madds (2 counts by definition), so voice and tempo
   cancel out. A pause inside the interval (frame energy below a floor) makes the
   measurement unusable. Qalqalah is measured as the energy rebound (dB) after the
   closure of the letter.
3. **Assessment** (``assess``): a measured length is compared with the length the
   rule requires. The decision boundary is the midpoint between the natural
   length (2 counts) and the required length; it comes from the rule text, not
   from fitting data. Results use only these outcomes:

   * ``POSSIBLE_ISSUE``: measured clearly shorter than the rule requires;
   * ``NO_ISSUE_DETECTED``: nothing found *within this measurement*. It never
     means the recitation is Tajweed-correct;
   * ``UNCERTAIN``: not enough evidence (no calibration yet, a pause, an alignment
     that does not cover the letters);
   * ``NOT_ASSESSED``: the rule or variant is not supported (for example madd
     munfasil without a chosen recitation style, or qalqalah, which has no
     validated decision rule yet).

Limits (also in ``docs/TAJWEED_ASSESSMENT.md``): CTC letter onsets are approximate,
so lengths are estimates. Nasality, articulation points (makharij) and letter
qualities (sifaat) are **not** measured; ghunnah is measured by duration only.
No result here has been validated by qualified Tajweed reviewers, and synthetic
tests only check the software.
"""

from __future__ import annotations

import math
import statistics
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from ml.acoustic.letter_units import LETTERS_V1, word_units
from ml.analysis.forced_alignment import ForcedAlignment, WordSpan
from ml.preprocessing.arabic_text import normalize_arabic_text

FATHA, DAMMA, KASRA = "\u064e", "\u064f", "\u0650"
SHADDA, SUKUN, QURANIC_SUKUN = "\u0651", "\u0652", "\u06e1"
MADDAH, HAMZA_ABOVE, HAMZA_BELOW = "\u0653", "\u0654", "\u0655"
HAMZA_LETTERS = frozenset("\u0621\u0623\u0625\u0624\u0626")  # ء أ إ ؤ ئ
QALQALAH_LETTERS = frozenset("\u0642\u0637\u0628\u062c\u062f")  # ق ط ب ج د
GHUNNAH_LETTERS = frozenset("\u0646\u0645")  # ن م
ALIF_MADDA = "\u0622"  # آ: NFC composes alif + maddah into this letter
MADD_LETTERS = {"\u0627": FATHA, "\u0648": DAMMA, "\u064a": KASRA, "\u0649": KASRA}
NATURAL_COUNTS = 2.0


class Rule(StrEnum):
    MADD_NATURAL = "MADD_NATURAL"  # calibration only: 2 counts by definition
    MADD_MUTTASIL = "MADD_MUTTASIL"
    MADD_MUNFASIL = "MADD_MUNFASIL"
    MADD_LAZIM = "MADD_LAZIM"
    GHUNNAH = "GHUNNAH"  # noon or meem with shadda
    QALQALAH = "QALQALAH"  # ق ط ب ج د with sukun


class Outcome(StrEnum):
    POSSIBLE_ISSUE = "POSSIBLE_ISSUE"
    NO_ISSUE_DETECTED = "NO_ISSUE_DETECTED"
    UNCERTAIN = "UNCERTAIN"
    NOT_ASSESSED = "NOT_ASSESSED"


RULE_NAMES = {
    Rule.MADD_MUTTASIL: "Madd muttasil (connected madd)",
    Rule.MADD_MUNFASIL: "Madd munfasil (separated madd)",
    Rule.MADD_LAZIM: "Madd lazim (necessary madd)",
    Rule.GHUNNAH: "Ghunnah on a doubled noon or meem",
    Rule.QALQALAH: "Qalqalah (echoing release)",
}

GUIDANCE = {
    Rule.MADD_MUTTASIL: "Hold the long vowel before the hamza for 4 to 5 counts.",
    Rule.MADD_MUNFASIL: "Hold the long vowel before the next word's hamza for your chosen length.",
    Rule.MADD_LAZIM: "Hold the long vowel for 6 counts.",
    Rule.GHUNNAH: "Hold the nasal sound of the doubled noon or meem for 2 counts.",
    Rule.QALQALAH: "Release the letter with a slight echo when it carries sukun.",
}


# -- 1. rule sites from the canonical text --------------------------------------------------


@dataclass(frozen=True, slots=True)
class RuleSite:
    word_id: str
    rule: Rule
    letter_index: int  # index into the word's S1 letter units
    crosses_word: bool = False  # the measured interval ends in the next word


@dataclass(frozen=True, slots=True)
class _Cluster:
    base: str
    marks: str


def _clusters(text: str) -> list[_Cluster]:
    """Letter clusters of a word: each base letter with the combining marks after it."""
    out: list[_Cluster] = []
    for ch in unicodedata.normalize("NFC", text):
        if unicodedata.combining(ch) and out:
            out[-1] = _Cluster(out[-1].base, out[-1].marks + ch)
        elif normalize_arabic_text(ch):
            out.append(_Cluster(ch, ""))
        elif out:  # a dropped non-combining mark (for example a pause sign): attach it
            out[-1] = _Cluster(out[-1].base, out[-1].marks + ch)
    return out


def _letter_clusters(text: str) -> list[_Cluster] | None:
    """Clusters aligned 1:1 with the word's S1 letter units, or ``None`` if they differ."""
    clusters = _clusters(text)
    if len(clusters) != len(word_units(text, LETTERS_V1)):
        return None
    return clusters


def _is_hamza(c: _Cluster) -> bool:
    return c.base in HAMZA_LETTERS or HAMZA_ABOVE in c.marks or HAMZA_BELOW in c.marks


def _has_maddah(c: _Cluster) -> bool:
    return c.base == ALIF_MADDA or MADDAH in c.marks


def _vowel_before(clusters: list[_Cluster], i: int) -> str | None:
    if i == 0:
        return None
    marks = clusters[i - 1].marks
    for v in (FATHA, DAMMA, KASRA):
        if v in marks:
            return v
    return None


def find_rule_sites(word_id: str, text: str, next_text: str | None) -> list[RuleSite]:
    """Rule sites in one canonical word. ``next_text`` is the following word, if any."""
    clusters = _letter_clusters(text)
    if clusters is None:
        return []  # letters and units do not line up: the word is not assessed
    following = _letter_clusters(next_text) if next_text else None
    sites: list[RuleSite] = []
    last = len(clusters) - 1
    for i, c in enumerate(clusters):
        if _has_maddah(c) and (c.base in MADD_LETTERS or c.base == ALIF_MADDA):
            # A maddah on a dagger alif sits on a consonant cluster: no madd letter to time.
            if i < last and _is_hamza(clusters[i + 1]):
                sites.append(RuleSite(word_id, Rule.MADD_MUTTASIL, i))
            elif i < last and (
                SHADDA in clusters[i + 1].marks
                or SUKUN in clusters[i + 1].marks
                or QURANIC_SUKUN in clusters[i + 1].marks
            ):
                sites.append(RuleSite(word_id, Rule.MADD_LAZIM, i))
            elif i == last and following and _is_hamza(following[0]):
                sites.append(RuleSite(word_id, Rule.MADD_MUNFASIL, i, crosses_word=True))
            continue
        if _has_maddah(c):
            continue
        vowel = MADD_LETTERS.get(c.base)
        if vowel and not c.marks and 0 < i < last and _vowel_before(clusters, i) == vowel:
            sites.append(RuleSite(word_id, Rule.MADD_NATURAL, i))
        if c.base in GHUNNAH_LETTERS and SHADDA in c.marks and i < last:
            sites.append(RuleSite(word_id, Rule.GHUNNAH, i))
        if c.base in QALQALAH_LETTERS and (SUKUN in c.marks or QURANIC_SUKUN in c.marks):
            if i < last or following:
                sites.append(RuleSite(word_id, Rule.QALQALAH, i, crosses_word=i == last))
    return sites


def _ayah(word_id: str) -> str:
    return word_id.rsplit(":", 1)[0]


def passage_rule_sites(words: Sequence[tuple[str, str]]) -> list[RuleSite]:
    """Rule sites of a passage given ``(word_id, canonical text)`` in reading order.

    A rule that spans two words is used only inside one Ayah: reciters normally stop
    at an Ayah's end, where the connected-reading rule does not apply.
    """
    out: list[RuleSite] = []
    for k, (word_id, text) in enumerate(words):
        next_text = None
        if k + 1 < len(words) and _ayah(words[k + 1][0]) == _ayah(word_id):
            next_text = words[k + 1][1]
        out.extend(find_rule_sites(word_id, text, next_text))
    return out


# -- 2. measurement -------------------------------------------------------------------------


def frame_energy_db(
    samples: np.ndarray, *, frame_ms: float, sample_rate: int = 16_000
) -> np.ndarray:
    """RMS energy per frame in dB relative to full scale (float samples in [-1, 1])."""
    hop = int(round(sample_rate * frame_ms / 1000))
    if hop <= 0:
        raise ValueError("frame_ms too small")
    x = np.asarray(samples, dtype=np.float64)
    frames = len(x) // hop
    if frames == 0:
        return np.zeros(0)
    blocks = x[: frames * hop].reshape(frames, hop)
    rms = np.sqrt(np.mean(blocks * blocks, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-10))


@dataclass(frozen=True, slots=True)
class MeasurementSettings:
    """No defaults: every value changes results and must be chosen and recorded."""

    pause_floor_db: float  # below (clip peak - this) counts as silence
    max_pause_frames: int  # more consecutive silent frames than this = a pause
    qalqalah_window_frames: int  # frames after the letter onset searched for the release


@dataclass(frozen=True, slots=True)
class Measurement:
    site: RuleSite
    interval_ms: float | None  # onset-to-next-onset (madd, ghunnah)
    rebound_db: float | None  # qalqalah energy rebound
    usable: bool
    reason: str


def _onsets(alignment: ForcedAlignment) -> dict[str, list[int]]:
    return {w.word_id: [letter.first_frame for letter in w.letters] for w in alignment.words}


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for v in mask:
        run = run + 1 if v else 0
        best = max(best, run)
    return best


def measure_sites(
    sites: Sequence[RuleSite],
    alignment: ForcedAlignment,
    energy_db: np.ndarray,
    settings: MeasurementSettings,
) -> list[Measurement]:
    """Measure every site whose word (and next word, when needed) is in ``alignment``."""
    onsets = _onsets(alignment)
    order = [w.word_id for w in alignment.words]
    shift = alignment.frame_shift_ms
    peak = float(np.max(energy_db)) if energy_db.size else -math.inf
    floor = peak - settings.pause_floor_db
    out: list[Measurement] = []
    for site in sites:
        letters = onsets.get(site.word_id)
        if letters is None or site.letter_index >= len(letters):
            out.append(Measurement(site, None, None, False, "word not in the aligned audio"))
            continue
        start = letters[site.letter_index]
        if site.letter_index + 1 < len(letters):
            end = letters[site.letter_index + 1]
        else:
            k = order.index(site.word_id)
            if k + 1 >= len(order) or not onsets[order[k + 1]]:
                out.append(Measurement(site, None, None, False, "next word not in the audio"))
                continue
            end = onsets[order[k + 1]][0]
        if end <= start or end > len(energy_db):
            out.append(Measurement(site, None, None, False, "letter onsets out of order"))
            continue
        segment = energy_db[start:end]
        if site.rule is Rule.QALQALAH:
            window = energy_db[start : min(len(energy_db), start + settings.qalqalah_window_frames)]
            if window.size < 3:
                out.append(
                    Measurement(site, None, None, False, "too little audio after the letter")
                )
                continue
            low = int(np.argmin(window[:-1]))
            rebound = float(np.max(window[low + 1 :]) - window[low])
            out.append(Measurement(site, None, rebound, True, "energy rebound measured"))
            continue
        if _longest_run(segment < floor) > settings.max_pause_frames:
            out.append(Measurement(site, None, None, False, "a pause inside the interval"))
            continue
        out.append(Measurement(site, (end - start) * shift, None, True, "interval measured"))
    return out


# -- 3. calibration and assessment ----------------------------------------------------------


@dataclass
class TempoCalibration:
    """The reciter's natural madd length (2 counts), from their own recitation in a session."""

    min_samples: int
    intervals_ms: list[float] = field(default_factory=list)

    def add(self, measurements: Sequence[Measurement]) -> None:
        for m in measurements:
            if m.site.rule is Rule.MADD_NATURAL and m.usable and m.interval_ms:
                self.intervals_ms.append(m.interval_ms)

    @property
    def ready(self) -> bool:
        return len(self.intervals_ms) >= self.min_samples

    @property
    def count_ms(self) -> float | None:
        """Milliseconds per count (half the median natural madd interval)."""
        if not self.ready:
            return None
        return statistics.median(self.intervals_ms) / NATURAL_COUNTS


@dataclass(frozen=True, slots=True)
class AssessmentSettings:
    """Required lengths in counts. ``munfasil_counts`` is the learner's chosen style."""

    muttasil_counts: float
    lazim_counts: float
    ghunnah_counts: float
    munfasil_counts: float | None  # None: not assessed (it depends on the chosen style)
    assess_ghunnah: bool


@dataclass(frozen=True, slots=True)
class TajweedResult:
    word_id: str
    rule: Rule
    outcome: Outcome
    measured_counts: float | None
    required_counts: float | None
    evidence: str
    guidance: str
    validated: bool = False  # always False: no qualified-reviewer validation exists


def _required(rule: Rule, s: AssessmentSettings) -> float | None:
    return {
        Rule.MADD_MUTTASIL: s.muttasil_counts,
        Rule.MADD_LAZIM: s.lazim_counts,
        Rule.MADD_MUNFASIL: s.munfasil_counts,
        Rule.GHUNNAH: s.ghunnah_counts if s.assess_ghunnah else None,
    }.get(rule)


def assess(
    measurements: Sequence[Measurement],
    calibration: TempoCalibration,
    settings: AssessmentSettings,
) -> list[TajweedResult]:
    """Turn measurements into results. Natural madds are calibration, not results."""
    out: list[TajweedResult] = []
    for m in measurements:
        rule = m.site.rule
        if rule is Rule.MADD_NATURAL:
            continue
        guidance = GUIDANCE[rule]
        if rule is Rule.QALQALAH:
            out.append(
                TajweedResult(
                    m.site.word_id,
                    rule,
                    Outcome.NOT_ASSESSED,
                    None,
                    None,
                    "Qalqalah is measured (energy rebound) but has no validated decision rule yet.",
                    guidance,
                )
            )
            continue
        required = _required(rule, settings)
        if required is None:
            why = (
                "Its length depends on your chosen recitation style; no style is set."
                if rule is Rule.MADD_MUNFASIL
                else "This rule is not assessed in the current configuration."
            )
            out.append(
                TajweedResult(m.site.word_id, rule, Outcome.NOT_ASSESSED, None, None, why, guidance)
            )
            continue
        if not m.usable or m.interval_ms is None:
            out.append(
                TajweedResult(
                    m.site.word_id,
                    rule,
                    Outcome.UNCERTAIN,
                    None,
                    required,
                    f"Not enough audio evidence: {m.reason}.",
                    guidance,
                )
            )
            continue
        count_ms = calibration.count_ms
        if count_ms is None:
            out.append(
                TajweedResult(
                    m.site.word_id,
                    rule,
                    Outcome.UNCERTAIN,
                    None,
                    required,
                    "Not enough of your natural madds heard yet to estimate your counting speed.",
                    guidance,
                )
            )
            continue
        counts = m.interval_ms / count_ms
        boundary = (NATURAL_COUNTS + required) / 2 if required > NATURAL_COUNTS else required / 2
        # The study (docs/TAJWEED_ASSESSMENT.md §5) found long madds are not measured as
        # true counts, so the text says only what the check supports: lengthened or not.
        if rule is Rule.GHUNNAH:
            short, held = "The nasal sound was shorter", "The nasal sound was held"
        else:
            short = "The vowel was not held noticeably longer than your natural madd"
            held = "The vowel was held longer than your natural madd"
        if counts < boundary:
            outcome = Outcome.POSSIBLE_ISSUE
            evidence = (
                f"{short} (about {counts:.1f} of your counts; this rule needs {required:g}). "
                "Timing is estimated from letter positions and is not validated."
            )
        else:
            outcome = Outcome.NO_ISSUE_DETECTED
            evidence = (
                f"{held}, as this rule needs. This checks only whether it was lengthened, "
                "not the exact number of counts."
            )
        out.append(
            TajweedResult(
                m.site.word_id, rule, outcome, round(counts, 2), required, evidence, guidance
            )
        )
    return out


def ratio_to_natural(m: Measurement, calibration: TempoCalibration) -> float | None:
    """Measured length in counts, for offline analysis (``None`` without calibration)."""
    if not m.usable or m.interval_ms is None or calibration.count_ms is None:
        return None
    return m.interval_ms / calibration.count_ms


def word_spans_by_id(alignment: ForcedAlignment) -> dict[str, WordSpan]:
    return {w.word_id: w for w in alignment.words}
