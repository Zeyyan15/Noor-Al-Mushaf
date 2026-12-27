"""Highlight lag, measured from saved E0 timelines (``reports/e0/*.clips.jsonl``).

``python -m ml.analysis.lag reports/e0/e0-validation-20261227T064303Z.clips.jsonl``

Reads statuses and positions only (no audio, no text). Ordinary single-Surah T1 clips with
an expected position are summarised; identical-Ayah clips are skipped. The reference is the
dataset's own clip range (start and end word), so these are **dataset-reference diagnostics**,
not manual-reference results, and they are never compared with the 85% target.

Reported:

- end deficit: how many words the retained highlight is behind the clip's last word at clip end
  (``none`` when nothing was ever confirmed), overall and by clip length in words;
- never-confirmed clips; the word (within the clip) and time of the first confirmation;
- highlight step sizes; time from the last highlight advance to clip end;
- final statuses, and clips with any ``OFF_PASSAGE`` chunk.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

ORDINARY = "POSITION_AVAILABLE"


def _bucket(deficit: int | str, cap: int = 3) -> str:
    if deficit == "none":
        return "none"
    assert isinstance(deficit, int)
    if deficit < 0:
        return "ahead"
    return str(deficit) if deficit < cap else f"{cap}+"


def lag_summary(rows: Iterable[Mapping[str, object]], *, mode: str = "surah") -> dict[str, object]:
    clips = [
        r
        for r in rows
        if r.get("test") == "T1" and r.get("mode") == mode and r.get("expected") == ORDINARY
    ]
    if not clips:
        raise ValueError(f"no ordinary T1 clips in mode {mode!r}")
    deficit: Counter[str] = Counter()
    by_length: dict[str, Counter[str]] = {}
    first_word: Counter[int] = Counter()
    first_ms: list[float] = []
    steps: Counter[int] = Counter()
    gaps: list[float] = []
    final: Counter[str] = Counter()
    off_any = never = 0
    for r in clips:
        tl: Sequence[Sequence[object]] = r["timeline"]  # type: ignore[assignment]
        start, end = int(r["start_position"]), int(r["end_position"])  # type: ignore[arg-type]
        last_valid = tl[-1][3] if tl else None
        final[str(tl[-1][1]) if tl else "NONE"] += 1
        off_any += any(x[1] == "OFF_PASSAGE" for x in tl)
        d: int | str = "none" if last_valid is None else end - int(last_valid)  # type: ignore[arg-type]
        bucket = _bucket(d)
        deficit[bucket] += 1
        words = end - start + 1
        by_length.setdefault(str(words) if words < 8 else "8+", Counter())[bucket] += 1
        confirmed = [x for x in tl if x[1] == "POSITION_AVAILABLE"]
        if not confirmed:
            never += 1
            continue
        first_ms.append(float(confirmed[0][0]))  # type: ignore[arg-type]
        first_word[int(confirmed[0][2]) - start] += 1  # type: ignore[arg-type]
        previous = None
        last_change = 0.0
        for x in tl:
            if x[3] is not None and x[3] != previous:
                if previous is not None:
                    steps[int(x[3]) - int(previous)] += 1  # type: ignore[arg-type]
                previous = x[3]
                last_change = float(x[0])  # type: ignore[arg-type]
        gaps.append(float(r["audio_s"]) * 1000 - last_change)  # type: ignore[arg-type]
    order = ["0", "1", "2", "3+", "ahead", "none"]
    return {
        "reference": "dataset clip range (diagnostic; not a manual reference)",
        "mode": mode,
        "clips": len(clips),
        "never_confirmed": never,
        "end_deficit_words": {k: deficit[k] for k in order if deficit[k]},
        "end_deficit_by_clip_words": {
            n: {k: c[k] for k in order if c[k]}
            for n, c in sorted(by_length.items(), key=lambda kv: (kv[0] == "8+", kv[0]))
        },
        "first_confirmation_word_in_clip": dict(sorted(first_word.items())),
        "first_confirmation_ms_median": statistics.median(first_ms) if first_ms else None,
        "highlight_step_words": dict(sorted(steps.items())),
        "ms_last_advance_to_clip_end_median": statistics.median(gaps) if gaps else None,
        "final_status": dict(final),
        "clips_with_any_off_passage_chunk": off_any,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m ml.analysis.lag <clips.jsonl>", file=sys.stderr)
        return 2
    rows = [
        json.loads(line) for line in Path(args[0]).read_text(encoding="utf-8").splitlines() if line
    ]
    print(json.dumps(lag_summary(rows), indent=1))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
