"""E0 execution helpers (``ml/acoustic/e0_execute.py``): SYNTHETIC stand-ins only.

The real runs need the C1 weights and local shards; these tests cover the helper logic that
decides what is cached, which shards are used, and how whole-clip diagnostics are counted.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ml.acoustic import e0_execute as ex
from ml.acoustic.eval_inputs import ExpectedOutcome
from ml.data import audio_storage as st
from ml.data.audio_storage import StorageEntry, StorageManifest


class CountingModel:
    info = SimpleNamespace(model_id="synthetic", frame_shift_ms=20.0)

    def __init__(self, out):
        self.calls = 0
        self.out = out

    def log_probs(self, samples):
        self.calls += 1
        return self.out


def test_cached_model_computes_each_clip_once_and_counts_non_finite_outputs():
    model = ex.CachedModel(CountingModel(np.zeros((3, 2), dtype=np.float32)))
    a, b = np.ones(10, np.float32), np.zeros(10, np.float32)
    model.log_probs(a), model.log_probs(a), model.log_probs(b)
    assert model._model.calls == 2 and model.non_finite_outputs == 0
    bad = ex.CachedModel(CountingModel(np.array([[np.nan, 0.0]], dtype=np.float32)))
    bad.log_probs(a)
    assert bad.non_finite_outputs == 1


def entry(path):
    return StorageEntry(path, "0" * 64, 1, st.MUAALEM_DATASET, st.MUAALEM_REVISION, "x", "t", "s")


def test_local_shards_skip_metadata_tables_and_refuse_two_shards_per_mushaf(tmp_path, monkeypatch):
    manifest = StorageManifest(tmp_path / "m.jsonl", tmp_path)
    base = "data/raw/muaalem/muaalem-annotated-v3"
    for p in ("moshaf_4.0/a.parquet", "moshaf_metadata/t.parquet", "moshaf_0.0/b.parquet"):
        manifest.add(entry(f"{base}/{p}"))
    monkeypatch.setattr(ex, "ROOT", tmp_path)
    assert sorted(ex._local_shards(manifest)) == ["0.0", "4.0"]
    manifest.add(entry(f"{base}/moshaf_4.0/c.parquet"))
    with pytest.raises(SystemExit, match="more than one"):
        ex._local_shards(manifest)


def record(uid, confirmed, last_valid):
    return SimpleNamespace(
        clip_id=uid,
        confirmed_positions=confirmed,
        timeline=[SimpleNamespace(last_valid_position=last_valid)],
    )


def clip(start, end, identical=False):
    return SimpleNamespace(
        start_position=start,
        end_position=end,
        expected_outcome=(
            ExpectedOutcome.UNCERTAIN_IDENTICAL_AYAH if identical else ExpectedOutcome.POSITION
        ),
    )


class Index:
    """Copies: group 0 at positions 20-22 and 40-42."""

    def copy_at(self, p):
        if 20 <= p <= 22:
            return (0, 0)
        if 40 <= p <= 42:
            return (0, 1)
        return None


def test_whole_clip_diagnostics_count_retained_highlights_and_identical_confirmations():
    clips = {
        "a": clip(5, 8),
        "b": clip(5, 8),
        "c": clip(5, 8),
        "d": clip(5, 8),
        "e": clip(20, 22, identical=True),
        "f": clip(40, 42, identical=True),
    }
    records = [
        record("a", [6, 7, 8], 8),  # exact
        record("b", [7], 7),  # within 1
        record("c", [2, 30], 30),  # further; both outside the clip range
        record("d", [], None),  # none
        record("e", [], None),  # identical, correctly never confirmed
        record("f", [21], 21),  # identical, confirmed inside its group's other copy
    ]
    clf = SimpleNamespace(identical_index=Index())
    out = ex._whole_clip(records, clips, {k: None for k in clips}, lambda _p: clf)
    assert out["retained_end"] == {"exact": 1, "within_1": 1, "further": 1, "none": 1}
    assert out["confirmed_chunks_inside_clip_range"] == 4  # a: 3, b: 1
    assert out["confirmed_chunks_outside_clip_range"] == 3  # c: 2, f: 1
    assert out["identical_clips"] == 2
    assert out["identical_clips_with_any_confirmation_in_their_group"] == 1
    assert "not an S6 class" in out["label"]
