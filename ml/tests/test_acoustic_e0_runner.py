"""E0 prep: offline runner structure (``ml/acoustic/e0_runner.py``).

A synthetic stand-in model returns scripted log-probabilities over the provisional
candidate's real token list; the "samples" are zero arrays that the stand-in ignores.
No audio, no weights, no inference. Positions come from the unchanged S3 aligner and A4
tracker. These tests check the plumbing, not any model's accuracy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.acoustic.ctc_vocab import build_vocabulary_mapping, jonatasgrosman_vocabulary
from ml.acoustic.e0_runner import CtcAcousticModel, E0Clip, E0Runner, ModelInfo
from ml.acoustic.letter_units import word_units
from ml.acoustic.metrics import DataKind
from ml.tests.tracking_script import passage
from ml.tracking.vocabulary import ProviderKind, TrackingStatus

VOCAB = jonatasgrosman_vocabulary()
MAPPING = build_vocabulary_mapping(VOCAB)
FATHA = "\u064e"
INFO = ModelInfo(
    model_id="synthetic-ctc",
    revision="test",
    licence_ref="synthetic (no model)",
    provider_kind=ProviderKind.SCRIPTED,
    frame_shift_ms=20.0,
)


def frame(token: str, peak: float = 0.9) -> np.ndarray:
    row = np.full(VOCAB.size, math.log((1 - peak) / (VOCAB.size - 1)))
    row[VOCAB.tokens.index(token)] = math.log(peak)
    return row


def spell(
    words: list[str], *, diacritic_frames: bool = False, pause_frames: int = 0
) -> list[np.ndarray]:
    """Model-vocabulary frames for canonical words: letter, blank (or a fatha frame), ..., '|'."""
    out: list[np.ndarray] = [frame("<pad>") for _ in range(pause_frames)]
    for text in words:
        for letter in word_units(text):
            out.append(frame(letter))
            out.append(frame(FATHA if diacritic_frames else "<pad>"))
        out.append(frame("|"))
    return out


class ScriptedModel:
    """Stands in for a CTC model: ignores the samples, returns prepared frames."""

    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = np.vstack(frames).astype(np.float32)

    @property
    def info(self) -> ModelInfo:
        return INFO

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        return self._frames


def fatiha_frames(**kwargs) -> list[np.ndarray]:
    p = passage(1, 1, 1, 7)
    frames: list[np.ndarray] = []
    for ayah in range(1, 8):
        words = [w.display_text for w in p.words if w.ayah_number == ayah]
        frames += spell(words, pause_frames=25, **kwargs)
    return frames + [frame("<pad>") for _ in range(40)]


def clip(p, n_samples: int = 16_000) -> E0Clip:
    return E0Clip("c1", "synthetic-r1", p, lambda: np.zeros(n_samples, dtype=np.float32))


def test_model_protocol_and_info_checks():
    assert isinstance(ScriptedModel([frame("<pad>")]), CtcAcousticModel)
    with pytest.raises(ValueError, match="licence_ref"):
        ModelInfo("m", "r", "", ProviderKind.TRAINED_ACOUSTIC, 20.0)
    with pytest.raises(TypeError):
        E0Runner(object(), MAPPING, data_kind=DataKind.SYNTHETIC)
    with pytest.raises(ValueError, match="whole number"):
        E0Runner(
            ScriptedModel([frame("<pad>")]), MAPPING, data_kind=DataKind.SYNTHETIC, chunk_ms=510
        )


def test_fatiha_runs_end_to_end_through_s3_and_the_tracker():
    p = passage(1, 1, 1, 7)
    runner = E0Runner(ScriptedModel(fatiha_frames()), MAPPING, data_kind=DataKind.SYNTHETIC)
    record = runner.run_clip(clip(p))
    confirmed = record.confirmed_positions
    assert confirmed, "no position confirmed"
    assert confirmed == sorted(confirmed)
    assert max(confirmed) == p.total_words - 1
    assert record.timeline[-1].last_valid_position == p.total_words - 1
    assert record.data_kind is DataKind.SYNTHETIC and record.mapping_id == MAPPING.mapping_id


def test_diacritic_frames_do_not_break_alignment():
    """Fatha frames in place of blanks are excluded from S1 columns, not turned into blanks."""
    p = passage(1, 1, 1, 7)
    record = E0Runner(
        ScriptedModel(fatiha_frames(diacritic_frames=True)), MAPPING, data_kind=DataKind.SYNTHETIC
    ).run_clip(clip(p))
    assert max(record.confirmed_positions) == p.total_words - 1
    assert record.transcript.diacritics_emitted > 0
    assert sum(d.argmax_role_counts["DIACRITIC"] for d in record.diagnostics) > 0


def test_timeline_chunks_and_times():
    frames = fatiha_frames()
    record = E0Runner(ScriptedModel(frames), MAPPING, data_kind=DataKind.SYNTHETIC).run_clip(
        clip(passage(1, 1, 1, 7))
    )
    assert len(record.timeline) == math.ceil(len(frames) / 25)
    assert [c.chunk_index for c in record.timeline] == list(range(len(record.timeline)))
    assert record.timeline[0].audio_end_ms == 500
    assert record.timeline[-1].audio_end_ms == len(frames) * 20
    assert record.frames == len(frames) and len(record.diagnostics) == len(record.timeline)
    assert record.model_ms >= 0 and all(c.align_ms >= 0 for c in record.timeline)
    assert "not D-026" in record.timing_note


def test_transcript_comes_from_model_space_decoding():
    p = passage(1, 1, 1, 1)
    words = [w.display_text for w in p.words]
    record = E0Runner(ScriptedModel(spell(words)), MAPPING, data_kind=DataKind.SYNTHETIC).run_clip(
        clip(p)
    )
    assert [w.letters_text for w in record.transcript.words] == [
        "".join(word_units(t)) for t in words
    ]


def test_off_passage_speech_never_confirms():
    p = passage(1, 1, 1, 7)
    noise = spell(["\u0638\u063a\u0636\u062b"] * 6, pause_frames=10)
    record = E0Runner(ScriptedModel(noise), MAPPING, data_kind=DataKind.SYNTHETIC).run_clip(clip(p))
    assert record.confirmed_positions == []
    assert all(c.status is not TrackingStatus.POSITION_AVAILABLE for c in record.timeline)


def test_bad_clips_are_refused():
    runner = E0Runner(ScriptedModel([frame("<pad>")]), MAPPING, data_kind=DataKind.SYNTHETIC)
    p = passage(1, 1, 1, 7)
    with pytest.raises(ValueError, match="samples"):
        runner.run_clip(E0Clip("c", "synthetic-r1", p, lambda: np.zeros(0, dtype=np.float32)))
    with pytest.raises(ValueError, match="samples"):
        runner.run_clip(E0Clip("c", "synthetic-r1", p, lambda: np.zeros((2, 2), dtype=np.float32)))


def test_runner_module_loads_no_audio_and_no_model():
    import ml.acoustic.e0_runner as module

    source = open(module.__file__, encoding="utf-8").read()
    for forbidden in (
        "soundfile",
        "librosa",
        "torchaudio",
        "import torch",
        "transformers",
        "open(",
    ):
        assert forbidden not in source
