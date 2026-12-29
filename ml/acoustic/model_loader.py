"""Model-loader interface for E0 acoustic models (E0-5; ``docs/E0_MODEL_READINESS_REVIEW.md``).

A loader turns a pinned ``ModelSource`` plus a **local** directory into a ``CtcAcousticModel``
(``ml.acoustic.e0_runner``). The loader never downloads anything: downloading is gate G9.

Checks every real load must pass, in order (all before any weight byte is deserialised):

1. **Approval.** The source's status must be ``APPROVED_FOR_RESEARCH_INFERENCE`` with an
   approval reference. Approval is recorded in ``docs/DECISIONS.md``; the provisional
   checkpoint C1 is approved for research inference only (``D-044``, G1 and G2).
2. **No pickle.** Only ``.safetensors`` weight files are accepted; ``.bin``, ``.pt``,
   ``.pth``, ``.ckpt`` and ``.pkl`` are refused, and a weight directory holding any of them
   is refused too, so a library can't fall back to them.
3. **Pinned bytes.** File size and SHA-256 must equal the register's values.
4. **Vocabulary.** The local ``vocab.json`` must equal the vocabulary the E0 mapping was built
   for, token for token and column for column.
5. **Runtime.** PyTorch and Transformers are imported lazily, only after 1-4; they are not
   installed (G8), so a real load currently stops with ``ModelRuntimeUnavailable``.

``SyntheticStandInLoader`` builds a stand-in model from scripted log-probabilities for tests.
It accepts only sources marked ``SYNTHETIC`` and its models report
``ProviderKind.SCRIPTED``, so a stand-in run can't be labelled as a real model run.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import numpy as np

from ml.acoustic.ctc_vocab import ModelVocabulary
from ml.acoustic.e0_runner import CtcAcousticModel, ModelInfo
from ml.tracking.vocabulary import ProviderKind

PICKLE_SUFFIXES = frozenset({".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"})
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class SourceApproval(StrEnum):
    SYNTHETIC = "SYNTHETIC"  # test stand-ins only
    PENDING = "PENDING"  # registered, not approved: loading is refused
    APPROVED_FOR_RESEARCH_INFERENCE = "APPROVED_FOR_RESEARCH_INFERENCE"


class ModelLoadRefused(RuntimeError):
    """A load that a check refuses (approval, format, checksum, vocabulary)."""


class ModelRuntimeUnavailable(RuntimeError):
    """PyTorch / Transformers are not installed (gate G8)."""


@dataclass(frozen=True, slots=True)
class ModelSource:
    """One pinned checkpoint: where it comes from, its exact bytes and its approval status."""

    model_id: str
    repository: str
    revision: str  # full 40-hex commit, never a branch name
    weight_file: str
    weight_sha256: str
    weight_size_bytes: int
    vocabulary_id: str
    licence_ref: str
    approval: SourceApproval
    approval_ref: str | None
    frame_shift_ms: float

    def __post_init__(self) -> None:
        for name in ("model_id", "repository", "weight_file", "vocabulary_id", "licence_ref"):
            if not getattr(self, name):
                raise ValueError(f"{name} is required")
        if not isinstance(self.approval, SourceApproval):
            raise ValueError("approval must be a SourceApproval")
        if self.approval is not SourceApproval.SYNTHETIC:
            if not _SHA1.match(self.revision):
                raise ValueError("revision must be a full 40-character commit hash")
            if not _SHA256.match(self.weight_sha256):
                raise ValueError("weight_sha256 must be a SHA-256")
            if self.weight_size_bytes <= 0:
                raise ValueError("weight_size_bytes must be positive")
        if self.approval is SourceApproval.APPROVED_FOR_RESEARCH_INFERENCE and not (
            self.approval_ref and self.approval_ref.strip()
        ):
            raise ValueError("an approved source must name its approval")
        if not self.frame_shift_ms > 0:
            raise ValueError("frame_shift_ms must be > 0")


# Register entry C1 (E0 review §17). Approved 2026-12-26 for non-commercial research inference
# only (D-044: G1 option (a), G2 option (a), safetensors only, no pickle cross-check). The licence
# gaps stay documented (E0 review §13). Downloading (G9) and the runtime (G8) are not approved.
# Values from public Hugging Face metadata, read 2026-12-26.
JONATASGROSMAN_XLSR53_AR_SAFETENSORS = ModelSource(
    model_id="jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    repository="https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-arabic",
    revision="ae71c69fe9d7915f59ead525811e2e2b27e925b7",  # refs/pr/1, unmerged safetensors PR
    weight_file="model.safetensors",
    weight_sha256="cd27beaeca075a61db1fef13dbdd369a94f5d404cad5046d6818ccf1afabbe8a",
    weight_size_bytes=1_262_016_532,
    vocabulary_id="jonatasgrosman-xlsr53-ar@af46c2d8",  # vocab.json unchanged in ae71c69
    licence_ref=(
        "E0 review §13; D-044: non-commercial research inference only; no explicit weight "
        "licence (apache-2.0 tag, no LICENSE file); base pretraining BABEL terms undetermined"
    ),
    approval=SourceApproval.APPROVED_FOR_RESEARCH_INFERENCE,
    approval_ref="D-044",
    frame_shift_ms=20.0,
)


class CtcModelLoader(Protocol):
    def load(self, source: ModelSource, local_dir: Path) -> CtcAcousticModel: ...


# -- checks shared by real loaders -----------------------------------------------------------


def require_approved(source: ModelSource) -> None:
    if source.approval is not SourceApproval.APPROVED_FOR_RESEARCH_INFERENCE:
        raise ModelLoadRefused(
            f"{source.model_id} is {source.approval.value}; loading needs research-inference "
            "approval recorded in the model register and docs/DECISIONS.md"
        )


def verify_weight_file(source: ModelSource, local_dir: Path) -> Path:
    """Refuse pickle formats, then check size and SHA-256 against the register."""
    local_dir = Path(local_dir)
    if Path(source.weight_file).suffix.lower() != ".safetensors":
        raise ModelLoadRefused("only .safetensors weights are accepted; pickle formats are refused")
    if not local_dir.is_dir():
        raise ModelLoadRefused(
            f"{local_dir} is not a local model directory (nothing is downloaded)"
        )
    pickles = sorted(p.name for p in local_dir.iterdir() if p.suffix.lower() in PICKLE_SUFFIXES)
    if pickles:
        raise ModelLoadRefused(f"pickle weight files present ({pickles}); remove them first")
    path = local_dir / source.weight_file
    if not path.is_file():
        raise ModelLoadRefused(f"{source.weight_file} is missing from {local_dir}")
    size = path.stat().st_size
    if size != source.weight_size_bytes:
        raise ModelLoadRefused(
            f"weight file is {size} bytes; the register pins {source.weight_size_bytes}"
        )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != source.weight_sha256:
        raise ModelLoadRefused("weight file SHA-256 does not match the register")
    return path


def check_vocabulary(vocab_json: dict[str, int], expected: ModelVocabulary) -> None:
    """The model's token-to-column map must equal the mapping's vocabulary exactly."""
    if not isinstance(vocab_json, dict) or not vocab_json:
        raise ModelLoadRefused("vocab.json must be a non-empty token-to-id object")
    ids = sorted(vocab_json.values())
    if ids != list(range(len(ids))):
        raise ModelLoadRefused("vocab.json ids must be 0..V-1 without gaps")
    tokens = tuple(sorted(vocab_json, key=vocab_json.__getitem__))
    if tokens != expected.tokens:
        raise ModelLoadRefused(f"vocab.json does not match vocabulary {expected.vocabulary_id}")


# -- synthetic stand-in -----------------------------------------------------------------------


class _StandInModel:
    def __init__(self, info: ModelInfo, script: Callable[[np.ndarray], np.ndarray]) -> None:
        self._info = info
        self._script = script

    @property
    def info(self) -> ModelInfo:
        return self._info

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        return np.asarray(self._script(samples), dtype=np.float32)


class SyntheticStandInLoader:
    """Builds scripted stand-in models for tests. Real sources are refused."""

    def __init__(self, script: Callable[[np.ndarray], np.ndarray], vocabulary: ModelVocabulary):
        self._script = script
        self._vocabulary = vocabulary

    def load(self, source: ModelSource, local_dir: Path | None = None) -> CtcAcousticModel:
        if source.approval is not SourceApproval.SYNTHETIC:
            raise ModelLoadRefused("the stand-in loader builds SYNTHETIC sources only")
        if source.vocabulary_id != self._vocabulary.vocabulary_id:
            raise ModelLoadRefused("stand-in vocabulary does not match the source")
        info = ModelInfo(
            model_id=source.model_id,
            revision=source.revision or "synthetic",
            licence_ref=source.licence_ref,
            provider_kind=ProviderKind.SCRIPTED,
            frame_shift_ms=source.frame_shift_ms,
        )
        return _StandInModel(info, self._script)


def synthetic_source(vocabulary: ModelVocabulary, *, frame_shift_ms: float) -> ModelSource:
    return ModelSource(
        model_id="synthetic-stand-in",
        repository="none (synthetic)",
        revision="synthetic",
        weight_file="none.safetensors",
        weight_sha256="",
        weight_size_bytes=0,
        vocabulary_id=vocabulary.vocabulary_id,
        licence_ref="synthetic (no model)",
        approval=SourceApproval.SYNTHETIC,
        approval_ref=None,
        frame_shift_ms=frame_shift_ms,
    )


# -- real Wav2Vec2 CTC loader (not runnable until G8, G9; C1 approved by D-044) --------------------------------


class TransformersCtcLoader:
    """Loads a verified local Wav2Vec2-CTC checkpoint on CPU. Untested against real weights.

    ``from_pretrained`` gets ``use_safetensors=True`` and ``local_files_only=True``: no download,
    no pickle fallback. All register checks run before the runtime is imported.
    """

    def __init__(self, vocabulary: ModelVocabulary) -> None:
        self._vocabulary = vocabulary

    def load(self, source: ModelSource, local_dir: Path) -> CtcAcousticModel:
        require_approved(source)
        if source.vocabulary_id != self._vocabulary.vocabulary_id:
            raise ModelLoadRefused("the source's vocabulary is not the mapping's vocabulary")
        verify_weight_file(source, local_dir)
        vocab_path = Path(local_dir) / "vocab.json"
        if not vocab_path.is_file():
            raise ModelLoadRefused("vocab.json is missing")
        check_vocabulary(json.loads(vocab_path.read_text(encoding="utf-8")), self._vocabulary)
        try:
            import torch  # noqa: PLC0415 - lazy by design (G8)
            from transformers import (  # noqa: PLC0415
                Wav2Vec2FeatureExtractor,
                Wav2Vec2ForCTC,
            )
        except ImportError as exc:
            raise ModelRuntimeUnavailable(
                "PyTorch and Transformers are not installed (gate G8)"
            ) from exc
        model = Wav2Vec2ForCTC.from_pretrained(
            str(local_dir), use_safetensors=True, local_files_only=True
        ).eval()
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(local_dir), local_files_only=True)
        if model.config.vocab_size != self._vocabulary.size:
            raise ModelLoadRefused("model output size does not match the vocabulary")
        expected = (self._vocabulary.size, model.config.hidden_size)
        if tuple(model.lm_head.weight.shape) != expected:  # 51 x 1024 for C1 (D-044)
            raise ModelLoadRefused("the CTC output layer shape does not match the vocabulary")
        info = ModelInfo(
            model_id=source.model_id,
            revision=source.revision,
            licence_ref=source.licence_ref,
            provider_kind=ProviderKind.TEMPORARY_BASELINE,
            frame_shift_ms=source.frame_shift_ms,
        )

        class _Wav2Vec2Model:
            @property
            def info(self) -> ModelInfo:
                return info

            def log_probs(self, samples: np.ndarray) -> np.ndarray:
                inputs = extractor(samples, sampling_rate=16_000, return_tensors="pt")
                with torch.inference_mode():
                    logits = model(inputs.input_values).logits[0]
                return torch.log_softmax(logits, dim=-1).numpy()

        return _Wav2Vec2Model()
