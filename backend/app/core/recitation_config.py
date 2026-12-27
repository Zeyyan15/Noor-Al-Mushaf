"""Recitation session settings and operational limits (Implementation Phase 1, A6).

Read from the ``recitation`` section of ``config/default.yaml``. The values and
their reasons are documented there and in ``docs/PHASE1_APPLICATION_PLAN.md``
(A6). Provider selection keeps the A1 schema (``RecognitionSettings``) and its
environment policy (``validate_recognition_settings``).

Provider selection is explicit (A7). The YAML default is no provider. The
environment variable ``RECITATION_PROVIDER`` may select a registered provider
by ID (``scripted``) or ``none``; ``RECITATION_SCRIPT`` picks the scripted
provider's script. An unknown ID is an error, never a fallback, and the
scripted provider is refused outside ``development`` and ``test``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.app.core.recognition_config import (
    RecognitionSettings,
    validate_recognition_settings,
)
from ml.tracking.contracts import BYTES_PER_SAMPLE
from ml.tracking.vocabulary import ProviderKind

PROVIDER_ENV = "RECITATION_PROVIDER"
SCRIPT_ENV = "RECITATION_SCRIPT"

SELECTABLE_PROVIDERS: dict[str, ProviderKind] = {
    "scripted": ProviderKind.SCRIPTED,
    "ctc-baseline": ProviderKind.TEMPORARY_BASELINE,
}
"""Provider IDs that may be selected, with the kind each declares (A7).

``ctc-baseline`` is the real CTC model. It can be named, but its factory refuses
until G10 is approved, so naming it stops the backend at startup."""


class ProviderSelectionError(ValueError):
    """``RECITATION_PROVIDER`` names no registered provider."""


class RecitationLimits(BaseModel):
    """Per-server and per-session limits. All values must be positive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_chunk_samples: int = Field(gt=0)
    max_chunks_per_session: int = Field(gt=0)
    max_session_age_seconds: float = Field(gt=0)
    inactivity_timeout_seconds: float = Field(gt=0)
    max_concurrent_sessions: int = Field(gt=0)
    ended_session_retention_seconds: float = Field(gt=0)
    max_retained_ended_sessions: int = Field(gt=0)

    @property
    def max_chunk_bytes(self) -> int:
        """Largest accepted API-03 body: ``max_chunk_samples`` 16-bit samples."""
        return self.max_chunk_samples * BYTES_PER_SAMPLE


class RecitationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    recognition: RecognitionSettings
    limits: RecitationLimits
    app_environment: str
    scripted_script: str = Field(min_length=1)
    sweep_interval_seconds: float = Field(default=30.0, gt=0)  # A10 background expiry


def load_recitation_config(
    settings: dict[str, Any], environ: Mapping[str, str] | None = None
) -> RecitationConfig:
    """Build and validate the recitation config from the loaded YAML settings.

    Raises (never falls back) for an unknown provider or a scripted provider in a
    production-like or unknown environment.
    """
    env = os.environ if environ is None else environ
    section = settings["recitation"]
    provider = section.get("provider") or {}
    provider_id, provider_kind = provider.get("id"), provider.get("kind")
    selected = env.get(PROVIDER_ENV)
    if selected is not None:
        choice = selected.strip().lower()
        if choice in ("", "none"):
            provider_id, provider_kind = None, None
        elif choice in SELECTABLE_PROVIDERS:
            provider_id, provider_kind = choice, SELECTABLE_PROVIDERS[choice]
        else:
            raise ProviderSelectionError(
                f"{PROVIDER_ENV}={selected!r} is not a registered provider; "
                f"expected one of {sorted(SELECTABLE_PROVIDERS)} or 'none'"
            )
    recognition = RecognitionSettings(
        provider_id=provider_id,
        provider_kind=provider_kind,
        timeout_ms=section["provider_timeout_ms"],
    )
    environment = settings["app"]["environment"]
    validate_recognition_settings(recognition, environment)
    scripted = section.get("scripted") or {}
    return RecitationConfig(
        recognition=recognition,
        limits=RecitationLimits(**section["limits"]),
        app_environment=environment,
        scripted_script=env.get(SCRIPT_ENV) or scripted.get("script", "fatiha_in_order"),
        sweep_interval_seconds=section.get("sweep_interval_seconds", 30.0),
    )
