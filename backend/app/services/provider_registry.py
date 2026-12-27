"""Recognition provider registry (Implementation Phase 1, A6/A7).

Maps a configured ``provider_id`` to a factory. A7 registers the scripted
provider for development and automated tests only; A9 may register a temporary
baseline once its licence is recorded and approved. Selection is explicit:
with no provider configured the backend runs without one (API-02 answers 503).
A configured ID that is not registered, whose kind does not match, or that its
own factory refuses, is a **startup error**. There is no fallback provider.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.app.core.recognition_config import RecognitionSettings
from backend.app.services.ctc_provider import ACTIVATION_GATE, CTC_PROVIDER_ID
from backend.app.services.quran_content import QuranContentService
from backend.app.services.scripted_provider import (
    SCRIPTED_PROVIDER_ID,
    ScriptedProvider,
    WordIndex,
    load_script,
)
from ml.acoustic.posterior_aligner import PosteriorAligner
from ml.tracking.contracts import PassageAligner, RecognitionProvider


@dataclass(frozen=True)
class ProviderContext:
    """What a factory may use to build its provider."""

    app_environment: str
    content: QuranContentService
    scripted_script: str


ProviderFactory = Callable[[ProviderContext], RecognitionProvider]


def _scripted(context: ProviderContext) -> RecognitionProvider:
    words = WordIndex(context.content.segmentations())
    return ScriptedProvider(
        load_script(context.scripted_script), words, app_environment=context.app_environment
    )


class ProviderConfigurationError(RuntimeError):
    """The configured provider cannot be built."""


def _ctc_baseline_disabled(context: ProviderContext) -> RecognitionProvider:
    """The real CTC provider (``ctc_provider.CtcModelProvider``) is a disabled candidate.

    G10 (live integration of a real model) is pending: it depends on the E0
    report and a separate approval. Until it is approved and recorded in
    ``docs/DECISIONS.md``, this factory always refuses, so selecting the real
    provider stops the backend at startup instead of running anything. It never
    falls back to the scripted provider. Activating it means replacing this
    factory with one that builds ``CtcModelProvider`` with the recorded G10
    reference, the D-044 checkpoint loader and the chosen streaming settings.
    """
    raise ProviderConfigurationError(
        f"The real recognition provider {CTC_PROVIDER_ID!r} is disabled until "
        f"{ACTIVATION_GATE} is approved; the application did not start it and did not "
        "substitute the scripted provider"
    )


PROVIDER_FACTORIES: dict[str, ProviderFactory] = {
    SCRIPTED_PROVIDER_ID: _scripted,
    CTC_PROVIDER_ID: _ctc_baseline_disabled,
}
"""Registered providers: the scripted provider (development and tests only) and the
real CTC provider, which is registered but refuses until G10 is approved."""


def build_provider(
    settings: RecognitionSettings,
    factories: dict[str, ProviderFactory] | None = None,
    *,
    context: ProviderContext | None = None,
) -> RecognitionProvider | None:
    """Return the configured provider, or ``None`` when none is configured.

    Never substitutes another provider: any failure raises.
    """
    if settings.provider_id is None:
        return None
    registry = PROVIDER_FACTORIES if factories is None else factories
    factory = registry.get(settings.provider_id)
    if factory is None:
        raise ProviderConfigurationError(
            f"Recognition provider {settings.provider_id!r} is not registered"
        )
    if context is None:
        raise ProviderConfigurationError("A provider context is required to build a provider")
    provider = factory(context)
    if provider.info.kind is not settings.provider_kind:
        raise ProviderConfigurationError("Configured provider kind does not match the provider")
    return provider


def select_aligner(provider: RecognitionProvider | None) -> PassageAligner | None:
    """G10 CANDIDATE, NOT WIRED: the aligner for a provider's output.

    G10 is the approval to make the live session service choose its aligner by
    provider output (``docs/PHASE2_MASTER_EXECUTION_PLAN.md`` §G10). Until it is
    approved, ``build_recitation_service`` does not call this function, and the
    live service always uses its default text-token aligner.

    Returns the S3 posterior aligner for frame posteriors.

    ``None`` keeps the service default (the A4 text-token aligner), which is what
    the scripted provider uses. The posterior aligner uses its own defaults; any
    tuned setting needs its own approval (L3, D-050).
    """
    if provider is None or not provider.info.capabilities.emits_frame_posteriors:
        return None
    aligner = PosteriorAligner()
    if not aligner.accepts(provider.info.capabilities):
        raise ProviderConfigurationError("No aligner accepts this provider's frame posteriors")
    return aligner
