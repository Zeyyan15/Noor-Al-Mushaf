"""Configuration schema for recognition-provider selection (Implementation Phase 1, A1).

Schema and policy only. Nothing reads this from ``config/default.yaml`` yet;
wiring and the provider registry arrive with A6/A7. See
``docs/PHASE1_ARCHITECTURE.md`` §3.8.

Policy (``D-031``, plan §3.5): the scripted provider is for automated tests and
local development only. It is refused in ``production`` and ``staging``, and an
unknown environment name is treated as production-like (fail closed).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ml.tracking.vocabulary import ProviderKind

KNOWN_ENVIRONMENTS: frozenset[str] = frozenset({"development", "test", "staging", "production"})
PRODUCTION_LIKE_ENVIRONMENTS: frozenset[str] = frozenset({"staging", "production"})


class ScriptedProviderForbiddenError(ValueError):
    """Raised when a scripted provider is configured for a production-like environment."""


class UnknownEnvironmentError(ValueError):
    """Raised for an unrecognised ``APP_ENV`` value."""


class RecognitionSettings(BaseModel):
    """Which recognition provider the backend uses.

    ``provider_id`` and ``provider_kind`` are both ``None`` when no provider is
    configured; session creation then answers 503 ``PROVIDER_UNAVAILABLE``.
    ``timeout_ms`` has no default: the value is chosen and recorded in A6.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_id: str | None = Field(default=None, min_length=1)
    provider_kind: ProviderKind | None = None
    timeout_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _id_and_kind_together(self) -> RecognitionSettings:
        if (self.provider_id is None) != (self.provider_kind is None):
            raise ValueError("provider_id and provider_kind must be set together")
        return self


def validate_recognition_settings(
    settings: RecognitionSettings, app_environment: str
) -> RecognitionSettings:
    """Return ``settings`` if allowed in ``app_environment``; raise otherwise."""
    environment = app_environment.strip().lower()
    if environment not in KNOWN_ENVIRONMENTS:
        raise UnknownEnvironmentError(
            f"Unknown APP_ENV {app_environment!r}; expected one of {sorted(KNOWN_ENVIRONMENTS)}"
        )
    if (
        settings.provider_kind is ProviderKind.SCRIPTED
        and environment in PRODUCTION_LIKE_ENVIRONMENTS
    ):
        raise ScriptedProviderForbiddenError(
            f"The scripted provider is for tests and development only; refused in {environment!r}"
        )
    return settings
