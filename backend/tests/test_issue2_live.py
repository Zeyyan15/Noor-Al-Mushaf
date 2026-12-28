"""Issue 2 (D-062) switches on the live path: P1 mapping, P2 variants, P3 omission check.

The provider is the synthetic posterior double from the Tajweed tests (one passage word per
chunk), so this checks the wiring, not a real model.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1.recitation import get_recitation_service
from backend.app.main import app
from backend.app.services.provider_registry import (
    ProviderConfigurationError,
    live_vocabulary_mapping,
    omission_check_config,
    recognition_options,
    select_aligner,
)
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import RecitationService
from backend.tests.test_tajweed_api import LIMITS, PASSAGE, PosteriorDouble, _run
from ml.acoustic.ctc_vocab import AbsentUnitPolicy
from ml.acoustic.posterior_aligner import (
    POSTERIOR_ALIGNER_COMPONENT,
    POSTERIOR_ALIGNER_VARIANTS_COMPONENT,
    PosteriorAligner,
)
from ml.analysis.omission_check import OmissionCheckConfig

# -- options ----------------------------------------------------------------------------------


def test_options_parse_and_validate() -> None:
    opts = recognition_options(
        {"CTC_SMALL_LETTERS": "share", "CTC_PRONUNCIATION_VARIANTS": "1", "OMISSION_CHECK": "0"}
    )
    assert (opts.small_letters, opts.pronunciation_variants, opts.omission_check) == (
        "share",
        True,
        False,
    )
    off = recognition_options(
        {"CTC_SMALL_LETTERS": "floor", "CTC_PRONUNCIATION_VARIANTS": "off", "OMISSION_CHECK": "no"}
    )
    assert (off.small_letters, off.pronunciation_variants, off.omission_check) == (
        "floor",
        False,
        False,
    )
    with pytest.raises(ProviderConfigurationError):
        recognition_options({"CTC_SMALL_LETTERS": "guess"})
    with pytest.raises(ProviderConfigurationError):
        recognition_options({"OMISSION_CHECK": "maybe"})


def test_mapping_follows_the_small_letter_option() -> None:
    share = live_vocabulary_mapping(recognition_options({"CTC_SMALL_LETTERS": "share"}))
    floor = live_vocabulary_mapping(recognition_options({"CTC_SMALL_LETTERS": "floor"}))
    assert share.absent_policy is AbsentUnitPolicy.SHARE
    assert floor.absent_policy is AbsentUnitPolicy.FLOOR


def test_aligner_and_omission_follow_their_options() -> None:
    words = [("78:1:1", "x")]
    provider = PosteriorDouble(words, hold=0)
    on = recognition_options({"CTC_PRONUNCIATION_VARIANTS": "1", "OMISSION_CHECK": "1"})
    off = recognition_options({"CTC_PRONUNCIATION_VARIANTS": "0", "OMISSION_CHECK": "0"})
    assert select_aligner(provider, on).component == POSTERIOR_ALIGNER_VARIANTS_COMPONENT
    assert select_aligner(provider, off).component == POSTERIOR_ALIGNER_COMPONENT
    assert isinstance(omission_check_config(on), OmissionCheckConfig)
    assert omission_check_config(off) is None


# -- live omission check ---------------------------------------------------------------------


@pytest.fixture
def serve() -> Iterator:
    services: list[RecitationService] = []

    def build(provider, *, omission: OmissionCheckConfig | None, aligner=None) -> TestClient:
        service = RecitationService(
            provider=provider,
            limits=LIMITS,
            timeout_ms=5000,
            content=get_quran_content_service(),
            aligner=aligner or PosteriorAligner(),
            omission=omission,
        )
        services.append(service)
        app.dependency_overrides[get_recitation_service] = lambda: service
        return TestClient(app)

    yield build
    app.dependency_overrides.pop(get_recitation_service, None)
    for s in services:
        s.shutdown()


def _words(skip_ayah: str | None = None) -> list[tuple[str, str]]:
    p = get_quran_content_service().get_assembled_passage(PASSAGE)
    return [(w.word_id, w.display_text) for w in p.words if w.ayah_id != skip_ayah]


def _missed(updates: list[dict]) -> list[list[str]]:
    return [
        d["word_ids"] for u in updates for d in u["event_details"] if d["event"] == "SKIP_DETECTED"
    ]


def test_a_skipped_ayah_is_reported_on_the_live_path(serve) -> None:
    client = serve(
        PosteriorDouble(_words(skip_ayah="78:3"), hold=0), omission=OmissionCheckConfig()
    )
    _, updates = _run(client, 20)
    missed = _missed(updates)
    assert ["78:3:1", "78:3:2", "78:3:3", "78:3:4"] in missed
    messages = [u["message"] for u in updates if u["message"]]
    assert any(
        "Possibly missed Ayah 78:3" in m and "not a confirmed mistake" in m for m in messages
    )


def test_full_recitation_reports_nothing_and_tracking_is_unchanged(serve) -> None:
    def run(omission):
        client = serve(PosteriorDouble(_words(), hold=0), omission=omission)
        _, updates = _run(client, 20)
        return updates

    with_check = run(OmissionCheckConfig())
    without = run(None)
    assert _missed(with_check) == _missed(without)
    assert [u["message"] for u in with_check] == [None] * len(with_check)
    track = [(u["status"], u["position"], u["last_valid_position"]) for u in with_check]
    assert track == [(u["status"], u["position"], u["last_valid_position"]) for u in without]


def test_omission_check_never_changes_the_highlight(serve) -> None:
    def run(omission):
        client = serve(PosteriorDouble(_words(skip_ayah="78:3"), hold=0), omission=omission)
        _, updates = _run(client, 20)
        return [(u["status"], u["position"], u["last_valid_position"]) for u in updates]

    assert run(OmissionCheckConfig()) == run(None)


def test_text_aligner_sessions_get_no_omission_check(serve) -> None:
    from backend.app.services.scripted_provider import Script, ScriptedProvider, WordIndex

    words = WordIndex(get_quran_content_service().segmentations())
    script = Script.model_validate({"name": "t", "steps": [{"say": ["1:1:1"]}]})
    service = RecitationService(
        provider=ScriptedProvider(script, words, app_environment="test"),
        limits=LIMITS,
        timeout_ms=5000,
        content=get_quran_content_service(),
        omission=OmissionCheckConfig(),
    )
    try:
        assert service.omission_config is None
    finally:
        service.shutdown()
