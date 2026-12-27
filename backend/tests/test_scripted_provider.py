"""A7: the scripted recognition provider and its development-only safeguards.

The scripted provider is **not speech recognition**: it replays prepared word
tokens, one script step per audio chunk. These tests check the script format,
determinism, incremental delivery, timing and confidence, failure steps, and
that it can never run, or be fallen back to, outside development and tests.
All audio is synthetic.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.api.v1.recitation import build_recitation_service, get_recitation_service
from backend.app.api.v1.schemas import PROVIDER_DISCLOSURE_LABELS, SessionResponse
from backend.app.core.config import get_settings
from backend.app.core.recitation_config import (
    PROVIDER_ENV,
    SCRIPT_ENV,
    ProviderSelectionError,
    load_recitation_config,
)
from backend.app.core.recognition_config import (
    RecognitionSettings,
    ScriptedProviderForbiddenError,
    UnknownEnvironmentError,
)
from backend.app.main import app
from backend.app.services.provider_registry import (
    PROVIDER_FACTORIES,
    ProviderConfigurationError,
    ProviderContext,
    build_provider,
)
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.scripted_provider import (
    SCRIPTED_PROVIDER_ID,
    SCRIPTS_DIR,
    Script,
    ScriptedProvider,
    ScriptedProviderRefusedError,
    ScriptError,
    WordIndex,
    chunk_dbfs,
    compile_script,
    load_script,
)
from ml.tracking.contracts import (
    AudioChunk,
    ProviderUnavailableError,
    check_result_conforms,
)
from ml.tracking.vocabulary import (
    ErrorCode,
    ProviderKind,
    RecognitionStatus,
    UnitType,
)

SESSIONS = "/api/v1/recitation/sessions"


@pytest.fixture(scope="module")
def words() -> WordIndex:
    return WordIndex(get_quran_content_service().segmentations())


def le_chunk(seq: int, value: int = 3000, samples: int = 8000, start_ms: int | None = None):
    body = struct.pack(f"<{samples}h", *([value] * samples))
    return AudioChunk(
        session_id=uuid4(),
        sequence_number=seq,
        stream_start_ms=seq * 500 if start_ms is None else start_ms,
        samples=body,
    )


def provider_for(steps: list[dict], words: WordIndex, **script) -> ScriptedProvider:
    spec = Script.model_validate({"name": "t", "steps": steps, **script})
    return ScriptedProvider(spec, words, app_environment="test")


def run(provider: ScriptedProvider, count: int, **chunk) -> list:
    handle = provider.open_stream(uuid4())
    out = [provider.process(handle, le_chunk(i, **chunk)) for i in range(count)]
    provider.close_stream(handle)
    return out


# ---------------------------------------------------------------------------
# Script format
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "step",
    [
        {},
        {"say": ["1:1:1"], "silence": True},
        {"say": []},
        {"say": ["1:1"]},
        {"say": ["bismillah"]},
        {"text": [" "]},
        {"error": "EMPTY_AUDIO"},  # an invalid-audio code is not a processing error
        {"unusable": "RECOGNITION_FAILED"},
        {"say": ["1:1:1"], "confidence": 1.5},
        {"say": ["1:1:1"], "delay_ms": -1},
        {"say": ["1:1:1"], "position": 3},  # unknown keys are refused
    ],
)
def test_malformed_steps_are_refused(step: dict) -> None:
    with pytest.raises(ValidationError):
        Script.model_validate({"name": "t", "steps": [step]})


def test_script_needs_steps_and_a_known_advance_mode() -> None:
    with pytest.raises(ValidationError):
        Script.model_validate({"name": "t", "steps": []})
    with pytest.raises(ValidationError):
        Script.model_validate({"name": "t", "steps": [{"silence": True}], "advance_on": "x"})


@pytest.mark.parametrize("bad", ["1:1:99", "115:1:1", "1:8:1"])
def test_words_that_do_not_exist_are_refused(words: WordIndex, bad: str) -> None:
    with pytest.raises(ScriptError):
        compile_script(Script.model_validate({"name": "t", "steps": [{"say": [bad]}]}), words)


@pytest.mark.parametrize("bad", ["1:7-1:1", "1:1-1:8", "2:300-2:301"])
def test_bad_ayah_ranges_are_refused(words: WordIndex, bad: str) -> None:
    with pytest.raises(ScriptError):
        compile_script(Script.model_validate({"name": "t", "steps": [{"recite": bad}]}), words)


def test_tokens_are_looked_up_in_the_frozen_corpus(words: WordIndex) -> None:
    """Scripts hold word IDs only; token text is the canonical display text, unchanged."""
    fatiha = get_quran_content_service().get_assembled_passage("1:1-1:7")
    compiled = compile_script(
        Script.model_validate({"name": "t", "steps": [{"recite": "1:1-1:7"}]}), words
    )
    texts = [t for step in compiled if step.kind == "tokens" for t in step.texts]
    assert texts == [w.display_text for w in fatiha.words]
    assert sum(step.kind == "silence" for step in compiled) == 7  # a pause before each Ayah


def test_recite_per_chunk_and_without_pauses(words: WordIndex) -> None:
    compiled = compile_script(
        Script.model_validate(
            {
                "name": "t",
                "steps": [{"recite": "1:1-1:2", "per_chunk": 3, "pause_before_ayah": False}],
            }
        ),
        words,
    )
    assert [len(s.texts) for s in compiled] == [3, 1, 3, 1]  # 4 + 4 words, Ayah by Ayah
    assert all(s.kind == "tokens" for s in compiled)


@pytest.mark.parametrize(
    "name",
    [
        "fatiha_in_order",
        "fatiha_with_mistakes",
        "juz30_opening",
        "drill_provider_unavailable",
        "drill_provider_timeout",
    ],
)
def test_shipped_scripts_load_and_hold_no_arabic_quran_text(words: WordIndex, name: str) -> None:
    script = load_script(name)
    assert compile_script(script, words)
    raw = (SCRIPTS_DIR / f"{name}.json").read_text(encoding="utf-8")
    assert "DEVELOPMENT/TEST ONLY" in json.loads(raw)["description"]
    corpus_words = {
        w.display_text for s in get_quran_content_service().segmentations() for w in s.words
    }
    literal = [t for step in script.steps if getattr(step, "text", None) for t in step.text]
    assert not set(literal) & corpus_words  # literal tokens are never Quran words


@pytest.mark.parametrize("name", ["../default", "Fatiha", "", "a" * 65, "missing_script"])
def test_load_script_refuses_bad_or_missing_names(name: str) -> None:
    with pytest.raises(ScriptError):
        load_script(name)


def test_load_script_reads_only_its_own_directory(tmp_path: Path) -> None:
    (tmp_path / "mine.json").write_text(
        json.dumps({"name": "mine", "steps": [{"silence": True}]}), encoding="utf-8"
    )
    assert load_script("mine", tmp_path).name == "mine"
    with pytest.raises(ScriptError):
        load_script("mine")


# ---------------------------------------------------------------------------
# Provider behaviour
# ---------------------------------------------------------------------------


def test_provider_identifies_itself_as_scripted(words: WordIndex) -> None:
    provider = provider_for([{"silence": True}], words)
    info = provider.info
    assert info.provider_id == SCRIPTED_PROVIDER_ID
    assert info.kind is ProviderKind.SCRIPTED
    assert info.capabilities.emits_tokens and info.capabilities.unit_type is UnitType.WORD
    assert not info.capabilities.emits_frame_posteriors
    assert PROVIDER_DISCLOSURE_LABELS[info.kind].startswith("TEST MODE")
    assert provider.health().ready


def test_one_step_per_chunk_and_silence_after_the_end(words: WordIndex) -> None:
    provider = provider_for(
        [{"say": ["1:1:1"]}, {"silence": True}, {"say": ["1:1:2", "1:1:3"]}], words
    )
    results = run(provider, 5)
    assert [r.status for r in results] == [
        RecognitionStatus.OK,
        RecognitionStatus.NO_SPEECH,
        RecognitionStatus.OK,
        RecognitionStatus.NO_SPEECH,
        RecognitionStatus.NO_SPEECH,
    ]
    assert [len(r.tokens) for r in results] == [1, 0, 2, 0, 0]
    assert [r.sequence_number for r in results] == list(range(5))
    for r in results:
        assert check_result_conforms(r, provider.info) == []


def test_same_script_gives_identical_results(words: WordIndex) -> None:
    steps = [{"recite": "1:1-1:3", "per_chunk": 2}, {"text": ["xyz"], "confidence": 0.3}]
    first = run(provider_for(steps, words), 20)
    second = run(provider_for(steps, words), 20)

    def strip(r):
        return (r.status, r.sequence_number, r.tokens, r.error_code)

    assert [strip(r) for r in first] == [strip(r) for r in second]


def test_each_stream_has_its_own_cursor(words: WordIndex) -> None:
    provider = provider_for([{"say": ["1:1:1"]}, {"say": ["1:1:2"]}], words)
    a, b = provider.open_stream(uuid4()), provider.open_stream(uuid4())
    assert provider.open_stream_count == 2
    ta = provider.process(a, le_chunk(0)).tokens[0].text
    tb = provider.process(b, le_chunk(0)).tokens[0].text
    assert ta == tb  # both start at step one
    provider.close_stream(a)
    provider.close_stream(b)
    provider.close_stream(b)  # closing twice is harmless
    assert provider.open_stream_count == 0
    with pytest.raises(ProviderUnavailableError):
        provider.process(a, le_chunk(1))


def test_token_timing_is_spread_over_the_chunk(words: WordIndex) -> None:
    provider = provider_for([{"say": ["1:1:1", "1:1:2"]}], words)
    handle = provider.open_stream(uuid4())
    tokens = provider.process(handle, le_chunk(4)).tokens  # stream 2000..2500 ms
    assert [(t.start_ms, t.end_ms) for t in tokens] == [(2000, 2250), (2250, 2500)]
    untimed = provider_for([{"say": ["1:1:1"]}], words, token_timing=False)
    h2 = untimed.open_stream(uuid4())
    result = untimed.process(h2, le_chunk(0))
    assert result.tokens[0].start_ms is None and result.tokens[0].end_ms is None
    assert check_result_conforms(result, untimed.info) == []


def test_confidence_is_controlled_by_the_script(words: WordIndex) -> None:
    results = run(
        provider_for(
            [{"say": ["1:1:1"], "confidence": 0.25}, {"recite": "1:2-1:2", "confidence": 0.9}],
            words,
        ),
        3,
    )
    assert results[0].tokens[0].confidence == 0.25
    assert results[1].status is RecognitionStatus.NO_SPEECH  # pause before 1:2
    assert results[2].tokens[0].confidence == 0.9


def test_failure_steps(words: WordIndex) -> None:
    provider = provider_for(
        [{"error": "RECOGNITION_FAILED"}, {"unusable": "UNUSABLE_AUDIO"}, {"unavailable": True}],
        words,
    )
    handle = provider.open_stream(uuid4())
    error = provider.process(handle, le_chunk(0))
    assert (
        error.status is RecognitionStatus.ERROR and error.error_code is ErrorCode.RECOGNITION_FAILED
    )
    assert error.tokens == ()
    invalid = provider.process(handle, le_chunk(1))
    assert (
        invalid.status is RecognitionStatus.INVALID_AUDIO
        and invalid.error_code is ErrorCode.UNUSABLE_AUDIO
    )
    with pytest.raises(ProviderUnavailableError):
        provider.process(handle, le_chunk(2))


def test_delay_is_applied(words: WordIndex) -> None:
    provider = provider_for([{"say": ["1:1:1"], "delay_ms": 120}], words)
    result = run(provider, 1)[0]
    assert result.timings.inference_ms >= 110


def test_voice_mode_waits_for_loud_chunks(words: WordIndex) -> None:
    provider = provider_for([{"say": ["1:1:1"]}, {"say": ["1:1:2"]}], words, advance_on="voice")
    handle = provider.open_stream(uuid4())
    quiet = provider.process(handle, le_chunk(0, value=20))  # about -64 dBFS
    assert quiet.status is RecognitionStatus.NO_SPEECH
    loud = provider.process(handle, le_chunk(1, value=3000))  # about -21 dBFS
    assert loud.tokens and loud.tokens[0].text == words.text("1:1:1")  # nothing was skipped


def test_chunk_dbfs() -> None:
    assert chunk_dbfs(b"") == -math.inf
    assert chunk_dbfs(struct.pack("<4h", 0, 0, 0, 0)) == -math.inf
    assert chunk_dbfs(struct.pack("<2h", 32767, -32767)) == pytest.approx(0.0, abs=0.01)


# ---------------------------------------------------------------------------
# Development-only safeguards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("environment", ["production", "staging", "PRODUCTION", "prod", "", "demo"])
def test_constructor_refuses_anything_but_development_and_test(
    words: WordIndex, environment
) -> None:
    script = Script.model_validate({"name": "t", "steps": [{"silence": True}]})
    with pytest.raises(ScriptedProviderRefusedError):
        ScriptedProvider(script, words, app_environment=environment)


@pytest.mark.parametrize("environment", ["development", "test", " Test "])
def test_constructor_allows_development_and_test(words: WordIndex, environment) -> None:
    script = Script.model_validate({"name": "t", "steps": [{"silence": True}]})
    assert (
        ScriptedProvider(script, words, app_environment=environment).info.kind
        is ProviderKind.SCRIPTED
    )


def settings_for(environment: str) -> dict:
    settings = json.loads(json.dumps(get_settings()))  # deep copy
    settings["app"]["environment"] = environment
    return settings


def test_default_config_selects_no_provider() -> None:
    config = load_recitation_config(settings_for("development"), environ={})
    assert config.recognition.provider_id is None
    assert config.scripted_script == "fatiha_in_order"


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_selecting_scripted_in_production_is_refused(environment: str) -> None:
    with pytest.raises(ScriptedProviderForbiddenError):
        load_recitation_config(settings_for(environment), environ={PROVIDER_ENV: "scripted"})


def test_unknown_environment_is_refused() -> None:
    with pytest.raises(UnknownEnvironmentError):
        load_recitation_config(settings_for("prod"), environ={PROVIDER_ENV: "scripted"})


@pytest.mark.parametrize("value", ["whisper", "auto", "default", "scripted,whisper", "1"])
def test_unknown_selection_is_refused_not_replaced(value: str) -> None:
    with pytest.raises(ProviderSelectionError):
        load_recitation_config(settings_for("development"), environ={PROVIDER_ENV: value})


@pytest.mark.parametrize("value", ["none", "", "NONE"])
def test_none_selects_no_provider(value: str) -> None:
    config = load_recitation_config(settings_for("test"), environ={PROVIDER_ENV: value})
    assert config.recognition.provider_id is None


def test_selection_and_script_from_environment() -> None:
    config = load_recitation_config(
        settings_for("development"),
        environ={PROVIDER_ENV: " Scripted ", SCRIPT_ENV: "juz30_opening"},
    )
    assert config.recognition.provider_id == "scripted"
    assert config.recognition.provider_kind is ProviderKind.SCRIPTED
    assert config.scripted_script == "juz30_opening"


def test_build_recitation_service_with_scripted_in_development() -> None:
    service = build_recitation_service(
        settings_for("development"), environ={PROVIDER_ENV: "scripted"}
    )
    try:
        assert service.provider is not None
        assert service.provider.info.kind is ProviderKind.SCRIPTED
    finally:
        service.shutdown()


def test_missing_script_stops_startup_without_fallback() -> None:
    with pytest.raises(ScriptError):
        build_recitation_service(
            settings_for("development"), environ={PROVIDER_ENV: "scripted", SCRIPT_ENV: "nope"}
        )


def test_registry_guard_refuses_production_even_if_settings_were_not_validated() -> None:
    """Second line of defence: the scripted factory itself refuses production."""
    settings = RecognitionSettings(
        provider_id="scripted", provider_kind=ProviderKind.SCRIPTED, timeout_ms=1000
    )
    context = ProviderContext(
        app_environment="production",
        content=get_quran_content_service(),
        scripted_script="fatiha_in_order",
    )
    with pytest.raises(ScriptedProviderRefusedError):
        build_provider(settings, context=context)
    # The only other registered entry is the real CTC provider, which refuses until G10
    # (backend/tests/test_ctc_provider.py); no factory can substitute another provider.
    assert set(PROVIDER_FACTORIES) == {"scripted", "ctc-baseline"}


def test_registry_never_substitutes_a_provider() -> None:
    context = ProviderContext(
        app_environment="development",
        content=get_quran_content_service(),
        scripted_script="fatiha_in_order",
    )
    with pytest.raises(ProviderConfigurationError):
        build_provider(
            RecognitionSettings(
                provider_id="baseline", provider_kind=ProviderKind.TEMPORARY_BASELINE, timeout_ms=1
            ),
            context=context,
        )
    with pytest.raises(ProviderConfigurationError):  # kind mismatch
        build_provider(
            RecognitionSettings(
                provider_id="scripted", provider_kind=ProviderKind.TRAINED_ACOUSTIC, timeout_ms=1
            ),
            context=context,
        )


# -- application startup --------------------------------------------------------------


@pytest.fixture
def app_env(monkeypatch) -> Iterator[pytest.MonkeyPatch]:
    """Set environment variables for one app start, then restore the cached config."""

    def reset() -> None:
        get_settings.cache_clear()
        if get_recitation_service.cache_info().currsize:
            get_recitation_service().shutdown()
        get_recitation_service.cache_clear()

    reset()
    yield monkeypatch
    monkeypatch.undo()
    reset()


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_production_startup_refuses_the_scripted_provider(app_env, environment: str) -> None:
    app_env.setenv("APP_ENV", environment)
    app_env.setenv(PROVIDER_ENV, "scripted")
    with pytest.raises(ScriptedProviderForbiddenError):
        with TestClient(app):
            pass


def test_startup_refuses_an_unknown_provider(app_env) -> None:
    app_env.setenv("APP_ENV", "development")
    app_env.setenv(PROVIDER_ENV, "whisper")
    with pytest.raises(ProviderSelectionError):
        with TestClient(app):
            pass


def test_startup_refuses_a_missing_script(app_env) -> None:
    app_env.setenv("APP_ENV", "development")
    app_env.setenv(PROVIDER_ENV, "scripted")
    app_env.setenv(SCRIPT_ENV, "does_not_exist")
    with pytest.raises(ScriptError):
        with TestClient(app):
            pass


def test_production_without_a_provider_starts_and_answers_503(app_env) -> None:
    app_env.setenv("APP_ENV", "production")
    app_env.delenv(PROVIDER_ENV, raising=False)
    with TestClient(app) as client:
        response = client.post(SESSIONS, json={"passage_id": "1:1-1:7"})
        assert response.status_code == 503
        assert response.json()["error_code"] == "PROVIDER_UNAVAILABLE"


def test_development_startup_with_scripted_labels_every_session(app_env) -> None:
    app_env.setenv("APP_ENV", "development")
    app_env.setenv(PROVIDER_ENV, "scripted")
    with TestClient(app) as client:
        response = client.post(SESSIONS, json={"passage_id": "1:1-1:7"})
        assert response.status_code == 201, response.text
        session = SessionResponse.model_validate(response.json())
        assert session.provider.kind is ProviderKind.SCRIPTED
        assert (
            session.provider.disclosure_label == "TEST MODE: scripted input, not speech recognition"
        )
        client.delete(f"{SESSIONS}/{session.session_id}")
