"""API-19 and the session service's Tajweed hook. Test doubles only: no model, no real audio.

The posterior provider here is a test double that emits synthetic frame posteriors
built into the test; it is not a recogniser and is never registered in the app.
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1.recitation import get_recitation_service
from backend.app.core.recitation_config import RecitationLimits
from backend.app.main import app
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import RecitationService
from backend.app.services.scripted_provider import Script, ScriptedProvider, WordIndex
from ml.acoustic.letter_units import LETTERS_V1, word_unit_ids
from ml.acoustic.posterior_aligner import PosteriorAligner
from ml.analysis.tajweed import AssessmentSettings, MeasurementSettings, find_rule_sites
from ml.analysis.tajweed_live import LiveSettings
from ml.tests.posterior_script import frame_row
from ml.tracking.contracts import (
    AUDIO_CONTENT_TYPE,
    AudioChunk,
    FramePosteriors,
    ProviderCapabilities,
    ProviderHealth,
    ProviderInfo,
    RecognitionResult,
    RecognitionTimings,
)
from ml.tracking.vocabulary import ProviderKind, RecognitionStatus, UnitType

SESSIONS = "/api/v1/recitation/sessions"
PASSAGE = "78:1-78:5"
FRAMES_PER_CHUNK = 25  # 0.5 s at 20 ms
LIMITS = RecitationLimits(
    max_chunk_samples=16000,
    max_chunks_per_session=400,
    max_session_age_seconds=7200,
    inactivity_timeout_seconds=600,
    max_concurrent_sessions=8,
    ended_session_retention_seconds=600,
    max_retained_ended_sessions=64,
)
TAJWEED = LiveSettings(
    measurement=MeasurementSettings(
        pause_floor_db=35.0, max_pause_frames=8, qalqalah_window_frames=8
    ),
    assessment=AssessmentSettings(
        muttasil_counts=4,
        lazim_counts=6,
        ghunnah_counts=2,
        munfasil_counts=None,
        assess_ghunnah=True,
    ),
    calibration_min=3,
    max_buffer_s=60.0,
    max_results=200,
)


class _Stream:
    def __init__(self, session_id: UUID) -> None:
        self.session_id = session_id
        self.word = 0
        self.frames = 0


class PosteriorDouble:
    """Emits one passage word per chunk as synthetic posteriors (test double only)."""

    def __init__(self, words: list[tuple[str, str]], hold: int) -> None:
        self.words, self.hold = words, hold
        self.info = ProviderInfo(
            provider_id="posterior-double",
            version="test",
            kind=ProviderKind.SCRIPTED,
            capabilities=ProviderCapabilities(
                unit_type=UnitType.CHAR,
                emits_tokens=False,
                emits_token_timing=False,
                emits_confidence=False,
                emits_frame_posteriors=True,
                unit_inventory_id=LETTERS_V1.inventory_id,
            ),
        )

    def load(self) -> None: ...

    def health(self) -> ProviderHealth:
        return ProviderHealth(ready=True)

    def open_stream(self, session_id: UUID) -> _Stream:
        return _Stream(session_id)

    def close_stream(self, handle: _Stream) -> None: ...

    def process(self, handle: _Stream, chunk: AudioChunk) -> RecognitionResult:
        blank = LETTERS_V1.blank_index
        rows = []
        if handle.word < len(self.words):
            wid, text = self.words[handle.word]
            holds = {
                s.letter_index: self.hold
                for s in find_rule_sites(wid, text, None)
                if s.rule.value == "MADD_MUTTASIL"
            }
            for k, unit in enumerate(word_unit_ids(text)):
                rows.append(frame_row(unit, LETTERS_V1, 0.9))
                rows.extend(frame_row(blank, LETTERS_V1, 0.9) for _ in range(1 + holds.get(k, 0)))
            handle.word += 1
        while len(rows) < FRAMES_PER_CHUNK:
            rows.append(frame_row(blank, LETTERS_V1, 0.9))
        posteriors = FramePosteriors(
            unit_inventory_id=LETTERS_V1.inventory_id,
            unit_inventory=LETTERS_V1.units,
            blank_index=blank,
            frame_shift_ms=20.0,
            start_ms=handle.frames * 20,
            log_probs=np.vstack(rows).astype(np.float32),
        )
        handle.frames += len(rows)
        return RecognitionResult(
            provider_id=self.info.provider_id,
            provider_kind=self.info.kind,
            provider_version=self.info.version,
            sequence_number=chunk.sequence_number,
            status=RecognitionStatus.OK,
            timings=RecognitionTimings(inference_ms=0.0),
            frame_posteriors=posteriors,
        )


def _chunk() -> bytes:
    return struct.pack(f">{8000}h", *([3000] * 8000))


@pytest.fixture
def serve() -> Iterator:
    services: list[RecitationService] = []

    def build(provider, *, tajweed: LiveSettings | None, aligner=None) -> TestClient:
        service = RecitationService(
            provider=provider,
            limits=LIMITS,
            timeout_ms=5000,
            content=get_quran_content_service(),
            aligner=aligner,
            tajweed=tajweed,
        )
        services.append(service)
        app.dependency_overrides[get_recitation_service] = lambda: service
        return TestClient(app)

    yield build
    app.dependency_overrides.pop(get_recitation_service, None)
    for s in services:
        s.shutdown()


def _words() -> list[tuple[str, str]]:
    p = get_quran_content_service().get_assembled_passage(PASSAGE)
    return [(w.word_id, w.display_text) for w in p.words]


def _run(client: TestClient, chunks: int) -> tuple[str, list[dict]]:
    sid = client.post(SESSIONS, json={"passage_id": PASSAGE}).json()["session_id"]
    updates = []
    for seq in range(chunks):
        r = client.post(
            f"{SESSIONS}/{sid}/audio",
            content=_chunk(),
            headers={
                "Content-Type": AUDIO_CONTENT_TYPE,
                "X-Sequence-Number": str(seq),
                "X-Stream-Start-Ms": str(seq * 500),
            },
        )
        assert r.status_code == 200, r.text
        updates.append(r.json())
    return sid, updates


def test_test_mode_reports_tajweed_unavailable(serve) -> None:
    words = WordIndex(get_quran_content_service().segmentations())
    script = Script.model_validate({"name": "t", "steps": [{"say": ["1:1:1"]}]})
    client = serve(ScriptedProvider(script, words, app_environment="test"), tajweed=TAJWEED)
    sid = client.post(SESSIONS, json={"passage_id": "1:1-1:7"}).json()["session_id"]
    body = client.get(f"{SESSIONS}/{sid}/tajweed").json()
    assert body["available"] is False
    assert body["results"] == [] and "TEST MODE" in body["reason"]
    assert "QALQALAH" in body["rules_not_assessed"]


def test_unknown_session_is_404(serve) -> None:
    client = serve(PosteriorDouble(_words(), hold=4), tajweed=TAJWEED, aligner=PosteriorAligner())
    r = client.get(f"{SESSIONS}/{uuid4()}/tajweed")
    assert r.status_code == 404
    assert r.json()["error_code"] == "SESSION_NOT_FOUND"


def test_posterior_provider_gets_results_on_confirmed_words(serve) -> None:
    client = serve(PosteriorDouble(_words(), hold=4), tajweed=TAJWEED, aligner=PosteriorAligner())
    sid, _ = _run(client, 18)
    client.post(f"{SESSIONS}/{sid}/end")
    service = app.dependency_overrides[get_recitation_service]()
    service._tajweed_executor.shutdown(wait=True)  # let the worker finish before reading
    body = client.get(f"{SESSIONS}/{sid}/tajweed").json()
    assert body["available"] is True
    assert body["results"], body
    assert all(r["validated"] is False for r in body["results"])
    ids = {w for w, _ in _words()}
    assert all(r["word_id"] in ids for r in body["results"])
    assert {r["outcome"] for r in body["results"]} <= {
        "POSSIBLE_ISSUE",
        "NO_ISSUE_DETECTED",
        "UNCERTAIN",
        "NOT_ASSESSED",
    }


def test_tajweed_does_not_change_tracking(serve) -> None:
    def statuses(tajweed):
        client = serve(
            PosteriorDouble(_words(), hold=4), tajweed=tajweed, aligner=PosteriorAligner()
        )
        _, updates = _run(client, 18)
        return [(u["status"], u["last_valid_position"]) for u in updates]

    assert statuses(None) == statuses(TAJWEED)


# -- D-007 activation gate ------------------------------------------------------------------------


def test_live_tajweed_is_off_without_a_d007_approval() -> None:
    from backend.app.api.v1.recitation import build_recitation_service
    from backend.app.core.recitation_config import PROVIDER_ENV
    from backend.tests.test_scripted_provider import settings_for

    service = build_recitation_service(
        settings_for("development"), environ={PROVIDER_ENV: "scripted"}
    )
    try:
        assert service.tajweed_settings is None
    finally:
        service.shutdown()


@pytest.mark.parametrize("value", ["yes", "G10:D-052", "D-0077", "approved"])
def test_a_malformed_tajweed_approval_stops_startup(value) -> None:
    from backend.app.api.v1.recitation import build_recitation_service
    from backend.app.core.recitation_config import PROVIDER_ENV
    from backend.tests.test_scripted_provider import settings_for
    from ml.analysis.tajweed_live import TajweedActivationRefusedError

    with pytest.raises(TajweedActivationRefusedError):
        build_recitation_service(
            settings_for("development"),
            environ={PROVIDER_ENV: "scripted", "TAJWEED_ASSESSMENT_APPROVAL": value},
        )


def test_a_d007_approval_alone_does_not_assess_test_mode_audio() -> None:
    """The scripted provider emits no frame posteriors, so no analyzer exists (G10 also needed)."""
    from backend.app.api.v1.recitation import build_recitation_service
    from backend.app.core.recitation_config import PROVIDER_ENV
    from backend.tests.test_scripted_provider import settings_for

    service = build_recitation_service(
        settings_for("development"),
        environ={PROVIDER_ENV: "scripted", "TAJWEED_ASSESSMENT_APPROVAL": "D-007:test"},
    )
    try:
        assert service.tajweed_settings is not None
        assert service.tajweed_settings.assessment.assess_ghunnah is False
        assert service._tajweed_executor is None
    finally:
        service.shutdown()


def test_mvp_settings_match_the_study() -> None:
    from ml.analysis.tajweed_live import mvp_live_settings

    s = mvp_live_settings()
    assert (s.assessment.muttasil_counts, s.assessment.lazim_counts) == (4, 6)
    assert s.assessment.munfasil_counts is None
    assert s.assessment.assess_ghunnah is False
    assert s.calibration_min == 3
    assert mvp_live_settings(munfasil_counts=4).assessment.munfasil_counts == 4


def test_report_scope_follows_the_settings() -> None:
    from ml.analysis.tajweed_live import mvp_live_settings, rule_scope

    assessed, not_assessed = rule_scope(mvp_live_settings().assessment)
    assert assessed == ["MADD_MUTTASIL", "MADD_LAZIM"]
    assert "GHUNNAH" in not_assessed and "MADD_MUNFASIL" in not_assessed
    assert "QALQALAH" in not_assessed
    assessed, not_assessed = rule_scope(mvp_live_settings(munfasil_counts=4).assessment)
    assert "MADD_MUNFASIL" in assessed and "MADD_MUNFASIL" not in not_assessed
