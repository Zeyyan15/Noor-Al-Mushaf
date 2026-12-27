"""A7: end-to-end pipeline tests with the scripted provider.

Path under test: synthetic big-endian L16 chunk -> API-03 -> wire conversion ->
``ScriptedProvider`` -> real A4 ``TextTokenAligner`` -> real A4
``PassageWordTracker`` -> ``TrackingUpdate`` JSON. Only the recogniser is
scripted; every position comes from the A4 aligner and tracker.

**This proves the pipeline and its safety rules, not recognition accuracy.**
The scripted provider is not speech recognition. All audio is synthetic.
"""

from __future__ import annotations

import struct
import threading
from collections.abc import Callable, Iterator
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1.recitation import get_recitation_service
from backend.app.api.v1.schemas import (
    EndSessionResponse,
    ErrorBody,
    SessionResponse,
    TrackingUpdate,
)
from backend.app.core.recitation_config import RecitationLimits
from backend.app.main import app
from backend.app.services.quran_content import get_quran_content_service
from backend.app.services.recitation_sessions import (
    REASON_SESSION_CAPACITY,
    SESSION_CAPACITY_MESSAGE,
    RecitationService,
)
from backend.app.services.scripted_provider import Script, ScriptedProvider, WordIndex
from ml.data.quran_passages import AssembledPassage
from ml.tracking.contracts import AUDIO_CONTENT_TYPE
from ml.tracking.identical_ayahs import build_identical_ayah_index
from ml.tracking.text_aligner import AlignerConfig, TextTokenAligner
from ml.tracking.vocabulary import (
    ErrorCode,
    ProviderKind,
    SessionState,
    TrackingEvent,
    TrackingStatus,
    UncertaintyReason,
)
from ml.tracking.word_tracker import PassageWordTracker, TrackerConfig

SESSIONS = "/api/v1/recitation/sessions"
FATIHA = "1:1-1:7"
JUZ30 = "78:1-114:6"
CHUNK_SAMPLES = 8000

IDENTICAL_DISPLAY_PAIRS = [
    ("83:9", "83:20"),
    ("83:23", "83:35"),
    ("84:2", "84:5"),
    ("109:3", "109:5"),
]
MATCHING_TEXT_PAIRS = [("79:33", "80:32"), ("82:13", "83:22")]
ALL_PAIRS = IDENTICAL_DISPLAY_PAIRS + MATCHING_TEXT_PAIRS
ALL_COPIES = [(copy, pair) for pair in ALL_PAIRS for copy in pair]
RULE2_ALIGNER = AlignerConfig(restart_penalty=3.0)  # as in the A4 D-027 tests
NOT_QURAN = ["كتاب", "قلم", "شمس", "قمر", "نجم", "بحر", "جبل", "ريح"]

LIMITS = RecitationLimits(
    max_chunk_samples=16000,
    max_chunks_per_session=400,
    max_session_age_seconds=7200,
    inactivity_timeout_seconds=600,
    max_concurrent_sessions=8,
    ended_session_retention_seconds=600,
    max_retained_ended_sessions=64,
)


# ---------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def be_chunk(value: int = 3000, samples: int = CHUNK_SAMPLES) -> bytes:
    return struct.pack(f">{samples}h", *([value] * samples))


class Pipeline:
    """One service with a real ScriptedProvider, reached through the real HTTP app."""

    def __init__(self, service: RecitationService, provider: ScriptedProvider, clock: Clock):
        self.service = service
        self.provider = provider
        self.clock = clock
        self.client = TestClient(app)
        self.seq: dict[str, int] = {}

    def create(self, passage_id: str = FATIHA, expect: int = 201, **extra):
        response = self.client.post(SESSIONS, json={"passage_id": passage_id, **extra})
        assert response.status_code == expect, response.text
        if expect != 201:
            return response
        sid = response.json()["session_id"]
        self.seq[sid] = 0
        return sid

    def post(self, sid: str, seq: int, body: bytes | None = None):
        return self.client.post(
            f"{SESSIONS}/{sid}/audio",
            content=be_chunk() if body is None else body,
            headers={
                "Content-Type": AUDIO_CONTENT_TYPE,
                "X-Sequence-Number": str(seq),
                "X-Stream-Start-Ms": str(seq * 500),
                "X-Capture-Start-Ts": "1.0",
            },
        )

    def send(self, sid: str, body: bytes | None = None):
        """Send the next chunk in order; returns the raw response."""
        response = self.post(sid, self.seq[sid], body)
        consumed = response.status_code == 200 or (
            response.status_code >= 400 and (response.json() or {}).get("recitation") is not None
        )
        if consumed:
            self.seq[sid] += 1
        return response

    def run(self, sid: str, count: int) -> list[TrackingUpdate]:
        """Send ``count`` chunks that must all be processed (HTTP 200)."""
        out = []
        for _ in range(count):
            response = self.send(sid)
            assert response.status_code == 200, response.text
            out.append(TrackingUpdate.model_validate(response.json()))
        return out


@pytest.fixture(scope="module")
def words() -> WordIndex:
    return WordIndex(get_quran_content_service().segmentations())


@pytest.fixture(scope="module")
def juz30() -> AssembledPassage:
    return get_quran_content_service().get_assembled_passage(JUZ30)


@pytest.fixture(scope="module")
def fatiha() -> AssembledPassage:
    return get_quran_content_service().get_assembled_passage(FATIHA)


@pytest.fixture
def pipeline(words) -> Iterator[Callable[..., Pipeline]]:
    services: list[RecitationService] = []

    def build(
        steps: list[dict],
        *,
        limits: RecitationLimits = LIMITS,
        aligner_config: AlignerConfig | None = None,
        tracker_config: TrackerConfig | None = None,
        timeout_ms: int = 2000,
        **script,
    ) -> Pipeline:
        spec = Script.model_validate({"name": "e2e", "steps": steps, **script})
        provider = ScriptedProvider(spec, words, app_environment="test")
        clock = Clock()
        service = RecitationService(
            provider=provider,
            limits=limits,
            timeout_ms=timeout_ms,
            content=get_quran_content_service(),
            aligner=TextTokenAligner(aligner_config) if aligner_config else None,
            tracker=PassageWordTracker(tracker_config) if tracker_config else None,
            clock=clock,
        )
        services.append(service)
        app.dependency_overrides[get_recitation_service] = lambda: service
        return Pipeline(service, provider, clock)

    yield build
    app.dependency_overrides.pop(get_recitation_service, None)
    for service in services:
        service.shutdown()


def say(passage: AssembledPassage, positions, confidence: float | None = None) -> list[dict]:
    """One step per word: the canonical word ID at each passage position."""
    step = {} if confidence is None else {"confidence": confidence}
    return [{"say": [passage.words[p].word_id], **step} for p in positions]


def ayah_positions(passage: AssembledPassage, ayah_id: str) -> list[int]:
    return [w.passage_word_index for w in passage.words if w.ayah_id == ayah_id]


def recite(*ayahs: str, pause: bool = True) -> list[dict]:
    return [{"recite": f"{a}-{a}", "pause_before_ayah": pause} for a in ayahs]


def confirmed(updates: list[TrackingUpdate]) -> list[int]:
    return [u.position for u in updates if u.status is TrackingStatus.POSITION_AVAILABLE]


def assert_highlight_safety(updates: list[TrackingUpdate], start: int | None = None) -> None:
    """D-006 on the wire: only POSITION_AVAILABLE moves the highlight; others keep it."""
    highlight = start
    for u in updates:
        if u.status is TrackingStatus.POSITION_AVAILABLE:
            assert u.position is not None and u.word_id is not None
            assert u.last_valid_position == u.position
            highlight = u.position
        else:
            assert u.position is None and u.word_id is None
            assert u.last_valid_position == highlight, u


def shift(ayah_id: str, delta: int) -> str:
    surah, ayah = map(int, ayah_id.split(":"))
    return f"{surah}:{ayah + delta}"


def preceding(p: AssembledPassage, ayah_id: str, count: int) -> list[str]:
    order = list(dict.fromkeys(w.ayah_id for w in p.words))
    i = order.index(ayah_id)
    return order[max(0, i - count) : i]


def resolving(p: AssembledPassage, ayah_id: str) -> list[str]:
    repeated = {c.ayah_id for g in build_identical_ayah_index(p).groups for c in g.copies}
    order = list(dict.fromkeys(w.ayah_id for w in p.words))
    out = []
    for nxt in order[order.index(ayah_id) + 1 :]:
        out.append(nxt)
        if nxt not in repeated:
            return out
    raise AssertionError(ayah_id)


def copy_positions(p: AssembledPassage, pair) -> dict[str, set[int]]:
    return {c: set(ayah_positions(p, c)) for c in pair}


def wrong_copy_never_confirmed(p, updates, recited, pair) -> None:
    for copy, positions in copy_positions(p, pair).items():
        if copy != recited:
            assert not set(confirmed(updates)) & positions, f"wrong copy {copy} confirmed"


def step_count(pl: Pipeline) -> int:
    return len(pl.provider.steps)


# ---------------------------------------------------------------------------
# Normal operation
# ---------------------------------------------------------------------------


def test_al_fatiha_in_order_end_to_end(pipeline, fatiha) -> None:
    pl = pipeline([{"recite": FATIHA}])
    sid = pl.create()
    session = SessionResponse.model_validate(pl.client.get(f"{SESSIONS}/{sid}").json())
    assert session.provider.kind is ProviderKind.SCRIPTED
    assert session.provider.disclosure_label.startswith("TEST MODE")

    updates = pl.run(sid, step_count(pl))
    assert [u.sequence_number for u in updates] == list(range(len(updates)))
    assert all(u.provider_kind is ProviderKind.SCRIPTED for u in updates)
    assert_highlight_safety(updates)
    got = confirmed(updates)
    assert got == sorted(got)
    assert got[-1] == fatiha.total_words - 1
    assert updates[-1].word_id == "1:7:9"
    # Every Ayah boundary is crossed with a confirmed word in the new Ayah.
    ayahs = {fatiha.words[p].ayah_id for p in got}
    assert {"1:2", "1:3", "1:4", "1:5", "1:6", "1:7"} <= ayahs
    for u in updates:
        if u.word_id is not None:
            assert fatiha.words[u.position].word_id == u.word_id


def test_incremental_tokens_several_words_per_chunk(pipeline, fatiha) -> None:
    pl = pipeline([{"recite": FATIHA, "per_chunk": 3, "pause_before_ayah": False}])
    sid = pl.create()
    updates = pl.run(sid, step_count(pl))
    assert len(updates) < fatiha.total_words  # fewer chunks than words
    assert confirmed(updates)[-1] == fatiha.total_words - 1
    assert_highlight_safety(updates)


def test_after_the_script_ends_chunks_are_silence_and_keep_the_highlight(pipeline, fatiha) -> None:
    pl = pipeline([{"recite": FATIHA}])
    sid = pl.create()
    pl.run(sid, step_count(pl))
    tail = pl.run(sid, 3)
    assert all(u.status is not TrackingStatus.POSITION_AVAILABLE for u in tail)
    assert all(u.last_valid_position == fatiha.total_words - 1 for u in tail)


def test_juz30_surah_boundary_and_passage_end(pipeline, juz30) -> None:
    pl = pipeline(recite("78:38", "78:39", "78:40", "79:1", "79:2"))
    sid = pl.create(JUZ30)
    updates = pl.run(sid, step_count(pl))
    assert_highlight_safety(updates)
    assert updates[-1].word_id.startswith("79:2:")

    end = pipeline(recite("114:4", "114:5", "114:6"))
    sid = end.create(JUZ30)
    updates = end.run(sid, step_count(end))
    assert updates[-1].position == juz30.total_words - 1
    assert updates[-1].word_id == "114:6:3"


def test_juz30_opening_script_from_config(pipeline, juz30) -> None:
    pl = pipeline(recite("78:1", "78:2", "78:3"))
    sid = pl.create(JUZ30)
    updates = pl.run(sid, step_count(pl))
    assert updates[-1].word_id == juz30.words[ayah_positions(juz30, "78:3")[-1]].word_id


def test_resume_from_position_is_only_a_starting_highlight(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, [20, 21, 22]))
    sid = pl.create(resume_from_position=19)
    updates = pl.run(sid, 3)
    assert_highlight_safety(updates, start=19)


# ---------------------------------------------------------------------------
# Difficult input
# ---------------------------------------------------------------------------


def test_repeated_word_confirmed_at_its_own_position(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 10)))
    sid = pl.create()
    updates = pl.run(sid, 10)
    assert updates[-1].word_id == "1:3:2" and updates[-1].position == 9


def test_skipped_word_is_reported_and_never_confirmed(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, list(range(0, 10)) + list(range(11, 17))))
    sid = pl.create()
    updates = pl.run(sid, 16)
    assert_highlight_safety(updates)
    assert confirmed(updates)[-1] == 16
    assert 10 not in confirmed(updates)
    assert any(TrackingEvent.SKIP_DETECTED in u.events for u in updates)


def test_wrong_word_keeps_the_highlight_then_resyncs(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 10)) + [{"text": ["قلم"]}] + say(fatiha, range(11, 14)))
    sid = pl.create()
    updates = pl.run(sid, 14)
    assert_highlight_safety(updates)
    assert updates[10].status is not TrackingStatus.POSITION_AVAILABLE
    assert updates[10].last_valid_position == 9
    assert updates[-1].position == 13


def test_extra_word_inside_a_chunk_does_not_invent_a_position(pipeline, fatiha) -> None:
    steps = say(fatiha, range(0, 8)) + [{"text": ["شمس", "قمر"]}] + say(fatiha, range(8, 12))
    pl = pipeline(steps)
    sid = pl.create()
    updates = pl.run(sid, len(steps))
    assert_highlight_safety(updates)
    assert updates[8].status is not TrackingStatus.POSITION_AVAILABLE
    assert updates[-1].position == 11


def test_restarting_an_ayah_moves_back_with_a_restart_event(pipeline, fatiha) -> None:
    steps = (
        say(fatiha, range(0, 20)) + [{"silence": True}] + say(fatiha, ayah_positions(fatiha, "1:6"))
    )
    pl = pipeline(steps)
    sid = pl.create()
    updates = pl.run(sid, len(steps))
    assert_highlight_safety(updates)
    back = [u for u in updates[21:] if u.status is TrackingStatus.POSITION_AVAILABLE]
    assert back and back[-1].position == ayah_positions(fatiha, "1:6")[-1]
    assert any(TrackingEvent.RESTART in u.events for u in back)


def test_low_confidence_is_never_confirmed(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 6), confidence=0.1))
    sid = pl.create()
    updates = pl.run(sid, 6)
    assert confirmed(updates) == []
    assert updates[-1].status is TrackingStatus.UNCERTAIN
    assert all(u.last_valid_position is None for u in updates)


def test_off_passage_speech_keeps_the_highlight(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 8)) + [{"text": [w]} for w in NOT_QURAN])
    sid = pl.create()
    updates = pl.run(sid, 16)
    assert_highlight_safety(updates)
    assert updates[-1].status is TrackingStatus.OFF_PASSAGE
    assert updates[-1].last_valid_position == 7


def test_off_passage_from_the_start_never_creates_a_position(pipeline) -> None:
    pl = pipeline([{"text": [w]} for w in NOT_QURAN])
    sid = pl.create()
    updates = pl.run(sid, len(NOT_QURAN))
    assert confirmed(updates) == []
    assert all(u.last_valid_position is None for u in updates)


def test_another_passage_spoken_aligns_badly_not_falsely(pipeline) -> None:
    """The provider never sees the passage; Juz 30 words against Al-Fatiha find nothing."""
    pl = pipeline(recite("78:1", "78:2", "78:3", "78:4"))
    sid = pl.create(FATIHA)
    updates = pl.run(sid, step_count(pl))
    assert_highlight_safety(updates)
    # Only the Basmala at the start of 78:1 is shared with Al-Fatiha (1:1).
    for position in confirmed(updates):
        assert position <= 3


# ---------------------------------------------------------------------------
# D-027: the six identical-text pairs, end to end
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_isolated_copy_is_never_confirmed(pipeline, juz30, copy, pair) -> None:
    pl = pipeline(recite(copy), token_timing=False)
    sid = pl.create(JUZ30)
    updates = pl.run(sid, step_count(pl))
    for positions in copy_positions(juz30, pair).values():
        assert not set(confirmed(updates)) & positions
    assert updates[-1].status is TrackingStatus.UNCERTAIN
    assert updates[-1].uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED
    assert updates[-1].last_valid_position is None


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_copy_waits_for_the_following_ayah(pipeline, juz30, copy, pair) -> None:
    after = resolving(juz30, copy)
    pl = pipeline(recite(shift(copy, -1), copy, *after), token_timing=False)
    sid = pl.create(JUZ30)
    lead = pl.run(sid, 1 + len(ayah_positions(juz30, shift(copy, -1))))
    kept = lead[-1].last_valid_position
    during = pl.run(sid, 1 + len(ayah_positions(juz30, copy)))
    assert all(u.status is not TrackingStatus.POSITION_AVAILABLE for u in during)
    assert all(u.last_valid_position == kept for u in during)  # D-006 on the wire
    assert any(u.uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED for u in during)
    rest = pl.run(sid, step_count(pl) - len(lead) - len(during))
    updates = lead + during + rest
    assert_highlight_safety(updates)
    assert updates[-1].status is TrackingStatus.POSITION_AVAILABLE
    assert updates[-1].position == ayah_positions(juz30, after[-1])[-1]
    wrong_copy_never_confirmed(juz30, updates, copy, pair)
    assert (
        not set(confirmed(updates)) & copy_positions(juz30, pair)[copy]
    )  # no display-then-correct
    resolved = {p for a in after for p in ayah_positions(juz30, a)}
    first = next(
        u for u in rest if u.status is TrackingStatus.POSITION_AVAILABLE and u.position in resolved
    )
    assert TrackingEvent.AMBIGUITY_RESOLVED in first.events


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_same_breath_never_confirms_the_wrong_copy(pipeline, juz30, copy, pair) -> None:
    pl = pipeline(recite(shift(copy, -1), copy, shift(copy, 1), pause=False), token_timing=False)
    sid = pl.create(JUZ30)
    updates = pl.run(sid, step_count(pl))
    assert_highlight_safety(updates)
    wrong_copy_never_confirmed(juz30, updates, copy, pair)


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_same_breath_lead_in_with_rule2_aligner_is_safe(pipeline, juz30, copy, pair) -> None:
    pl = pipeline(
        recite(*preceding(juz30, copy, 2), copy, pause=False),
        aligner_config=RULE2_ALIGNER,
        token_timing=False,
    )
    sid = pl.create(JUZ30)
    updates = pl.run(sid, step_count(pl))
    assert_highlight_safety(updates)
    wrong_copy_never_confirmed(juz30, updates, copy, pair)


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_a_pause_before_the_copy_cancels_the_lead_in(pipeline, juz30, copy, pair) -> None:
    steps = recite(*preceding(juz30, copy, 2), pause=False) + recite(copy, pause=True)
    pl = pipeline(steps, aligner_config=RULE2_ALIGNER, token_timing=False)
    sid = pl.create(JUZ30)
    updates = pl.run(sid, step_count(pl))
    for positions in copy_positions(juz30, pair).values():
        assert not set(confirmed(updates)) & positions
    assert updates[-1].uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_below_the_repeat_margin_stays_uncertain(pipeline, juz30, copy, pair) -> None:
    pl = pipeline(
        recite(*preceding(juz30, copy, 2), copy, pause=False),
        aligner_config=RULE2_ALIGNER,
        tracker_config=TrackerConfig(min_repeat_margin=1000.0),
        token_timing=False,
    )
    sid = pl.create(JUZ30)
    updates = pl.run(sid, step_count(pl))
    for positions in copy_positions(juz30, pair).values():
        assert not set(confirmed(updates)) & positions
    assert updates[-1].uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED


@pytest.mark.parametrize(("copy", "pair"), ALL_COPIES)
def test_d027_a_resumed_position_is_not_evidence(pipeline, juz30, copy, pair) -> None:
    before = ayah_positions(juz30, copy)[0] - 1
    pl = pipeline(recite(copy), token_timing=False)
    sid = pl.create(JUZ30, resume_from_position=before)
    updates = pl.run(sid, step_count(pl))
    for positions in copy_positions(juz30, pair).values():
        assert not set(confirmed(updates)) & positions
    assert updates[-1].last_valid_position == before


def test_d027_chained_copy_83_22_waits_for_83_24(pipeline, juz30) -> None:
    pl = pipeline(recite("83:21", "83:22", "83:23", "83:24"), token_timing=False)
    sid = pl.create(JUZ30)
    head = pl.run(
        sid, 2 + len(ayah_positions(juz30, "83:21")) + len(ayah_positions(juz30, "83:22"))
    )
    kept = head[-1].last_valid_position
    chained = pl.run(sid, 1 + len(ayah_positions(juz30, "83:23")))
    assert all(u.status is not TrackingStatus.POSITION_AVAILABLE for u in chained)
    assert all(u.last_valid_position == kept for u in chained)
    tail = pl.run(sid, step_count(pl) - len(head) - len(chained))
    updates = head + chained + tail
    assert updates[-1].position == ayah_positions(juz30, "83:24")[-1]
    for pair in [("82:13", "83:22"), ("83:23", "83:35")]:
        for positions in copy_positions(juz30, pair).values():
            assert not set(confirmed(updates)) & positions


@pytest.mark.parametrize(
    ("passage_id", "ayahs"),
    [
        ("84:1-84:5", ["84:4", "84:5"]),
        ("79:33-80:32", ["80:31", "80:32"]),
        ("82:13-83:22", ["83:21", "83:22"]),
    ],
)
def test_d027_passage_ending_on_an_unresolved_copy_stays_uncertain(
    pipeline, passage_id, ayahs
) -> None:
    """U6: the passage ends on a copy, so no following Ayah can ever resolve it."""
    passage = get_quran_content_service().get_assembled_passage(passage_id)
    copies = {c.ayah_id for g in build_identical_ayah_index(passage).groups for c in g.copies}
    assert ayahs[-1] in copies
    pl = pipeline(recite(*ayahs), token_timing=False)
    sid = pl.create(passage_id)
    updates = pl.run(sid, step_count(pl))
    assert_highlight_safety(updates)
    assert all(passage.words[p].ayah_id not in copies for p in confirmed(updates))
    assert updates[-1].status is TrackingStatus.UNCERTAIN
    assert updates[-1].uncertainty_reason is UncertaintyReason.IDENTICAL_AYAH_UNRESOLVED


# ---------------------------------------------------------------------------
# Failures: highlight safety on error responses
# ---------------------------------------------------------------------------


def last_valid_from_error(response) -> tuple[ErrorBody, int | None]:
    body = ErrorBody.model_validate(response.json())
    assert body.recitation is not None
    return body, body.recitation.last_valid_position


def test_provider_failures_keep_the_highlight(pipeline, fatiha) -> None:
    steps = (
        say(fatiha, range(0, 10))
        + [{"error": "RECOGNITION_FAILED"}, {"unusable": "UNUSABLE_AUDIO"}, {"unavailable": True}]
        + say(fatiha, range(10, 13))
    )
    pl = pipeline(steps)
    sid = pl.create()
    updates = pl.run(sid, 10)
    assert updates[-1].position == 9

    failed = pl.send(sid)
    assert failed.status_code == 500
    body, kept = last_valid_from_error(failed)
    assert body.error_code is ErrorCode.RECOGNITION_FAILED
    assert body.recitation.status is TrackingStatus.PROCESSING_ERROR and kept == 9

    invalid = pl.send(sid)
    assert invalid.status_code == 422
    body, kept = last_valid_from_error(invalid)
    assert body.recitation.status is TrackingStatus.INVALID_AUDIO and kept == 9

    unavailable = pl.send(sid)
    assert unavailable.status_code == 503
    body, kept = last_valid_from_error(unavailable)
    assert body.error_code is ErrorCode.PROVIDER_UNAVAILABLE and kept == 9

    session = pl.client.get(f"{SESSIONS}/{sid}").json()
    assert session["last_valid_position"] == 9  # the failures did not move it
    rest = pl.run(sid, 3)
    assert_highlight_safety(rest, start=9)
    assert rest[-1].position == 12


def test_malformed_audio_never_reaches_the_provider_or_moves_the_highlight(
    pipeline, fatiha
) -> None:
    pl = pipeline(say(fatiha, range(0, 12)))
    sid = pl.create()
    pl.run(sid, 10)
    odd = pl.send(sid, body=b"\x00\x01\x02")
    assert odd.status_code == 400
    _, kept = last_valid_from_error(odd)
    assert kept == 9
    empty = pl.send(sid, body=b"")
    assert empty.status_code == 422
    assert pl.client.get(f"{SESSIONS}/{sid}").json()["last_valid_position"] == 9
    # The script did not advance for rejected audio: the next words follow on.
    rest = pl.run(sid, 2)
    assert rest[-1].position == 11


def test_provider_timeout_keeps_the_highlight_and_recovers(pipeline, fatiha) -> None:
    steps = say(fatiha, range(0, 10)) + [{"say": [fatiha.words[10].word_id], "delay_ms": 600}]
    steps += say(fatiha, range(10, 14))
    pl = pipeline(steps, timeout_ms=200)
    sid = pl.create()
    pl.run(sid, 10)
    slow = pl.send(sid)
    assert slow.status_code == 503
    body, kept = last_valid_from_error(slow)
    assert body.error_code is ErrorCode.PROVIDER_TIMEOUT and kept == 9
    # A fresh provider stream follows; its script starts again from the top,
    # which aligns as a restart, never as a false forward position.
    after = pl.run(sid, 3)
    assert_highlight_safety(after, start=9)


def test_provider_exception_is_recognition_failed_and_keeps_the_highlight(
    pipeline, fatiha, monkeypatch
) -> None:
    pl = pipeline(say(fatiha, range(0, 12)))
    sid = pl.create()
    pl.run(sid, 10)

    def crash(*_a, **_k):
        raise RuntimeError("provider bug")

    monkeypatch.setattr(pl.provider, "process", crash)
    response = pl.send(sid)
    assert response.status_code == 500
    body, kept = last_valid_from_error(response)
    assert body.error_code is ErrorCode.RECOGNITION_FAILED and kept == 9
    assert "provider bug" not in response.text  # exception text never reaches the client


def test_unforeseen_failure_closes_the_session(pipeline, fatiha, monkeypatch) -> None:
    pl = pipeline(say(fatiha, range(0, 12)))
    sid = pl.create()
    pl.run(sid, 3)

    def boom(*_a, **_k):
        raise KeyError("unexpected")  # outside the provider: no known failure mapping

    monkeypatch.setattr(pl.service, "_run_pipeline", boom)
    response = pl.send(sid)
    assert response.status_code == 500
    body = ErrorBody.model_validate(response.json())
    assert body.error_code is ErrorCode.INTERNAL_ERROR and body.recitation is None  # D-034
    assert pl.client.get(f"{SESSIONS}/{sid}").json()["state"] == "EXPIRED"
    assert pl.provider.open_stream_count == 0


# ---------------------------------------------------------------------------
# Session lifecycle
# ---------------------------------------------------------------------------


def test_pause_and_resume_continue_the_script_and_numbering(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 16)))
    sid = pl.create()
    first = pl.run(sid, 10)
    assert pl.client.post(f"{SESSIONS}/{sid}/pause").json()["latest_status"] == "PAUSED"
    paused = pl.post(sid, 10)
    assert paused.status_code == 409 and paused.json()["error_code"] == "SESSION_PAUSED"
    assert pl.client.post(f"{SESSIONS}/{sid}/resume").json()["latest_status"] == "WAITING"
    rest = pl.run(sid, 6)
    assert rest[0].sequence_number == 10
    assert_highlight_safety(first + rest)
    assert rest[-1].position == 15


def test_end_closes_the_provider_stream_and_rejects_more_audio(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 5)))
    sid = pl.create()
    assert pl.provider.open_stream_count == 1
    pl.run(sid, 5)
    ended = EndSessionResponse.model_validate(pl.client.post(f"{SESSIONS}/{sid}/end").json())
    assert ended.state is SessionState.ENDED and ended.audio_state_discarded
    assert pl.provider.open_stream_count == 0
    late = pl.post(sid, 5)
    assert late.status_code == 409 and late.json()["error_code"] == "SESSION_NOT_ACTIVE"


def test_expired_session_is_closed_and_released(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 5)))
    sid = pl.create()
    pl.run(sid, 2)
    pl.clock.now += LIMITS.inactivity_timeout_seconds + 1
    assert pl.client.get(f"{SESSIONS}/{sid}").json()["state"] == "EXPIRED"
    assert pl.provider.open_stream_count == 0
    late = pl.post(sid, 2)
    assert late.status_code == 409


def test_unknown_session_is_404(pipeline) -> None:
    pl = pipeline([{"silence": True}])
    response = pl.post("00000000-0000-4000-8000-000000000000", 0)
    assert response.status_code == 404 and response.json()["error_code"] == "SESSION_NOT_FOUND"


def test_duplicate_and_out_of_order_chunks_do_not_advance_the_script(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 12)))
    sid = pl.create()
    pl.run(sid, 10)
    duplicate = pl.post(sid, 9)
    assert duplicate.status_code == 409 and duplicate.json()["error_code"] == "DUPLICATE_SEQUENCE"
    gap = pl.post(sid, 12)
    assert gap.status_code == 409 and gap.json()["error_code"] == "SEQUENCE_GAP"
    rest = pl.run(sid, 2)
    assert rest[-1].position == 11  # neither rejected chunk consumed a script step


def test_backend_restart_forgets_sessions(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 5)))
    sid = pl.create()
    pl.run(sid, 2)
    restarted = pipeline(say(fatiha, range(0, 5)))  # a new process: a new, empty service
    response = restarted.post(sid, 2)
    assert response.status_code == 404 and response.json()["error_code"] == "SESSION_NOT_FOUND"


# ---------------------------------------------------------------------------
# Concurrency and cleanup
# ---------------------------------------------------------------------------


def test_eight_concurrent_sessions_then_busy_then_cleanup(pipeline, fatiha) -> None:
    pl = pipeline([{"recite": FATIHA}])
    sids = [pl.create() for _ in range(LIMITS.max_concurrent_sessions)]
    busy = pl.create(expect=503)
    body = ErrorBody.model_validate(busy.json())
    assert body.details == {"reason": REASON_SESSION_CAPACITY}
    assert body.message == SESSION_CAPACITY_MESSAGE
    assert pl.provider.open_stream_count == LIMITS.max_concurrent_sessions

    results: dict[str, list[TrackingUpdate]] = {}
    errors: list[BaseException] = []
    total = step_count(pl)

    def recite_all(sid: str) -> None:
        try:
            client = TestClient(app)
            out = []
            for seq in range(total):
                r = client.post(
                    f"{SESSIONS}/{sid}/audio",
                    content=be_chunk(),
                    headers={
                        "Content-Type": AUDIO_CONTENT_TYPE,
                        "X-Sequence-Number": str(seq),
                        "X-Stream-Start-Ms": str(seq * 500),
                    },
                )
                assert r.status_code == 200, r.text
                out.append(TrackingUpdate.model_validate(r.json()))
            results[sid] = out
        except BaseException as exc:  # surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=recite_all, args=(s,)) for s in sids]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    assert not errors, errors
    for sid in sids:
        updates = results[sid]
        assert {u.session_id for u in updates} == {UUID(sid)}
        assert confirmed(updates)[-1] == fatiha.total_words - 1  # sessions do not interfere
    for sid in sids:
        pl.client.post(f"{SESSIONS}/{sid}/end")
    assert pl.provider.open_stream_count == 0
    assert pl.service.live_session_count == 0
    assert pl.create()  # capacity is free again


# ---------------------------------------------------------------------------
# A10: the shipped failure-drill scripts behave as the manual procedure says
# ---------------------------------------------------------------------------


def _drill(name: str) -> dict:
    import json

    from backend.app.services.scripted_provider import SCRIPTS_DIR

    raw = json.loads((SCRIPTS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return {"steps": raw["steps"], "advance_on": raw["advance_on"]}


def test_drill_provider_unavailable_matches_the_manual_procedure(pipeline) -> None:
    """M-03: one 503 that keeps the highlight, then three 503s in a row."""
    pl = pipeline(**_drill("drill_provider_unavailable"))
    sid = pl.create()
    codes, kept = [], []
    for _ in range(11):
        response = pl.send(sid)
        if response.status_code == 200:
            codes.append(200)
            kept.append(TrackingUpdate.model_validate(response.json()).last_valid_position)
        else:
            body, last = last_valid_from_error(response)
            assert response.status_code == 503 and body.error_code is ErrorCode.PROVIDER_UNAVAILABLE
            codes.append(503)
            kept.append(last)
    # Pause + 1:1 (4 words), unavailable, pause + 1:2 (4 words); the macro adds the pauses.
    assert codes == [200] * 5 + [503] + [200] * 5
    assert kept[5] == kept[4] is not None  # the failure kept the highlight
    following = [pl.send(sid).status_code for _ in range(3)]
    assert following == [503, 503, 503]  # the browser ends the session after these (A10)


def test_drill_provider_timeout_matches_the_manual_procedure(pipeline) -> None:
    """M-04: the slow step times out (503 PROVIDER_TIMEOUT) and the highlight is kept."""
    pl = pipeline(**_drill("drill_provider_timeout"), timeout_ms=2000)
    sid = pl.create()
    before = pl.run(sid, 10)  # pause + 1:1, pause + 1:2, word by word
    slow = pl.send(sid)
    assert slow.status_code == 503
    body, kept = last_valid_from_error(slow)
    assert body.error_code is ErrorCode.PROVIDER_TIMEOUT
    assert kept == before[-1].last_valid_position
    # A fresh stream: the script restarts; never a false forward position.
    after = pl.run(sid, 3)
    assert_highlight_safety(after, start=kept)
