"""F-04/F-06: event word details through the real HTTP pipeline (TEST MODE).

Path: synthetic big-endian L16 chunk -> API-03 -> ``ScriptedProvider`` -> real A4
aligner and tracker -> ``TrackingUpdate.event_details``. Only the recogniser is
scripted. **This is not speech recognition**: it shows that the details reach
the API with the right word IDs, not that real recitation mistakes can be found.
"""

# Shared fixtures are imported from the A7 tests, so their names reappear as test
# arguments (the pytest pattern Ruff reports as F811).
# ruff: noqa: F811

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.app.api.v1.schemas import TrackingEventDetail, TrackingUpdate
from backend.app.services.scripted_provider import SCRIPTS_DIR, load_script
from backend.tests.test_scripted_e2e import (  # noqa: F401  (fixtures)
    FATIHA,
    JUZ30,
    assert_highlight_safety,
    ayah_positions,
    fatiha,
    juz30,
    pipeline,
    say,
    words,
)
from ml.tracking.vocabulary import TrackingEvent, TrackingStatus

MISTAKE_SCRIPTS = {"fatiha_mistake_marks": FATIHA, "juz30_mistake_marks": JUZ30}


def run_script(pipeline, name: str, passage_id: str, chunks: int) -> list[TrackingUpdate]:
    script = load_script(name)
    pl = pipeline(
        [s.model_dump(exclude_defaults=True) for s in script.steps],
        advance_on="any",  # every synthetic chunk takes the next step
    )
    sid = pl.create(passage_id)
    return pl.run(sid, chunks)


def details(updates: list[TrackingUpdate]) -> list[tuple[str, list[str], str | None]]:
    return [(d.event.value, d.word_ids, d.from_word_id) for u in updates for d in u.event_details]


def assert_wire_consistent(updates: list[TrackingUpdate], passage) -> None:
    for u in updates:
        detailed = {
            TrackingEvent.SKIP_DETECTED,
            TrackingEvent.LOW_MATCH_WORD,
            TrackingEvent.RESTART,
        }
        assert sorted(d.event for d in u.event_details) == sorted(
            e for e in u.events if e in detailed
        )
        if u.status is not TrackingStatus.POSITION_AVAILABLE:
            assert u.event_details == []
        for d in u.event_details:
            for position, word_id in zip(d.positions, d.word_ids, strict=True):
                assert passage.position_to_word_id[position] == word_id
            if d.from_position is not None:
                assert passage.position_to_word_id[d.from_position] == d.from_word_id


def test_mistake_scripts_are_marked_test_only() -> None:
    for name in MISTAKE_SCRIPTS:
        script = load_script(name)
        assert "DEVELOPMENT/TEST ONLY" in script.description
        assert "Not speech recognition" in script.description
        assert (SCRIPTS_DIR / f"{name}.json").is_file()


def test_fatiha_mistake_script_reports_each_word(pipeline, fatiha) -> None:
    updates = run_script(pipeline, "fatiha_mistake_marks", FATIHA, 40)
    assert_highlight_safety(updates)
    assert_wire_consistent(updates, fatiha)
    assert details(updates) == [
        ("LOW_MATCH_WORD", ["1:4:1"], None),
        ("SKIP_DETECTED", ["1:5:2"], None),
        ("RESTART", ["1:6:1"], "1:6:3"),
    ]
    confirmed = {u.word_id for u in updates if u.status is TrackingStatus.POSITION_AVAILABLE}
    assert "1:5:2" not in confirmed and "1:4:1" not in confirmed
    assert updates[-1].last_valid_word_id == "1:7:9"


def test_juz30_mistake_script_reports_each_word(pipeline, juz30) -> None:
    updates = run_script(pipeline, "juz30_mistake_marks", JUZ30, 110)
    assert_highlight_safety(updates)
    assert_wire_consistent(updates, juz30)
    assert details(updates) == [
        ("RESTART", ["112:4:2"], "112:4:5"),
        ("SKIP_DETECTED", ["113:2:3"], None),
        ("LOW_MATCH_WORD", ["114:5:2"], None),
    ]
    assert updates[-1].last_valid_word_id == juz30.words[-1].word_id == "114:6:3"


def test_details_are_json_with_plain_values(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, [*range(0, 14), 15, 16]))
    sid = pl.create(FATIHA)
    raw = []
    for _ in range(16):
        response = pl.send(sid)
        assert response.status_code == 200
        raw.append(response.json())
    with_details = [r for r in raw if r["event_details"]]
    assert with_details == [r for r in raw if "SKIP_DETECTED" in r["events"]]
    assert with_details[0]["event_details"] == [
        {
            "event": "SKIP_DETECTED",
            "positions": [14],
            "word_ids": ["1:5:2"],
            "from_position": None,
            "from_word_id": None,
        }
    ]
    assert all(r["event_details"] == [] for r in raw if r["status"] != "POSITION_AVAILABLE")


def test_wrong_words_never_appear_in_responses(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, range(0, 10)) + [{"text": ["قلم"]}] + say(fatiha, range(11, 14)))
    sid = pl.create(FATIHA)
    for _ in range(14):
        response = pl.send(sid)
        assert response.status_code == 200
        assert "قلم" not in response.text  # recognised text is never echoed


def test_a_new_session_starts_with_no_details(pipeline, fatiha) -> None:
    pl = pipeline(say(fatiha, [*range(0, 14), 15, 16]) + say(fatiha, range(0, 3)))
    first = pl.create(FATIHA)
    assert any(u.event_details for u in pl.run(first, 16))
    second = pl.create(FATIHA)
    assert all(u.event_details == [] for u in pl.run(second, 3))


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_schema_rejects_inconsistent_details() -> None:
    with pytest.raises(ValidationError):
        TrackingEventDetail(event="AMBIGUITY_RESOLVED", positions=[1], word_ids=["1:1:2"])
    with pytest.raises(ValidationError):
        TrackingEventDetail(event="SKIP_DETECTED", positions=[1, 2], word_ids=["1:1:2"])
    with pytest.raises(ValidationError):
        TrackingEventDetail(event="RESTART", positions=[1], word_ids=["1:1:2"])
    with pytest.raises(ValidationError):
        TrackingEventDetail(
            event="SKIP_DETECTED",
            positions=[1],
            word_ids=["1:1:2"],
            from_position=4,
            from_word_id="1:1:5",
        )
    with pytest.raises(ValidationError):
        TrackingEventDetail(event="SKIP_DETECTED", positions=[], word_ids=[])


def _update(**extra) -> dict:
    base = {
        "session_id": "00000000-0000-4000-8000-000000000001",
        "sequence_number": 3,
        "status": "POSITION_AVAILABLE",
        "position": 11,
        "word_id": "1:4:2",
        "last_valid_position": 11,
        "last_valid_word_id": "1:4:2",
        "score": 3.0,
        "score_calibrated": False,
        "uncertainty_reason": None,
        "error_code": None,
        "events": ["SKIP_DETECTED"],
        "provider_id": "scripted",
        "provider_kind": "SCRIPTED",
        "stream_start_ms": 0,
        "capture_start_ts": None,
        "timings": {"inference_ms": 0, "alignment_ms": 0, "server_total_ms": 0},
    }
    base.update(extra)
    return base


def test_update_schema_ties_details_to_events_and_confirmation() -> None:
    skip = {"event": "SKIP_DETECTED", "positions": [10], "word_ids": ["1:4:1"]}
    assert TrackingUpdate.model_validate(_update(event_details=[skip])).event_details
    assert TrackingUpdate.model_validate(_update()).event_details == []  # optional, default []
    with pytest.raises(ValidationError):
        TrackingUpdate.model_validate(_update(events=[], event_details=[skip]))
    with pytest.raises(ValidationError):
        TrackingUpdate.model_validate(
            _update(
                status="UNCERTAIN",
                position=None,
                word_id=None,
                uncertainty_reason="LOW_CONFIDENCE",
                event_details=[skip],
            )
        )
