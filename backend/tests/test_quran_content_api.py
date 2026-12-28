"""A2 tests: Quran content API (API-10, API-01) against the frozen Quran foundation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.v1.schemas import ErrorBody, PassageResponse, SurahListResponse
from backend.app.main import app
from backend.app.services.quran_content import (
    QuranContentService,
    get_quran_content_service,
)
from ml.data.quran_parser import EXPECTED_SHA256, parse_quran_file
from ml.data.quran_passages import assemble_mvp_passages
from ml.preprocessing.arabic_text import normalize_arabic_text

ROOT = Path(__file__).resolve().parents[2]
MVP_EXPORT = ROOT / "data" / "processed" / "quran" / "mvp_passages.jsonl"
MVP_EXPORT_SHA256 = "b71096d868823dddc2c1b2fb76baa1eba6ab531d8ede4080a71af9f49feac294"
"""Recorded in docs/PROJECT_STATE.md (Phase 1 Step 4, verified 2026-12-13)."""

FATIHA = "1:1-1:7"
JUZ_30 = "78:1-114:6"


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(scope="module")
def ayah_text() -> dict[str, str]:
    records, _ = parse_quran_file()
    return {record.ayah_id: record.text for record in records}


@pytest.fixture(scope="module")
def frozen_passages() -> dict[str, object]:
    return {passage.passage_id: passage for passage in assemble_mvp_passages()}


def _get_passage(client: TestClient, passage_id: str) -> PassageResponse:
    response = client.get(f"/api/v1/passages/{passage_id}")
    assert response.status_code == 200, response.text
    return PassageResponse.model_validate(response.json())


# ---------------------------------------------------------------------------
# MVP passages
# ---------------------------------------------------------------------------


def test_al_fatiha(client: TestClient) -> None:
    passage = _get_passage(client, FATIHA)
    assert passage.passage_id == FATIHA
    assert (passage.start_surah, passage.start_ayah, passage.end_surah, passage.end_ayah) == (
        1,
        1,
        1,
        7,
    )
    assert passage.total_ayahs == 7 and len(passage.ayahs) == 7
    assert passage.total_words == 29 and len(passage.words) == 29
    assert passage.words[0].word_id == "1:1:1"
    assert passage.words[-1].word_id == "1:7:9"
    assert passage.source.sha256 == EXPECTED_SHA256


def test_juz_30(client: TestClient) -> None:
    passage = _get_passage(client, JUZ_30)
    assert passage.total_ayahs == 564 and len(passage.ayahs) == 564
    assert passage.total_words == 2456 and len(passage.words) == 2456
    assert passage.words[0].word_id == "78:1:1"
    assert passage.words[-1].word_id == "114:6:3"
    assert passage.ayahs[0].ayah_id == "78:1" and passage.ayahs[-1].ayah_id == "114:6"


@pytest.mark.parametrize("passage_id", [FATIHA, JUZ_30])
def test_zero_based_positions_and_canonical_order(client: TestClient, passage_id: str) -> None:
    passage = _get_passage(client, passage_id)
    assert [w.passage_word_index for w in passage.words] == list(range(passage.total_words))
    keys = [(w.surah_number, w.ayah_number, w.word_index) for w in passage.words]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    for word in passage.words:
        assert word.word_id == f"{word.surah_number}:{word.ayah_number}:{word.word_index}"


@pytest.mark.parametrize("passage_id", [FATIHA, JUZ_30])
def test_api_matches_frozen_assemble_passage(
    client: TestClient, frozen_passages: dict[str, object], passage_id: str
) -> None:
    passage = _get_passage(client, passage_id)
    frozen = frozen_passages[passage_id]
    assert passage.total_words == frozen.total_words  # type: ignore[attr-defined]
    for api_word, frozen_word in zip(passage.words, frozen.words, strict=True):  # type: ignore[attr-defined]
        assert api_word.passage_word_index == frozen_word.passage_word_index
        assert api_word.word_id == frozen_word.word_id
        assert api_word.display_text == frozen_word.display_text
        assert (api_word.start_offset, api_word.end_offset) == (
            frozen_word.start_offset,
            frozen_word.end_offset,
        )
        assert frozen.position_to_word_id[api_word.passage_word_index] == api_word.word_id  # type: ignore[attr-defined]


def test_api_matches_recorded_mvp_export(client: TestClient) -> None:
    """Independent check against the 2026-12-13 export whose SHA-256 was recorded."""
    if not MVP_EXPORT.is_file():
        pytest.skip("data/processed/quran/mvp_passages.jsonl is not present (gitignored)")
    raw = MVP_EXPORT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MVP_EXPORT_SHA256
    exported: dict[str, list[dict[str, object]]] = {}
    for line in raw.decode("utf-8").splitlines():
        row = json.loads(line)
        exported.setdefault(str(row["passage_id"]), []).append(row)
    assert set(exported) == {FATIHA, JUZ_30}
    for passage_id, rows in exported.items():
        words = [w.model_dump() for w in _get_passage(client, passage_id).words]
        expected = [
            {k: v for k, v in row.items() if k not in ("passage_id", "text_norm")} for row in rows
        ]
        assert words == expected


# ---------------------------------------------------------------------------
# Ayah boundaries and canonical display text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("passage_id", [FATIHA, JUZ_30])
def test_ayah_boundaries(client: TestClient, passage_id: str) -> None:
    passage = _get_passage(client, passage_id)
    expected_next = 0
    for ayah in passage.ayahs:
        assert ayah.first_position == expected_next
        assert ayah.last_position >= ayah.first_position
        for position in range(ayah.first_position, ayah.last_position + 1):
            word = passage.words[position]
            assert (word.surah_number, word.ayah_number) == (ayah.surah_number, ayah.ayah_number)
        expected_next = ayah.last_position + 1
    assert expected_next == passage.total_words


@pytest.mark.parametrize("passage_id", [FATIHA, JUZ_30])
def test_display_text_is_exact_canonical_tanzil(
    client: TestClient, ayah_text: dict[str, str], passage_id: str
) -> None:
    passage = _get_passage(client, passage_id)
    ayahs = {a.ayah_id: a for a in passage.ayahs}
    for ayah in passage.ayahs:
        assert ayah.display_text == ayah_text[ayah.ayah_id]
    for word in passage.words:
        ayah = ayahs[f"{word.surah_number}:{word.ayah_number}"]
        assert ayah.display_text[word.start_offset : word.end_offset] == word.display_text


def test_display_text_is_not_normalised(client: TestClient) -> None:
    response = client.get(f"/api/v1/passages/{FATIHA}")
    assert "text_norm" not in response.text
    passage = PassageResponse.model_validate(response.json())
    first = passage.words[0].display_text
    assert first == "بِسْمِ"
    assert normalize_arabic_text(first) != first


@pytest.mark.parametrize("passage_id", [FATIHA, JUZ_30])
def test_offsets_are_utf16_safe(client: TestClient, passage_id: str) -> None:
    """Code-point offsets equal JavaScript UTF-16 offsets only if all text is in the BMP."""
    passage = _get_passage(client, passage_id)
    assert all(ord(ch) <= 0xFFFF for ayah in passage.ayahs for ch in ayah.display_text)


def test_sub_range_within_mvp_scope(client: TestClient) -> None:
    passage = _get_passage(client, "112:1-112:4")
    assert passage.total_ayahs == 4
    assert passage.words[0].passage_word_index == 0
    assert passage.words[0].word_id == "112:1:1"


def test_cross_surah_range_follows_d016(client: TestClient) -> None:
    passage = _get_passage(client, "113:5-114:2")
    assert [a.ayah_id for a in passage.ayahs] == ["113:5", "114:1", "114:2"]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("passage_id", "status", "code"),
    [
        ("abc", 422, "INVALID_PASSAGE_ID"),
        ("1:1", 422, "INVALID_PASSAGE_ID"),
        ("1:1-1", 422, "INVALID_PASSAGE_ID"),
        ("0:1-1:7", 422, "INVALID_PASSAGE_ID"),
        ("1:0-1:7", 422, "INVALID_PASSAGE_ID"),
        ("01:1-1:7", 422, "INVALID_PASSAGE_ID"),
        ("1:1-1:7 ", 422, "INVALID_PASSAGE_ID"),
        ("1000:1-1000:2", 422, "INVALID_PASSAGE_ID"),
        ("1:7-1:1", 422, "INVALID_PASSAGE_RANGE"),
        ("114:1-113:1", 422, "INVALID_PASSAGE_RANGE"),
        ("115:1-115:2", 404, "PASSAGE_NOT_FOUND"),
        ("1:8-1:9", 404, "PASSAGE_NOT_FOUND"),
        ("114:1-114:7", 404, "PASSAGE_NOT_FOUND"),
        ("1:1-78:1", 422, "OUT_OF_MVP_SCOPE"),
        ("2:1-3:5", 422, "OUT_OF_MVP_SCOPE"),
        ("77:50-78:1", 422, "OUT_OF_MVP_SCOPE"),
    ],
)
def test_invalid_or_unknown_passages(
    client: TestClient, passage_id: str, status: int, code: str
) -> None:
    response = client.get(f"/api/v1/passages/{passage_id}")
    assert response.status_code == status
    body = ErrorBody.model_validate(response.json())
    assert body.error_code.value == code


def test_unavailable_source_data_gives_internal_error_without_details() -> None:
    def missing_source() -> object:
        raise FileNotFoundError(r"C:\secret\path\tanzil.txt")

    app.dependency_overrides[get_quran_content_service] = lambda: QuranContentService(
        loader=missing_source  # type: ignore[arg-type]
    )
    try:
        with TestClient(app) as local:
            for path in ("/api/v1/passages/1:1-1:7", "/api/v1/surahs"):
                response = local.get(path)
                assert response.status_code == 500
                body = ErrorBody.model_validate(response.json())
                assert body.error_code.value == "INTERNAL_ERROR"
                assert "secret" not in response.text and "tanzil" not in response.text.lower()
    finally:
        app.dependency_overrides.clear()


def test_checksum_failure_is_not_served() -> None:
    def tampered_source() -> object:
        raise ValueError("SHA-256 mismatch")

    service = QuranContentService(loader=tampered_source)  # type: ignore[arg-type]
    app.dependency_overrides[get_quran_content_service] = lambda: service
    try:
        response = TestClient(app).get(f"/api/v1/passages/{FATIHA}")
        assert response.status_code == 500
        assert response.json()["error_code"] == "INTERNAL_ERROR"
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Surah list and contract conformance
# ---------------------------------------------------------------------------


def test_surah_list_uses_only_verified_metadata(client: TestClient) -> None:
    response = client.get("/api/v1/surahs")
    assert response.status_code == 200
    surahs = SurahListResponse.model_validate(response.json())
    assert [s.surah_number for s in surahs.surahs] == list(range(1, 115))
    assert sum(s.ayah_count for s in surahs.surahs) == 6236
    assert surahs.surahs[0].ayah_count == 7 and surahs.surahs[1].ayah_count == 286
    assert {s.surah_number for s in surahs.surahs if s.in_mvp_scope} == {1, *range(78, 115)}
    for entry in response.json()["surahs"]:
        assert set(entry) == {
            "surah_number",
            "ayah_count",
            "in_mvp_scope",
            "name_arabic",
            "name_transliterated",
            "name_english",
            "revelation_place",
        }
    assert surahs.source.sha256 == EXPECTED_SHA256


def test_content_operations_match_the_a1_contract() -> None:
    from backend.app.api.v1.contract import openapi_draft

    contract = openapi_draft()["paths"]
    real = app.openapi()["paths"]
    for path in ("/api/v1/surahs", "/api/v1/passages/{passage_id}"):
        contract_op, real_op = contract[path]["get"], real[path]["get"]
        assert set(real_op["responses"]) == set(contract_op["responses"])
        for status in real_op["responses"]:
            assert (
                real_op["responses"][status]["content"]["application/json"]["schema"]
                == contract_op["responses"][status]["content"]["application/json"]["schema"]
            )
