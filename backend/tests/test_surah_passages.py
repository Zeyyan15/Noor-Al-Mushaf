"""Single-Surah selection: every Surah the API flags as in scope loads whole.

The frontend builds each choice as ``N:1-N:<ayah_count>`` from API-10. This
checks against the real A2 endpoints (frozen corpus) that each such passage
loads with every Ayah from 1 to the last, and that out-of-scope Surahs are
refused, so the selector never offers something the API cannot serve.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_every_in_scope_surah_loads_completely() -> None:
    surahs = client.get("/api/v1/surahs").json()["surahs"]
    in_scope = [s for s in surahs if s["in_mvp_scope"]]
    assert [s["surah_number"] for s in in_scope] == [1, *range(78, 115)]
    for s in in_scope:
        n, count = s["surah_number"], s["ayah_count"]
        response = client.get(f"/api/v1/passages/{n}:1-{n}:{count}")
        assert response.status_code == 200, (n, response.text)
        body = response.json()
        assert body["passage_id"] == f"{n}:1-{n}:{count}"
        assert [a["ayah_id"] for a in body["ayahs"]] == [f"{n}:{i}" for i in range(1, count + 1)]
        assert body["total_ayahs"] == count
        assert [w["passage_word_index"] for w in body["words"]] == list(range(body["total_words"]))
        assert all(w["surah_number"] == n for w in body["words"])


def test_out_of_scope_whole_surahs_are_refused() -> None:
    surahs = {s["surah_number"]: s for s in client.get("/api/v1/surahs").json()["surahs"]}
    for n in (2, 36, 77):
        count = surahs[n]["ayah_count"]
        response = client.get(f"/api/v1/passages/{n}:1-{n}:{count}")
        assert response.status_code == 422
        assert response.json()["error_code"] == "OUT_OF_MVP_SCOPE"
