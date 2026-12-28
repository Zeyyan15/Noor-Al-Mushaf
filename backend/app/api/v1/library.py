"""Recitation Library endpoints (D-057): local expert recordings, research use only."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Response

from backend.app.api.v1.contract import API_PREFIX
from backend.app.services.quran_content import (
    ContentError,
    QuranContentService,
    get_quran_content_service,
)
from backend.app.services.recitation_library import (
    LibraryUnavailableError,
    RecitationLibrary,
    get_recitation_library,
)
from ml.tracking.vocabulary import ErrorCode

router = APIRouter(prefix=API_PREFIX + "/library", tags=["library"])

Library = Annotated[RecitationLibrary, Depends(get_recitation_library)]
Content = Annotated[QuranContentService, Depends(get_quran_content_service)]
SurahNumber = Annotated[int, Path(ge=1, le=114)]

SOURCE_NOTE = (
    "Muaalem dataset (obadx/muaalem-annotated-v3), stored on this computer. "
    "Non-commercial academic research use only (D-043); not redistributed."
)


def _ayah_count(content: QuranContentService, surah: int) -> int:
    for s in content.list_surahs().surahs:
        if s.surah_number == surah:
            return s.ayah_count
    raise ContentError(ErrorCode.PASSAGE_NOT_FOUND, f"Surah {surah} does not exist")


def _progress(library: RecitationLibrary) -> dict:
    """Non-blocking state of the one-off shard check (size + SHA-256 of each shard)."""
    try:
        ready, checked, total = library.progress()
    except LibraryUnavailableError:
        raise _unavailable() from None
    return {"ready": ready, "checked": checked, "total": total}


def _unavailable() -> ContentError:
    return ContentError(
        ErrorCode.PROVIDER_UNAVAILABLE, "The recitation library is not available on this computer"
    )


@router.get("/surahs", summary="Surahs with at least one local recording listed")
def library_surahs(library: Library, content: Content) -> dict:
    state = _progress(library)
    if not state["ready"]:
        # The check is still running in the background: answer now, the page polls.
        return {**state, "surahs": [], "source_note": SOURCE_NOTE}
    ayah_counts = {s.surah_number: s.ayah_count for s in content.list_surahs().surahs}
    try:
        counts = library.available_surahs(ayah_counts)
    except LibraryUnavailableError:
        raise _unavailable() from None
    return {
        **state,
        "surahs": [{"surah_number": s, "recordings": n} for s, n in sorted(counts.items())],
        "source_note": SOURCE_NOTE,
    }


@router.get("/surahs/{surah}", summary="Recordings of one Surah")
def library_surah(surah: SurahNumber, library: Library, content: Content) -> dict:
    count = _ayah_count(content, surah)
    state = _progress(library)
    if not state["ready"]:
        return {
            **state,
            "surah_number": surah,
            "ayah_count": count,
            "recordings": [],
            "unavailable": [],
            "source_note": SOURCE_NOTE,
        }
    try:
        found, missing = library.recordings(surah, count)
    except LibraryUnavailableError:
        raise _unavailable() from None
    return {
        **state,
        "surah_number": surah,
        "ayah_count": count,
        "recordings": [
            {
                "moshaf_id": r.moshaf_id,
                "reciter_english_name": r.reciter_english_name,
                "reciter_arabic_name": r.reciter_arabic_name,
                "mushaf_name": r.mushaf_name,
                "style": r.style,
                "madd_munfasil_counts": r.madd_munfasil_counts,
                "duration_s": round(r.duration_s, 1),
            }
            for r in found
        ],
        "unavailable": missing,
        "source_note": SOURCE_NOTE,
    }


@router.get("/surahs/{surah}/recordings/{moshaf_id}/audio", summary="WAV audio of a recording")
def library_audio(
    surah: SurahNumber,
    moshaf_id: Annotated[str, Path(pattern=r"^[0-9]{1,2}\.[0-9]$")],
    library: Library,
    content: Content,
) -> Response:
    count = _ayah_count(content, surah)
    try:
        data, starts = library.wav(moshaf_id, surah, count)
    except LibraryUnavailableError:
        raise _unavailable() from None
    return Response(
        content=data,
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-Ayah-Starts": ",".join(f"{s:.3f}" for s in starts),
            "Access-Control-Expose-Headers": "X-Ayah-Starts",
        },
    )
