"""Read-only Tanzil search and opt-in spaced revision."""
import re
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from backend.app.api.v1.contract import API_PREFIX
from backend.app.api.v1.storage import Authorization, Storage, bearer
from backend.app.services.quran_content import get_quran_content_service

router = APIRouter(prefix=API_PREFIX, tags=["study"])


def search_key(text: str) -> str:
    """Search-only Arabic folding. Never use this representation for display."""
    text = text.translate(str.maketrans("أإآٱى", "ااااي"))
    return " ".join(re.sub(r"[^\u0621-\u063a\u0641-\u064a\s]", "", text).split())


@lru_cache(maxsize=1)
def search_index():
    return tuple((a.ayah_id, a.original_text, search_key(a.original_text))
                 for a in get_quran_content_service().segmentations())


@router.get("/search")
def search(q: str = Query(min_length=1, max_length=120), offset: int = Query(0, ge=0)):
    ref = q.strip()
    term = search_key(ref)
    hits = [{"ayah": key, "text": text} for key, text, match in search_index()
            if key == ref or (term and term in match)]
    return {"source": "Tanzil Uthmani 1.1", "count": len(hits), "results": hits[offset:offset+25]}


class Review(BaseModel):
    ayah: str = Field(pattern=r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$")
    action: Literal["save", "recalled", "again", "remove"]


@router.get("/revision")
def revision(storage: Storage, authorization: Authorization = None):
    return storage.revision_queue(bearer(authorization))


@router.post("/revision")
def review(item: Review, storage: Storage, authorization: Authorization = None):
    get_quran_content_service().get_passage(f"{item.ayah}-{item.ayah}")
    return storage.revision_queue(bearer(authorization), item.ayah, item.action)

