"""Quran content endpoints: API-10 and API-01 (Implementation Phase 1, A2).

Paths, response models and error codes follow the approved A1 contract
(``backend/app/api/v1/contract.py``). Passage identifiers are validated by the
content service so that every failure uses the contract's error codes.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path

from backend.app.api.v1.contract import API_PREFIX, error_responses
from backend.app.api.v1.schemas import PassageResponse, SurahListResponse
from backend.app.services.quran_content import (
    QuranContentService,
    get_quran_content_service,
)

router = APIRouter(prefix=API_PREFIX, tags=["content"])

ContentService = Annotated[QuranContentService, Depends(get_quran_content_service)]


@router.get(
    "/surahs",
    response_model=SurahListResponse,
    responses=error_responses("API-10"),
    summary="API-10: Surah list with MVP-scope flag",
)
def list_surahs(service: ContentService) -> SurahListResponse:
    return service.list_surahs()


@router.get(
    "/passages/{passage_id}",
    response_model=PassageResponse,
    responses=error_responses("API-01"),
    summary="API-01: assembled canonical passage",
)
def get_passage(
    passage_id: Annotated[
        str, Path(description="surah:ayah-surah:ayah, e.g. 1:1-1:7", examples=["1:1-1:7"])
    ],
    service: ContentService,
) -> PassageResponse:
    return service.get_passage(passage_id)
