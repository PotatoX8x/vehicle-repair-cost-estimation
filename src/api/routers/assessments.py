import json
import logging
import uuid
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import Response
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.api.dependencies import get_services, get_session
from src.api.limiter import limit, limiter
from src.api.schemas import (
    AssessmentCreated,
    AssessmentRead,
    AssessmentSummary,
    PhotoRead,
    StageRead,
)
from src.api.uploads import ImageTooLarge, UnsupportedImage, inspect_image
from src.container import AppServices
from src.db.models import Assessment, Photo
from src.domain.lot import LotInput
from src.domain.status import STAGES, AssessmentStatus, initial_stages

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["assessments"])

_Services = Annotated[AppServices, Depends(get_services)]
_Session = Annotated[Session, Depends(get_session)]


def _parse_lot(raw: str) -> LotInput:
    try:
        return LotInput.model_validate_json(raw or "{}")
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=json.loads(exc.json(include_url=False, include_context=False)),
        ) from exc


def _photo_url(assessment_id: uuid.UUID, photo_id: uuid.UUID) -> str:
    return f"/api/v1/assessments/{assessment_id}/photos/{photo_id}"


def _to_read(assessment: Assessment) -> AssessmentRead:
    lot = LotInput.model_validate(assessment.lot)
    return AssessmentRead(
        id=assessment.id,
        status=assessment.status,
        title=lot.title(),
        error=assessment.error,
        created_at=assessment.created_at,
        updated_at=assessment.updated_at,
        lot=lot,
        stages=[
            StageRead(name=name, label=label, status=assessment.stages.get(name, "pending"))
            for name, label in STAGES
        ],
        photos=[
            PhotoRead(
                id=photo.id,
                url=_photo_url(assessment.id, photo.id),
                filename=photo.filename,
                width=photo.width,
                height=photo.height,
            )
            for photo in assessment.photos
        ],
        results=assessment.results,
    )


@router.post(
    "/assessments",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=AssessmentCreated,
    summary="Create an assessment from photos and lot details",
)
@limiter.limit(limit("create"))
def create_assessment(
    request: Request,
    services: _Services,
    session: _Session,
    photos: Annotated[list[UploadFile], File(description="1 to 30 JPEG, PNG or WebP photos.")],
    lot: Annotated[str, Form(description="LotInput as a JSON string.")] = "{}",
) -> AssessmentCreated:
    """Store the photos, record the assessment and queue it for the worker.

    Returns as soon as the job is queued; poll ``GET /assessments/{id}`` for
    progress and results.
    """
    api = services.config.get("api", {})
    max_photos = int(api.get("max_photos", 30))
    max_bytes = int(api.get("max_upload_mb", 10)) * 1024 * 1024
    max_megapixels = float(api.get("max_megapixels", 50))

    if not 1 <= len(photos) <= max_photos:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {max_photos} photos.")

    lot_input = _parse_lot(lot)

    uploads = []
    for upload in photos:
        name = (upload.filename or "photo")[:255]
        data = upload.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"{name} exceeds the {max_bytes // (1024 * 1024)} MB limit.",
            )
        try:
            info = inspect_image(data, max_megapixels)
        except ImageTooLarge as exc:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"{name}: {exc}") from exc
        except UnsupportedImage as exc:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"{name}: {exc}") from exc
        uploads.append((name, data, info))

    assessment = Assessment(
        id=uuid.uuid4(),
        status=AssessmentStatus.QUEUED.value,
        stages=initial_stages(),
        lot=lot_input.model_dump(mode="json"),
        results={},
    )
    for position, (name, data, info) in enumerate(uploads):
        photo_id = uuid.uuid4()
        key = f"assessments/{assessment.id}/photos/{photo_id}.{info.extension}"
        try:
            services.file_store.put(key, data, info.content_type)
        except Exception as exc:
            logger.exception("Could not store photo %s", key)
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "File storage is unavailable."
            ) from exc
        assessment.photos.append(Photo(
            id=photo_id,
            position=position,
            filename=name,
            content_type=info.content_type,
            storage_key=key,
            width=info.width,
            height=info.height,
            size_bytes=len(data),
        ))

    session.add(assessment)
    session.commit()

    try:
        services.job_queue.enqueue(assessment.id)
    except Exception as exc:
        logger.exception("Could not queue assessment %s", assessment.id)
        assessment.status = AssessmentStatus.FAILED.value
        assessment.error = "The job queue is unavailable."
        session.commit()
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "The job queue is unavailable."
        ) from exc

    logger.info("Queued assessment %s with %d photo(s)", assessment.id, len(uploads))
    return AssessmentCreated(id=assessment.id, status=assessment.status)


@router.get("/assessments", response_model=list[AssessmentSummary], summary="Recent assessments")
def list_assessments(
    session: _Session,
    limit_: Annotated[int, Query(alias="limit", ge=1, le=100)] = 20,
) -> list[AssessmentSummary]:
    photo_counts = (
        select(Photo.assessment_id, func.count(Photo.id).label("count"))
        .group_by(Photo.assessment_id)
        .subquery()
    )
    rows = session.execute(
        select(Assessment, func.coalesce(photo_counts.c.count, 0))
        .outerjoin(photo_counts, photo_counts.c.assessment_id == Assessment.id)
        .order_by(Assessment.created_at.desc())
        .limit(limit_)
    ).all()
    return [
        AssessmentSummary(
            id=assessment.id,
            status=assessment.status,
            title=LotInput.model_validate(assessment.lot).title(),
            photo_count=count,
            created_at=assessment.created_at,
        )
        for assessment, count in rows
    ]


@router.get(
    "/assessments/{assessment_id}",
    response_model=AssessmentRead,
    summary="Status, progress and results of an assessment",
)
def get_assessment(assessment_id: uuid.UUID, session: _Session) -> AssessmentRead:
    assessment = session.get(Assessment, assessment_id)
    if assessment is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Assessment not found.")
    return _to_read(assessment)


@router.get(
    "/assessments/{assessment_id}/photos/{photo_id}",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}, "image/png": {}, "image/webp": {}}}},
    summary="Download a stored photo",
)
def get_photo(
    assessment_id: uuid.UUID, photo_id: uuid.UUID, services: _Services, session: _Session
) -> Response:
    photo = session.get(Photo, photo_id)
    if photo is None or photo.assessment_id != assessment_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Photo not found.")
    try:
        data = services.file_store.get(photo.storage_key)
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Photo file is missing.") from exc
    # Stored photos never change, so the browser may keep them
    return Response(
        content=data,
        media_type=photo.content_type,
        headers={"Cache-Control": "private, max-age=86400, immutable"},
    )
