import hashlib
import json
import logging
import uuid
from datetime import datetime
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
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.api.dependencies import current_user, get_services, get_session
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
from src.cost.records import load_estimate
from src.db.models import Assessment, CostEstimate, Photo, User
from src.domain.lot import LotInput
from src.domain.results import Results
from src.domain.status import STAGES, AssessmentStatus, initial_stages
from src.retention import delete_assessments

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["assessments"])

_Services = Annotated[AppServices, Depends(get_services)]
_Session = Annotated[Session, Depends(get_session)]
_User = Annotated[User, Depends(current_user)]


def _parse_lot(raw: str) -> LotInput:
    try:
        return LotInput.model_validate_json(raw or "{}")
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=json.loads(exc.json(include_url=False, include_context=False)),
        ) from exc


def _discard(services: AppServices, keys: list[str]) -> None:
    """Remove the photos of an assessment that could not be recorded."""
    if not keys:
        return
    try:
        services.file_store.delete(keys)
    except Exception:
        logger.exception("Could not remove %d orphaned photo(s)", len(keys))


def _photo_url(assessment_id: uuid.UUID, photo_id: uuid.UUID) -> str:
    return f"/api/v1/assessments/{assessment_id}/photos/{photo_id}"


def _owned(session: Session, assessment_id: uuid.UUID, user: User) -> Assessment:
    """The user's assessment; someone else's is as missing as one that never was."""
    assessment = session.get(Assessment, assessment_id)
    if assessment is None or assessment.owner_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Assessment not found.")
    return assessment


def _queue(services: AppServices, session: Session, assessment: Assessment) -> None:
    """Send the assessment's job to the worker; fail it with a 503 when the
    queue cannot take it."""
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


def _to_read(session: Session, assessment: Assessment) -> AssessmentRead:
    lot = LotInput.model_validate(assessment.lot)
    results = dict(assessment.results)
    cost = load_estimate(session, assessment.id)
    if cost is not None:
        results["cost"] = cost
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
        results=Results.model_validate(results),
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
    user: _User,
    photos: Annotated[
        list[UploadFile],
        File(description="JPEG, PNG or WebP photos, within the limits GET /reference gives."),
    ],
    lot: Annotated[str, Form(description="LotInput as a JSON string.")] = "{}",
) -> AssessmentCreated:
    """Store the photos, record the assessment and queue it for the worker.

    Returns as soon as the job is queued; poll ``GET /assessments/{id}`` for
    progress and results.
    """
    limits = services.settings.api
    if not 1 <= len(photos) <= limits.max_photos:
        raise HTTPException(
            status_code=400, detail=f"Upload between 1 and {limits.max_photos} photos."
        )

    lot_input = _parse_lot(lot)

    uploads = []
    for upload in photos:
        name = (upload.filename or "photo")[:255]
        data = upload.file.read(limits.max_bytes + 1)
        if len(data) > limits.max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"{name} exceeds the {limits.max_upload_mb} MB limit.",
            )
        try:
            info = inspect_image(data, limits.max_megapixels)
        except ImageTooLarge as exc:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"{name}: {exc}") from exc
        except UnsupportedImage as exc:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, f"{name}: {exc}") from exc
        uploads.append((name, data, info))

    assessment = Assessment(
        id=uuid.uuid4(),
        owner_id=user.id,
        status=AssessmentStatus.QUEUED.value,
        stages=initial_stages(),
        lot=lot_input.model_dump(mode="json"),
        results={},
    )
    stored: list[str] = []
    for position, (name, data, info) in enumerate(uploads):
        photo_id = uuid.uuid4()
        key = f"assessments/{assessment.id}/photos/{photo_id}.{info.extension}"
        try:
            services.file_store.put(key, data, info.content_type)
        except Exception as exc:
            logger.exception("Could not store photo %s", key)
            _discard(services, stored)
            raise HTTPException(
                status.HTTP_503_SERVICE_UNAVAILABLE, "File storage is unavailable."
            ) from exc
        stored.append(key)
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
    try:
        session.commit()
    except Exception:
        _discard(services, stored)
        raise

    _queue(services, session, assessment)
    logger.info("Queued assessment %s with %d photo(s)", assessment.id, len(uploads))
    return AssessmentCreated(id=assessment.id, status=assessment.status)


@router.get("/assessments", response_model=list[AssessmentSummary], summary="Recent assessments")
@limiter.limit(limit("default"))
def list_assessments(
    request: Request,
    session: _Session,
    user: _User,
    limit_: Annotated[int, Query(alias="limit", ge=1, le=100)] = 20,
) -> list[AssessmentSummary]:
    # The columns the list shows; the results document, with every outline, stays unread
    rows = session.execute(
        select(
            Assessment.id,
            Assessment.status,
            Assessment.created_at,
            Assessment.lot,
            Assessment.results[("advice", "verdict")].as_string().label("verdict"),
            CostEstimate.low_usd,
            CostEstimate.high_usd,
        )
        .outerjoin(CostEstimate, CostEstimate.assessment_id == Assessment.id)
        .where(Assessment.owner_id == user.id)
        .order_by(Assessment.created_at.desc())
        .limit(limit_)
    ).all()
    summaries = []
    for row in rows:
        lot = LotInput.model_validate(row.lot)
        summaries.append(AssessmentSummary(
            id=row.id,
            status=row.status,
            title=lot.title(),
            created_at=row.created_at,
            current_bid=lot.current_bid,
            repair_low_usd=None if row.low_usd is None else float(row.low_usd),
            repair_high_usd=None if row.high_usd is None else float(row.high_usd),
            verdict=row.verdict,
        ))
    return summaries


def _etag(assessment_id: uuid.UUID, updated_at: datetime) -> str:
    """Weak, as the catalogue's source titles in the estimate may change under it."""
    digest = hashlib.sha256(f"{assessment_id}:{updated_at.isoformat()}".encode()).hexdigest()
    return f'W/"{digest[:20]}"'


def _matches(request: Request, etag: str) -> bool:
    sent = request.headers.get("if-none-match", "")
    return etag in (tag.strip() for tag in sent.split(","))


@router.get(
    "/assessments/{assessment_id}",
    response_model=AssessmentRead,
    summary="Status, progress and results of an assessment",
    responses={304: {"description": "Unchanged since the ETag sent in If-None-Match."}},
)
@limiter.limit(limit("default"))
def get_assessment(
    assessment_id: uuid.UUID,
    request: Request,
    response: Response,
    session: _Session,
    user: _User,
) -> AssessmentRead | Response:
    """Every change to the assessment moves ``updated_at``, which the ETag is
    made from: a poll with a current ETag is answered 304 without loading the
    results."""
    row = session.execute(
        select(Assessment.owner_id, Assessment.updated_at).where(Assessment.id == assessment_id)
    ).first()
    if row is None or row.owner_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Assessment not found.")
    # no-cache: the browser keeps the answer but asks every time whether it changed
    headers = {"ETag": _etag(assessment_id, row.updated_at), "Cache-Control": "private, no-cache"}
    if _matches(request, headers["ETag"]):
        return Response(status_code=status.HTTP_304_NOT_MODIFIED, headers=headers)
    response.headers.update(headers)
    return _to_read(session, session.get(Assessment, assessment_id))


@router.post(
    "/assessments/{assessment_id}/rerun",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=AssessmentCreated,
    summary="Run a finished or failed assessment again on its stored photos",
    responses={409: {"description": "The assessment is still queued or running."}},
)
@limiter.limit(limit("create"))
def rerun_assessment(
    request: Request,
    assessment_id: uuid.UUID,
    services: _Services,
    session: _Session,
    user: _User,
) -> AssessmentCreated:
    """Clear the results and the cost estimate and queue every stage again, as
    after a catalogue update or a failure."""
    assessment = _owned(session, assessment_id, user)
    if assessment.status in (AssessmentStatus.QUEUED, AssessmentStatus.RUNNING):
        raise HTTPException(status.HTTP_409_CONFLICT, "The assessment is still being processed.")

    estimate = session.scalars(
        select(CostEstimate).where(CostEstimate.assessment_id == assessment.id)
    ).first()
    if estimate is not None:
        session.delete(estimate)
    assessment.status = AssessmentStatus.QUEUED.value
    assessment.stages = initial_stages()
    assessment.results = {}
    assessment.error = None
    assessment.attempts = 0
    session.commit()

    _queue(services, session, assessment)
    logger.info("Queued assessment %s again", assessment.id)
    return AssessmentCreated(id=assessment.id, status=assessment.status)


@router.delete(
    "/assessments/{assessment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete an assessment with its photos and estimate",
)
@limiter.limit(limit("default"))
def delete_assessment(
    request: Request, assessment_id: uuid.UUID, services: _Services, session: _Session, user: _User
) -> Response:
    assessment = _owned(session, assessment_id, user)
    if assessment.status in (AssessmentStatus.QUEUED, AssessmentStatus.RUNNING):
        raise HTTPException(status.HTTP_409_CONFLICT, "The assessment is still being processed.")
    try:
        delete_assessments(session, services.file_store, [assessment])
    except Exception as exc:
        logger.exception("Could not delete assessment %s", assessment_id)
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "File storage is unavailable."
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(
    "/assessments/{assessment_id}/photos/{photo_id}",
    response_class=Response,
    responses={200: {"content": {"image/jpeg": {}, "image/png": {}, "image/webp": {}}}},
    summary="Download a stored photo",
)
@limiter.limit(limit("default"))
def get_photo(
    request: Request,
    assessment_id: uuid.UUID,
    photo_id: uuid.UUID,
    services: _Services,
    session: _Session,
    user: _User,
) -> Response:
    _owned(session, assessment_id, user)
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
