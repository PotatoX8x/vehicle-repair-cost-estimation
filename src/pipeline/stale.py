"""Failing runs that stopped making progress.

A job can vanish: the broker loses it, or the worker that held it is gone for
good. Its assessment would stay queued or running forever, so assessments
unchanged for longer than any run may take are failed, and can be run again.
"""

import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.db.models import Assessment
from src.domain.status import AssessmentStatus, StageStatus

logger = logging.getLogger(__name__)

ACTIVE = (AssessmentStatus.QUEUED.value, AssessmentStatus.RUNNING.value)


def fail_stale(
    sessions: sessionmaker[Session], stale_after: timedelta, now: datetime | None = None
) -> int:
    """Fail queued or running assessments unchanged for ``stale_after``.

    The running stage is marked failed and the pending ones skipped. A job for
    one of them that turns up later is dropped by the runner. Returns how many
    were failed.
    """
    cutoff = (now or datetime.now(UTC)) - stale_after
    minutes = round(stale_after.total_seconds() / 60)
    with sessions() as session:
        stale = session.scalars(
            select(Assessment)
            .where(Assessment.status.in_(ACTIVE))
            .where(Assessment.updated_at < cutoff)
        ).all()
        for assessment in stale:
            assessment.stages = {
                name: {
                    StageStatus.RUNNING.value: StageStatus.FAILED.value,
                    StageStatus.PENDING.value: StageStatus.SKIPPED.value,
                }.get(status, status)
                for name, status in assessment.stages.items()
            }
            assessment.status = AssessmentStatus.FAILED.value
            assessment.error = f"No progress for {minutes} minutes; the run was stopped."
        session.commit()
    if stale:
        logger.warning("Failed %d assessment(s) with no progress", len(stale))
    return len(stale)
