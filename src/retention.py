"""Deleting assessments: on request, and once they pass the retention period.

An assessment goes with everything it owns: its photo files, its rows and,
through the foreign keys, its photos and cost estimate. Files are deleted
first, so a failure leaves rows pointing at missing files rather than files
nothing points at.
"""

import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from src.auth.sessions import purge_expired_sessions
from src.db.models import Assessment
from src.storage.file_store import FileStore

logger = logging.getLogger(__name__)

# Assessments looked at per transaction while purging
PURGE_BATCH = 100


def delete_assessments(
    session: Session, file_store: FileStore, assessments: Sequence[Assessment]
) -> None:
    """Delete the assessments with their files, and commit."""
    keys = [photo.storage_key for assessment in assessments for photo in assessment.photos]
    if keys:
        file_store.delete(keys)
    for assessment in assessments:
        session.delete(assessment)
    session.commit()


def purge_expired(
    sessions: sessionmaker[Session],
    file_store: FileStore,
    days: int | None,
    now: datetime | None = None,
) -> int:
    """Delete assessments older than ``days`` (none when it is None) and
    sign-in sessions past their expiry. Returns the number of assessments
    deleted."""
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days or 0)
    deleted = 0
    while days is not None:
        with sessions() as session:
            batch = session.scalars(
                select(Assessment).where(Assessment.created_at < cutoff).limit(PURGE_BATCH)
            ).all()
            if not batch:
                break
            delete_assessments(session, file_store, batch)
            deleted += len(batch)
    with sessions() as session:
        ended = purge_expired_sessions(session)
        session.commit()
    if deleted or ended:
        logger.info("Purged %d assessment(s) and %d expired session(s)", deleted, ended)
    return deleted
