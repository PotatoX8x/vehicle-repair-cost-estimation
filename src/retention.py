"""Deleting assessments: on request, with their account, and once they pass
the retention period.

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
from src.db.models import Assessment, User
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


def delete_account(session: Session, file_store: FileStore, user: User) -> None:
    """Delete the user's assessments with their files, then the user and their
    sessions, and commit."""
    owned = session.scalars(select(Assessment).where(Assessment.owner_id == user.id)).all()
    delete_assessments(session, file_store, owned)
    session.delete(user)
    session.commit()


def purge_expired(
    sessions: sessionmaker[Session],
    file_store: FileStore,
    days: int | None,
    now: datetime | None = None,
) -> int:
    """Delete assessments older than ``days`` (none when it is None) and
    sign-in sessions past their expiry. Returns the number of assessments
    deleted.

    A batch that cannot be deleted, as when storage refuses its files, is
    logged and left for the next run, and the purge goes on with the rest.
    """
    cutoff = (now or datetime.now(UTC)) - timedelta(days=days or 0)
    deleted = 0
    failed: set = set()
    while days is not None:
        with sessions() as session:
            batch = session.scalars(
                select(Assessment)
                .where(Assessment.created_at < cutoff, Assessment.id.not_in(failed))
                .limit(PURGE_BATCH)
            ).all()
            if not batch:
                break
            try:
                delete_assessments(session, file_store, batch)
            except Exception:
                ids = [assessment.id for assessment in batch]
                logger.exception("Could not purge %d assessment(s): %s", len(ids), ids)
                failed.update(ids)
                continue
            deleted += len(batch)
    with sessions() as session:
        ended = purge_expired_sessions(session)
        session.commit()
    if deleted or ended:
        logger.info("Purged %d assessment(s) and %d expired session(s)", deleted, ended)
    return deleted
