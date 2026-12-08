import uuid
from datetime import UTC, datetime, timedelta

import pytest

from src.db.models import Assessment
from src.db.session import create_tables, make_engine, make_session_factory
from src.domain.status import initial_stages
from src.jobs.queue import make_celery
from src.pipeline.stale import fail_stale
from src.settings import HARD_LIMIT_GRACE, JobSettings
from tests.conftest import new_owner

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)


@pytest.fixture
def sessions():
    engine = make_engine("sqlite:///:memory:")
    create_tables(engine)
    return make_session_factory(engine)


def add(sessions, status, stages=None, minutes_ago=0):
    assessment = Assessment(
        id=uuid.uuid4(),
        status=status,
        stages={**initial_stages(), **(stages or {})},
        lot={},
        results={},
        updated_at=NOW - timedelta(minutes=minutes_ago),
    )
    with sessions() as session:
        assessment.owner_id = new_owner(session)
        session.add(assessment)
        session.commit()
    return assessment.id


def load(sessions, assessment_id):
    with sessions() as session:
        return session.get(Assessment, assessment_id)


def test_a_run_without_progress_is_failed(sessions):
    assessment_id = add(
        sessions, "running", {"photos": "done", "parts": "running"}, minutes_ago=31
    )

    assert fail_stale(sessions, timedelta(minutes=30), now=NOW) == 1

    assessment = load(sessions, assessment_id)
    assert assessment.status == "failed"
    assert assessment.error == "No progress for 30 minutes; the run was stopped."
    assert [assessment.stages[name] for name in ("photos", "parts", "cost")] == [
        "done", "failed", "skipped",
    ]


def test_a_job_lost_before_it_started_is_failed(sessions):
    assessment_id = add(sessions, "queued", minutes_ago=45)

    fail_stale(sessions, timedelta(minutes=30), now=NOW)

    assessment = load(sessions, assessment_id)
    assert assessment.status == "failed"
    assert set(assessment.stages.values()) == {"skipped"}


def test_recent_and_finished_runs_are_left_alone(sessions):
    recent = add(sessions, "running", minutes_ago=5)
    done = add(sessions, "done", minutes_ago=600)

    assert fail_stale(sessions, timedelta(minutes=30), now=NOW) == 0

    assert (load(sessions, recent).status, load(sessions, done).status) == ("running", "done")


def test_job_settings_come_from_the_jobs_block():
    settings = JobSettings.model_validate(
        {"time_limit": 300, "max_attempts": 5, "stale_after_minutes": 20}
    )

    assert (settings.time_limit, settings.max_attempts) == (300, 5)
    assert settings.stale_after == timedelta(minutes=20)


def test_a_stale_period_within_the_time_limit_is_refused():
    with pytest.raises(ValueError, match="stale_after_minutes must exceed"):
        JobSettings(time_limit=1800, stale_after_minutes=30)


def test_the_time_limits_reach_the_celery_app():
    conf = make_celery("memory://", JobSettings(time_limit=300)).conf

    assert conf.task_soft_time_limit == 300
    assert conf.task_time_limit == 300 + HARD_LIMIT_GRACE
    assert conf.task_reject_on_worker_lost is False
    assert conf.broker_transport_options["visibility_timeout"] >= conf.task_time_limit
