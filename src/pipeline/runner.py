import logging
import uuid
from collections.abc import Callable, Sequence

from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy.orm import Session, sessionmaker

from src.core import tracing
from src.db.models import Assessment
from src.domain.lot import LotInput
from src.domain.results import stage_output
from src.domain.status import STAGE_NAMES, AssessmentStatus, StageStatus
from src.pipeline.context import PhotoRef, PipelineContext, Stage, StageSkipped

logger = logging.getLogger(__name__)


class PipelineRunner:
    """Runs stages of one assessment in order and records progress.

    Every status change is committed straight away, in its own short
    transaction, so the API can show progress while the job runs. The first
    stage that raises fails the assessment; the stages after it are skipped.
    A stage that raises :class:`StageSkipped`, or needs the output of a skipped
    one, is recorded as skipped and the run goes on.

    A runner may cover the first stages only and hand the assessment over for
    the rest, which another process runs with the outputs stored so far. A
    stage whose ``stores_output`` is false keeps its output in the context
    only, for the stages after it in the same run. Every output is checked
    against its model in :mod:`src.domain.results` first, and passed on as
    JSON values, as another process would read it back.

    Jobs are delivered at least once, so a run starts only for an assessment
    that is queued or running, and each delivery is counted: a job that kept
    stopping the worker fails once it is delivered ``max_attempts`` times.

    Parameters
    ----------
    stages : Sequence[Stage]
        Stages in execution order: consecutive names of ``STAGE_NAMES``,
        through the last one unless ``then`` hands over the rest.
    session_factory : sessionmaker
        Database sessions.
    then : callable, optional
        Queues the assessment for the remaining stages once these are done.
    max_attempts : int
        Deliveries of one job before the assessment is failed.
    """

    def __init__(
        self,
        stages: Sequence[Stage],
        session_factory: sessionmaker[Session],
        then: Callable[[uuid.UUID], None] | None = None,
        max_attempts: int = 3,
    ) -> None:
        names = tuple(stage.name for stage in stages)
        start = STAGE_NAMES.index(names[0]) if names and names[0] in STAGE_NAMES else -1
        end = start + len(names)
        rest = STAGE_NAMES[end:]
        if start < 0 or STAGE_NAMES[start:end] != names or bool(rest) != (then is not None):
            raise ValueError(
                f"Stages {names} do not match {STAGE_NAMES}: give consecutive stages, "
                "through the last unless a hand-over runs the rest."
            )
        self._stages = list(stages)
        self._rest = rest
        self._sessions = session_factory
        self._then = then
        self._max_attempts = max_attempts

    def run(self, assessment_id: uuid.UUID) -> None:
        ctx = self._start(assessment_id)
        if ctx is None:
            return

        # One trace per run, a span per stage (src.core.tracing)
        inputs = {
            "assessment_id": str(assessment_id),
            "lot": ctx.lot.model_dump(mode="json", exclude_none=True),
            "photos": len(ctx.photos),
        }
        with tracing.span("assessment", "CHAIN", inputs=inputs) as trace:
            tracing.tag_trace({"assessment_id": str(assessment_id)})
            status = self._run_stages(assessment_id, ctx)
            trace.set_outputs({"status": status.value})

    def _run_stages(self, assessment_id: uuid.UUID, ctx: PipelineContext) -> AssessmentStatus:
        for stage in self._stages:
            missing = ctx.skipped.intersection(getattr(stage, "needs", ()))
            if missing:
                if not self._skip(assessment_id, ctx, stage.name, f"needs {', '.join(missing)}"):
                    return self._deleted(assessment_id)
                continue
            if not self._update(assessment_id, stage=(stage.name, StageStatus.RUNNING)):
                return self._deleted(assessment_id)
            try:
                with tracing.span(stage.name, "TASK") as step:
                    output = stage_output(stage.name, stage.run(ctx))
                    # Nested, as MLflow takes a top-level "model" key (the car's
                    # model in the vehicle stage) for the LLM model of the span
                    step.set_outputs({stage.name: tracing.preview(output)})
            except StageSkipped as reason:
                if not self._skip(assessment_id, ctx, stage.name, str(reason)):
                    return self._deleted(assessment_id)
                continue
            except SoftTimeLimitExceeded:
                logger.error(
                    "Assessment %s hit the time limit at stage %s", assessment_id, stage.name
                )
                self._fail(
                    assessment_id,
                    stage.name,
                    self._stage_names_after(stage.name),
                    f"{stage.name}: the run took longer than its time limit.",
                )
                return AssessmentStatus.FAILED
            except Exception as exc:
                if not self._exists(assessment_id):
                    return self._deleted(assessment_id)
                logger.exception("Assessment %s failed at stage %s", assessment_id, stage.name)
                self._fail(
                    assessment_id,
                    stage.name,
                    self._stage_names_after(stage.name),
                    f"{stage.name}: {exc}",
                )
                return AssessmentStatus.FAILED
            ctx.results[stage.name] = output
            stored = (stage.name, output) if getattr(stage, "stores_output", True) else None
            self._update(assessment_id, stage=(stage.name, StageStatus.DONE), result=stored)

        if self._then is not None:
            return self._hand_over(assessment_id)
        self._update(assessment_id, status=AssessmentStatus.DONE)
        logger.info("Assessment %s done", assessment_id)
        return AssessmentStatus.DONE

    def _hand_over(self, assessment_id: uuid.UUID) -> AssessmentStatus:
        """Queue the remaining stages; the assessment stays running meanwhile."""
        with self._sessions() as session:
            assessment = session.get(Assessment, assessment_id)
            if assessment is not None:
                assessment.attempts = 0
                session.commit()
        try:
            self._then(assessment_id)
        except Exception as exc:
            logger.exception("Could not hand over assessment %s", assessment_id)
            following, *skipped = self._rest
            self._fail(assessment_id, following, skipped, f"{following}: not queued: {exc}")
            return AssessmentStatus.FAILED
        return AssessmentStatus.RUNNING

    def _first_unfinished(self, stages: dict[str, str]) -> str:
        """This runner's first stage that is not done."""
        for stage in self._stages:
            if stages.get(stage.name) != StageStatus.DONE:
                return stage.name
        return self._stages[-1].name

    def _stage_names_after(self, name: str) -> list[str]:
        """The stages after ``name``: this runner's, then those handed over."""
        names = [stage.name for stage in self._stages]
        return names[names.index(name) + 1:] + list(self._rest)

    def _start(self, assessment_id: uuid.UUID) -> PipelineContext | None:
        with self._sessions() as session:
            assessment = session.get(Assessment, assessment_id)
            if assessment is None:
                logger.warning("Assessment %s not found; dropping the job", assessment_id)
                return None
            if assessment.status not in (AssessmentStatus.QUEUED, AssessmentStatus.RUNNING):
                # A duplicate delivery, or one for a run that was already failed
                logger.warning(
                    "Assessment %s is %s; dropping the job", assessment_id, assessment.status
                )
                return None
            assessment.attempts += 1
            if assessment.attempts > self._max_attempts:
                session.commit()
                stage = self._first_unfinished(assessment.stages)
                later = self._stage_names_after(stage)
                logger.error(
                    "Assessment %s delivered %d times; failing it",
                    assessment_id, assessment.attempts,
                )
                self._fail(
                    assessment_id,
                    stage,
                    later,
                    f"{stage}: the worker stopped during this step "
                    f"{self._max_attempts} times; giving up.",
                )
                return None
            assessment.status = AssessmentStatus.RUNNING.value
            assessment.error = None
            session.commit()
            return PipelineContext(
                assessment_id=assessment.id,
                lot=LotInput.model_validate(assessment.lot),
                photos=[PhotoRef(photo.id, photo.storage_key) for photo in assessment.photos],
                results=dict(assessment.results),
                skipped={
                    name
                    for name, status in assessment.stages.items()
                    if status == StageStatus.SKIPPED
                },
            )

    def _skip(
        self, assessment_id: uuid.UUID, ctx: PipelineContext, name: str, reason: str
    ) -> bool:
        logger.info("Assessment %s: stage %s skipped: %s", assessment_id, name, reason)
        ctx.skipped.add(name)
        return self._update(assessment_id, stage=(name, StageStatus.SKIPPED))

    def _exists(self, assessment_id: uuid.UUID) -> bool:
        with self._sessions() as session:
            return session.get(Assessment, assessment_id) is not None

    @staticmethod
    def _deleted(assessment_id: uuid.UUID) -> AssessmentStatus:
        logger.info("Assessment %s was deleted during its run; stopped", assessment_id)
        return AssessmentStatus.FAILED

    def _update(
        self,
        assessment_id: uuid.UUID,
        *,
        status: AssessmentStatus | None = None,
        stage: tuple[str, StageStatus] | None = None,
        result: tuple[str, object] | None = None,
    ) -> bool:
        """Record progress; False when the assessment no longer exists."""
        with self._sessions() as session:
            assessment = session.get(Assessment, assessment_id)
            if assessment is None:
                return False
            # JSON columns are replaced, not mutated, so SQLAlchemy sees the change
            if status is not None:
                assessment.status = status.value
            if stage is not None:
                assessment.stages = {**assessment.stages, stage[0]: stage[1].value}
            if result is not None:
                assessment.results = {**assessment.results, result[0]: result[1]}
            session.commit()
            return True

    def _fail(self, assessment_id: uuid.UUID, stage: str, skipped: list[str], error: str) -> None:
        with self._sessions() as session:
            assessment = session.get(Assessment, assessment_id)
            if assessment is None:
                return
            stages = {**assessment.stages, stage: StageStatus.FAILED.value}
            stages.update({name: StageStatus.SKIPPED.value for name in skipped})
            assessment.stages = stages
            assessment.status = AssessmentStatus.FAILED.value
            assessment.error = error
            session.commit()
