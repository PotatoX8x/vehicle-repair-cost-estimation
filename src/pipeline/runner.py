import logging
import uuid
from collections.abc import Sequence

from sqlalchemy.orm import Session, sessionmaker

from src.core import tracing
from src.db.models import Assessment
from src.domain.lot import LotInput
from src.domain.status import STAGE_NAMES, AssessmentStatus, StageStatus
from src.pipeline.context import PhotoRef, PipelineContext, Stage

logger = logging.getLogger(__name__)


class PipelineRunner:
    """Runs the stages of one assessment in order and records progress.

    Every status change is committed straight away, in its own short
    transaction, so the API can show progress while the job runs. The first
    stage that raises fails the assessment; the stages after it are skipped.

    Parameters
    ----------
    stages : Sequence[Stage]
        Stages in execution order; names must match ``STAGE_NAMES``.
    session_factory : sessionmaker
        Database sessions.
    """

    def __init__(self, stages: Sequence[Stage], session_factory: sessionmaker[Session]) -> None:
        names = tuple(stage.name for stage in stages)
        if names != STAGE_NAMES:
            raise ValueError(f"Stages {names} do not match {STAGE_NAMES}.")
        self._stages = list(stages)
        self._sessions = session_factory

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
        for index, stage in enumerate(self._stages):
            self._update(assessment_id, stage=(stage.name, StageStatus.RUNNING))
            try:
                with tracing.span(stage.name, "TASK") as step:
                    output = stage.run(ctx)
                    # Nested, as MLflow takes a top-level "model" key (the car's
                    # model in the vehicle stage) for the LLM model of the span
                    step.set_outputs({stage.name: tracing.preview(output)})
            except Exception as exc:
                logger.exception("Assessment %s failed at stage %s", assessment_id, stage.name)
                skipped = [later.name for later in self._stages[index + 1:]]
                self._fail(assessment_id, stage.name, skipped, f"{stage.name}: {exc}")
                return AssessmentStatus.FAILED
            ctx.results[stage.name] = output
            self._update(
                assessment_id, stage=(stage.name, StageStatus.DONE), result=(stage.name, output)
            )

        self._update(assessment_id, status=AssessmentStatus.DONE)
        logger.info("Assessment %s done", assessment_id)
        return AssessmentStatus.DONE

    def _start(self, assessment_id: uuid.UUID) -> PipelineContext | None:
        with self._sessions() as session:
            assessment = session.get(Assessment, assessment_id)
            if assessment is None:
                logger.warning("Assessment %s not found; dropping the job", assessment_id)
                return None
            assessment.status = AssessmentStatus.RUNNING.value
            assessment.error = None
            session.commit()
            return PipelineContext(
                assessment_id=assessment.id,
                lot=LotInput.model_validate(assessment.lot),
                photos=[PhotoRef(photo.id, photo.storage_key) for photo in assessment.photos],
            )

    def _update(
        self,
        assessment_id: uuid.UUID,
        *,
        status: AssessmentStatus | None = None,
        stage: tuple[str, StageStatus] | None = None,
        result: tuple[str, object] | None = None,
    ) -> None:
        with self._sessions() as session:
            assessment = session.get(Assessment, assessment_id)
            if assessment is None:
                return
            # JSON columns are replaced, not mutated, so SQLAlchemy sees the change
            if status is not None:
                assessment.status = status.value
            if stage is not None:
                assessment.stages = {**assessment.stages, stage[0]: stage[1].value}
            if result is not None:
                assessment.results = {**assessment.results, result[0]: result[1]}
            session.commit()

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
