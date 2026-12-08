"""The recommendation stage. Kept apart from the vision stages so the advice
worker runs without NumPy, OpenCV or torch."""

from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from src.advice.advisor import Advisor
from src.cost.records import load_estimate
from src.pipeline.context import PipelineContext


class AdviceStage:
    """Recommendation on whether to bid, written from the results of the stages before.

    Parameters
    ----------
    advisor : Advisor, optional
        Writes it; without one, the template sums up the numbers.
    sessions : sessionmaker, optional
        Reads the stored cost estimate when the context does not carry it, as
        when the stage runs in its own worker.
    """

    name = "advice"
    # Written from whatever the stages before found; a skipped one is left out
    needs = ()

    def __init__(
        self, advisor: Advisor | None = None, sessions: sessionmaker[Session] | None = None
    ) -> None:
        self._advisor = advisor or Advisor(None)
        self._sessions = sessions

    def run(self, ctx: PipelineContext) -> dict[str, Any]:
        results = ctx.results
        if "cost" not in results and self._sessions is not None:
            with self._sessions() as session:
                cost = load_estimate(session, ctx.assessment_id)
            if cost is not None:
                results = {**results, "cost": cost}
        return self._advisor.advise(ctx.lot, results)
