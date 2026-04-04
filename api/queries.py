"""Shared read queries for evaluation results."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from api.schemas import ResultsResponse, ScoreResult
from db.models import EvaluationRun, Score


def build_results_response(db: Session, run: EvaluationRun) -> ResultsResponse:
    stmt = (
        select(Score)
        .where(Score.run_id == run.id)
        .options(joinedload(Score.facet))
    )
    rows = db.scalars(stmt).unique().all()
    scores: list[ScoreResult] = []
    for s in rows:
        facet_name = s.facet.facet_name if s.facet is not None else ""
        scores.append(
            ScoreResult(
                facet_id=s.facet_id,
                facet_name=facet_name,
                score=s.score,
                confidence=float(s.confidence or 0.0),
                evidence_summary=s.evidence_summary or "",
                skipped=bool(s.skipped),
                skip_reason=s.skip_reason,
            )
        )
    completed = run.completed_at.isoformat() + "Z" if run.completed_at else None
    return ResultsResponse(
        conversation_id=run.conversation_id,
        run_id=run.id,
        model_name=run.model_name,
        status=run.status,
        completed_at=completed,
        duration_sec=run.duration_sec,
        scores=scores,
    )
