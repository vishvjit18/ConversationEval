"""Evaluation run history and scores by run id."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.dependencies import get_db
from api.queries import build_results_response
from api.schemas import ResultsResponse, RunSummary
from db.models import EvaluationRun

router = APIRouter(tags=["runs"])


@router.get("/runs", response_model=list[RunSummary])
def list_runs(limit: int = 100, db: Session = Depends(get_db)) -> list[RunSummary]:
    cap = max(1, min(limit, 500))
    rows = db.scalars(
        select(EvaluationRun).order_by(EvaluationRun.id.desc()).limit(cap)
    ).all()
    out: list[RunSummary] = []
    for r in rows:
        completed = r.completed_at.isoformat() + "Z" if r.completed_at else None
        out.append(
            RunSummary(
                id=r.id,
                conversation_id=r.conversation_id,
                model_name=r.model_name,
                batch_size=r.batch_size,
                total_facets=r.total_facets,
                completed_at=completed,
                duration_sec=r.duration_sec,
                status=r.status,
            )
        )
    return out


@router.get("/runs/{run_id}/results", response_model=ResultsResponse)
def get_run_results(run_id: int, db: Session = Depends(get_db)) -> ResultsResponse:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return build_results_response(db, run)
