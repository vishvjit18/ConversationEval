"""Latest evaluation results for a conversation."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from api.dependencies import get_db
from api.queries import build_results_response
from api.schemas import ResultsResponse
from db.models import EvaluationRun

router = APIRouter(tags=["results"])


@router.get("/results/{conversation_id}", response_model=ResultsResponse)
def get_results(conversation_id: str, db: Session = Depends(get_db)) -> ResultsResponse:
    run = db.scalars(
        select(EvaluationRun)
        .where(EvaluationRun.conversation_id == conversation_id)
        .order_by(EvaluationRun.id.desc())
        .limit(1)
    ).first()
    if run is None:
        raise HTTPException(
            status_code=404,
            detail=f"No evaluation run found for conversation {conversation_id!r}",
        )
    return build_results_response(db, run)
