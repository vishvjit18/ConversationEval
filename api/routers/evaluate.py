"""POST /evaluate — persist conversation and run facet evaluation (async job pattern)."""
from __future__ import annotations

import json
import uuid as _uuid

from fastapi import APIRouter, BackgroundTasks, HTTPException
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, joinedload, selectinload

from api.schemas import (
    ConversationInput,
    EvaluationResponse,
    JobResponse,
    ScoreResult,
)
from db.models import Conversation, EvaluationRun, Score, Turn
from db.session import get_session
from evaluator.pipeline import run_evaluation

router = APIRouter(tags=["evaluate"])

# In-memory job store. Keys are 8-char hex job IDs.
_jobs: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _upsert_conversation(db: Session, payload: ConversationInput) -> None:
    cid = payload.conversation_id
    db.execute(delete(Score).where(Score.conversation_id == cid))
    db.execute(delete(EvaluationRun).where(EvaluationRun.conversation_id == cid))
    db.execute(delete(Turn).where(Turn.conversation_id == cid))
    db.execute(delete(Conversation).where(Conversation.conversation_id == cid))
    db.flush()

    conv = Conversation(
        conversation_id=cid,
        domain=payload.domain,
        language=payload.language or "en",
        scenario_tags=json.dumps(payload.scenario_tags or []),
        total_turns=len(payload.turns),
        source="api",
    )
    db.add(conv)
    for t in payload.turns:
        db.add(
            Turn(
                conversation_id=cid,
                turn_id=t.turn_id,
                role=t.role,
                content=t.content,
                timestamp=t.timestamp,
            )
        )


def _scores_for_run(db: Session, run_id: int | None) -> list[ScoreResult]:
    if run_id is None:
        return []
    stmt = (
        select(Score)
        .where(Score.run_id == run_id)
        .options(joinedload(Score.facet))
    )
    rows = db.scalars(stmt).unique().all()
    results: list[ScoreResult] = []
    for s in rows:
        facet_name = s.facet.facet_name if s.facet is not None else ""
        results.append(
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
    return results


def _new_job(conversation_id: str) -> str:
    job_id = _uuid.uuid4().hex[:8]
    _jobs[job_id] = {
        "job_id": job_id,
        "status": "pending",
        "conversation_id": conversation_id,
        "result": None,
        "error": None,
    }
    return job_id


async def _run_job(job_id: str, conversation_id: str) -> None:
    _jobs[job_id]["status"] = "running"
    try:
        summary = await run_evaluation(conversation_id)
        with get_session() as db:
            scores = _scores_for_run(db, summary.get("run_id"))
        result = EvaluationResponse(
            conversation_id=conversation_id,
            run_id=summary.get("run_id"),
            total_scored=summary.get("total_scored", 0),
            total_skipped=summary.get("total_skipped", 0),
            duration_sec=summary.get("duration_sec", 0.0),
            status=summary.get("status"),
            batch_errors=summary.get("batch_errors"),
            results_json_path=summary.get("results_json_path"),
            chain_outputs_dir=summary.get("chain_outputs_dir"),
            scores=scores,
        )
        _jobs[job_id]["result"] = result.model_dump()
        _jobs[job_id]["status"] = "completed"
    except Exception as exc:
        _jobs[job_id]["status"] = "failed"
        _jobs[job_id]["error"] = str(exc)


def _job_response(job_id: str) -> JobResponse:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    result: EvaluationResponse | None = None
    if job.get("result"):
        result = EvaluationResponse(**job["result"])
    return JobResponse(
        job_id=job_id,
        status=job["status"],
        conversation_id=job["conversation_id"],
        result=result,
        error=job.get("error"),
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/evaluate/jobs/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str) -> JobResponse:
    """Poll evaluation job status. Returns result inline when completed."""
    return _job_response(job_id)


@router.post("/evaluate/{conversation_id}", response_model=JobResponse, status_code=202)
async def evaluate_stored_conversation(
    conversation_id: str, background_tasks: BackgroundTasks
) -> JobResponse:
    """Start an async evaluation job for a conversation already in the database."""
    with get_session() as db:
        conv = db.scalars(
            select(Conversation)
            .where(Conversation.conversation_id == conversation_id)
            .options(selectinload(Conversation.turns))
        ).first()
        if conv is None:
            raise HTTPException(
                status_code=404,
                detail=f"Conversation {conversation_id!r} not found",
            )
        if not conv.turns:
            raise HTTPException(
                status_code=400,
                detail="Conversation has no turns; cannot evaluate",
            )

    job_id = _new_job(conversation_id)
    background_tasks.add_task(_run_job, job_id, conversation_id)
    return _job_response(job_id)


@router.post("/evaluate", response_model=JobResponse, status_code=202)
async def evaluate_conversation(
    payload: ConversationInput, background_tasks: BackgroundTasks
) -> JobResponse:
    """Upsert a conversation and start an async evaluation job."""
    with get_session() as db:
        _upsert_conversation(db, payload)
        db.commit()

    job_id = _new_job(payload.conversation_id)
    background_tasks.add_task(_run_job, job_id, payload.conversation_id)
    return _job_response(job_id)
