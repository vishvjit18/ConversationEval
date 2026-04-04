"""Pydantic request/response models for the evaluation API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TurnInput(BaseModel):
    turn_id: int
    role: str
    content: str
    timestamp: Optional[str] = None


class ConversationInput(BaseModel):
    conversation_id: str
    domain: Optional[str] = "general"
    language: Optional[str] = "en"
    scenario_tags: list[str] = Field(default_factory=list)
    turns: list[TurnInput]


class ScoreResult(BaseModel):
    facet_id: str
    facet_name: str
    score: Optional[int] = None
    confidence: float
    evidence_summary: str
    skipped: bool
    skip_reason: Optional[str] = None


class EvaluationResponse(BaseModel):
    conversation_id: str
    run_id: Optional[int] = None
    total_scored: int
    total_skipped: int
    duration_sec: float
    status: Optional[str] = None
    batch_errors: Optional[int] = None
    results_json_path: Optional[str] = None
    chain_outputs_dir: Optional[str] = None
    scores: list[ScoreResult]


class FacetOut(BaseModel):
    model_config = {"from_attributes": True}

    facet_id: str
    facet_name: str
    domain: Optional[str] = None
    subdomain: Optional[str] = None
    scorability: Optional[str] = None
    scoring_dimension: Optional[str] = None
    score_anchor_1: Optional[str] = None
    score_anchor_3: Optional[str] = None
    score_anchor_5: Optional[str] = None
    evaluation_strategy: Optional[str] = None
    batch_group: Optional[int] = None
    sensitivity_flag: Optional[bool] = None
    notes: Optional[str] = None


class ResultsResponse(BaseModel):
    conversation_id: str
    run_id: int
    model_name: Optional[str] = None
    status: Optional[str] = None
    completed_at: Optional[str] = None
    duration_sec: Optional[float] = None
    scores: list[ScoreResult]


class RunSummary(BaseModel):
    id: int
    conversation_id: str
    model_name: Optional[str] = None
    batch_size: Optional[int] = None
    total_facets: Optional[int] = None
    completed_at: Optional[str] = None
    duration_sec: Optional[float] = None
    status: Optional[str] = None


class JobResponse(BaseModel):
    """Returned immediately by POST /evaluate* (202 Accepted); poll GET /evaluate/jobs/{job_id}."""

    job_id: str
    status: str  # "pending" | "running" | "completed" | "failed"
    conversation_id: str
    result: Optional[EvaluationResponse] = None
    error: Optional[str] = None
