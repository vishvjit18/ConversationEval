"""Batch evaluation orchestration and DB persistence."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from db.models import Conversation, EvaluationRun, Facet, Score, Turn
from db.session import get_session
from evaluator.chain import _eval_chain, _trait_summary_chain
from evaluator.parser import fallback_scores, parse_scores

BATCH_SIZE = int(os.getenv("BATCH_SIZE", "5"))
MAX_CONCURRENCY = int(os.getenv("EVAL_MAX_CONCURRENCY", "1"))


def _chunk(lst: list, size: int):
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


def _format_conversation(turns: list[Turn]) -> str:
    lines = []
    for t in sorted(turns, key=lambda x: (x.turn_id is None, x.turn_id or 0)):
        role = (t.role or "unknown").upper()
        lines.append(f"[{role}]: {t.content or ''}")
    return "\n".join(lines)


def _anchor_turn_id(turns: list[Turn]) -> int:
    """Conversation-level scores attach to the first turn (by turn_id) for FK integrity."""
    if not turns:
        raise ValueError("Conversation has no turns; cannot attach scores.")
    ordered = sorted(turns, key=lambda t: (t.turn_id is None, t.turn_id or 0))
    return ordered[0].id


def _sanitize_path_segment(name: str) -> str:
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
    return safe or "conversation"


def _write_evaluation_results_json(
    *,
    output_dir: Path,
    conversation_id: str,
    run_id: int,
    model_name: str,
    batch_size: int,
    total_facets: int,
    completed_at: datetime,
    duration_sec: float,
    status: str,
    batch_errors: int,
    scores: list[dict],
    facet_map: dict[str, str],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{_sanitize_path_segment(conversation_id)}_run_{run_id}.json"
    path = output_dir / filename

    payload = {
        "conversation_id": conversation_id,
        "run_id": run_id,
        "model_name": model_name,
        "batch_size": batch_size,
        "total_facets": total_facets,
        "completed_at": completed_at.isoformat() + "Z",
        "duration_sec": duration_sec,
        "status": status,
        "batch_errors": batch_errors,
        "scores": [
            {
                "facet": item.get("facet"),
                "facet_id": facet_map.get(item.get("facet") or ""),
                "score": item.get("score"),
                "confidence": item.get("confidence"),
                "evidence_summary": item.get("evidence_summary") or "",
                "skipped": item.get("skipped", False),
                "skip_reason": item.get("skip_reason"),
            }
            for item in scores
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _write_chain_step_json(
    *,
    base_dir: Path,
    conversation_id: str,
    batch_index: int,
    facets: list[str],
    trait_summary: str,
    chain_result: dict,
) -> Path:
    """Write one JSON file per batch (shared step1 + per-batch steps 2–3)."""
    conv_dir = base_dir / _sanitize_path_segment(conversation_id)
    conv_dir.mkdir(parents=True, exist_ok=True)
    path = conv_dir / f"batch_{batch_index:03d}.json"
    payload = {
        "conversation_id": conversation_id,
        "batch_index": batch_index,
        "facets": facets,
        "step1_trait_summary": trait_summary,
        "step2_evidence": chain_result.get("evidence_text"),
        "step3_scores_raw": chain_result.get("step3_raw"),
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


async def run_evaluation(conversation_id: str) -> dict:
    """
    Load conversation and scorable facets, run all facet batches via chain.abatch,
    parse results, persist scores and an evaluation_runs row.
    """
    start = time.perf_counter()

    with get_session() as session:
        stmt = (
            select(Conversation)
            .where(Conversation.conversation_id == conversation_id)
            .options(selectinload(Conversation.turns))
        )
        conversation = session.scalars(stmt).first()
        if not conversation:
            raise ValueError(f"Conversation {conversation_id!r} not found")

        conv_text = _format_conversation(list(conversation.turns))
        anchor_id = _anchor_turn_id(list(conversation.turns))

        facet_rows = session.scalars(
            select(Facet)
            .where(Facet.evaluation_strategy != "SKIP")
            .order_by(Facet.batch_group, Facet.facet_id)
        ).all()
        facet_names = [f.facet_name for f in facet_rows]
        facet_map = {f.facet_name: f.facet_id for f in facet_rows}

    batches = list(_chunk(facet_names, BATCH_SIZE))

    trait_summary = ""
    if batches:
        print("Computing conversation-wide trait summary (step 1)...")
        try:
            trait_summary = await _trait_summary_chain.ainvoke(
                {"conversation": conv_text}
            )
        except Exception as e:
            print(f"Error: trait summary (step 1) failed: {e}")
            raise

    inputs = [
        {
            "conversation": conv_text,
            "facet_list": "\n".join(f"- {n}" for n in batch),
            "trait_summary": trait_summary,
        }
        for batch in batches
    ]

    chain_outputs_dir_raw = os.getenv("EVAL_CHAIN_OUTPUTS_DIR", "data/chain_outputs").strip()
    chain_outputs_base: Path | None = (
        Path(chain_outputs_dir_raw) if chain_outputs_dir_raw else None
    )

    raw_outputs: list = []
    if inputs:
        for idx, inp in enumerate(inputs, 1):
            print(f"Processing batch {idx}/{len(inputs)}...")
            try:
                res = await _eval_chain.ainvoke(inp)
                raw_outputs.append(res)
                if chain_outputs_base is not None:
                    try:
                        _write_chain_step_json(
                            base_dir=chain_outputs_base,
                            conversation_id=conversation_id,
                            batch_index=idx,
                            facets=batches[idx - 1],
                            trait_summary=trait_summary,
                            chain_result=res,
                        )
                    except OSError as e:
                        print(f"Warning: could not write chain step JSON (batch {idx}): {e}")
            except Exception as e:
                raw_outputs.append(e)

    all_scores: list[dict] = []
    batch_errors = 0
    for batch, raw in zip(batches, raw_outputs):
        if isinstance(raw, Exception):
            batch_errors += 1
            all_scores.extend(fallback_scores(batch, "chain_error"))
            continue
        step3 = raw.get("step3_raw") if isinstance(raw, dict) else None
        if step3 is None:
            batch_errors += 1
            all_scores.extend(fallback_scores(batch, "chain_error"))
            continue
        all_scores.extend(parse_scores(step3, batch))

    duration = round(time.perf_counter() - start, 2)
    model_name = os.getenv("MODEL_NAME", "llama3.2:3b-instruct-q4_K_M")
    status = "completed"
    if batch_errors and batch_errors < len(batches):
        status = "partial"
    elif batch_errors == len(batches) and batches:
        status = "failed"

    run_id: int | None = None
    completed_at = datetime.utcnow()
    with get_session() as session:
        run = EvaluationRun(
            conversation_id=conversation_id,
            model_name=model_name,
            batch_size=BATCH_SIZE,
            total_facets=len(facet_names),
            completed_at=completed_at,
            duration_sec=duration,
            status=status,
        )
        session.add(run)
        session.flush()
        run_id = run.id

        for item in all_scores:
            facet_id = facet_map.get(item["facet"])
            if facet_id is None:
                continue
            session.add(
                Score(
                    conversation_id=conversation_id,
                    turn_id=anchor_id,
                    facet_id=facet_id,
                    run_id=run_id,
                    score=item["score"],
                    confidence=item["confidence"],
                    evidence_summary=item.get("evidence_summary") or "",
                    skipped=item.get("skipped", False),
                    skip_reason=item.get("skip_reason"),
                )
            )
        session.commit()

    results_json_path: str | None = None
    results_dir_raw = os.getenv("EVAL_RESULTS_DIR", "data/evaluation_results").strip()
    if results_dir_raw and run_id is not None:
        try:
            path = _write_evaluation_results_json(
                output_dir=Path(results_dir_raw),
                conversation_id=conversation_id,
                run_id=run_id,
                model_name=model_name,
                batch_size=BATCH_SIZE,
                total_facets=len(facet_names),
                completed_at=completed_at,
                duration_sec=duration,
                status=status,
                batch_errors=batch_errors,
                scores=all_scores,
                facet_map=facet_map,
            )
            results_json_path = str(path.resolve())
        except OSError as e:
            print(f"Warning: could not write evaluation JSON: {e}")

    chain_outputs_dir_resolved: str | None = None
    if chain_outputs_base is not None:
        chain_outputs_dir_resolved = str(chain_outputs_base.resolve())

    return {
        "conversation_id": conversation_id,
        "run_id": run_id,
        "total_scored": len([s for s in all_scores if s.get("score") is not None]),
        "total_skipped": len([s for s in all_scores if s.get("skipped")]),
        "duration_sec": duration,
        "status": status,
        "batch_errors": batch_errors,
        "results_json_path": results_json_path,
        "chain_outputs_dir": chain_outputs_dir_resolved,
    }
