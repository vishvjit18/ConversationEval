"""Parse and validate model JSON score output."""
from __future__ import annotations

import json
import re

from langchain_core.utils.json import parse_json_markdown

_FENCE_STRIP = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)

# If the model's evidence_summary clearly says there is no signal, treat as skipped
# even when it still emitted a numeric score (small models often ignore instructions).
_NO_EVIDENCE_PHRASES = (
    "insufficient evidence",
    "no signal in the conversation",
    "no direct evidence",
    "no direct evidence in the conversation",
    "no direct evidence provided",
    "not enough evidence",
    "unable to determine",
    "cannot be inferred from",
    "cannot be determined from",
    "no observable signal",
    # LLM placeholder text with no actual dialogue (Llama-style)
    "direct quote supporting this facet",
    "direct quote supporting the facet",
    "multiple explicit quotes demonstrating",
)
# If summary likely embeds dialogue (apostrophes / quotes), do not treat as pure placeholder.
def _likely_contains_dialogue(s: str) -> bool:
    return s.count("'") >= 2 or s.count('"') >= 2


# Speaker-attributed line → likely a real quote; do not auto-skip on phrase match alone.
_SPEAKER_PREFIX = re.compile(
    r"\b(user|agent|karis|sharif|\[user\]|\[agent\]|\[karis\]|\[sharif\])\s*:",
    re.IGNORECASE,
)
# Dialogue after a name, e.g. Karis: '...' or Agent: "..."
_QUOTE_AFTER_COLON = re.compile(r":\s*[`'\"\u201c\u2018]")


def _evidence_summary_implies_no_signal(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    low = s.lower()
    if not any(p in low for p in _NO_EVIDENCE_PHRASES):
        return False
    if _SPEAKER_PREFIX.search(s) or _QUOTE_AFTER_COLON.search(s):
        return False
    if _likely_contains_dialogue(s):
        return False
    return True


def _apply_empty_evidence_skip(row: dict) -> dict:
    """Score >= 2 requires substantive evidence; empty summary is invalid."""
    if row.get("skipped"):
        return row
    ev = str(row.get("evidence_summary") or "").strip()
    score = row.get("score")
    if ev or not isinstance(score, int) or score < 2:
        return row
    return {
        "facet": row["facet"],
        "score": None,
        "confidence": 0.0,
        "evidence_summary": "",
        "skipped": True,
        "skip_reason": "empty_evidence",
    }


def _apply_insufficient_evidence_skip(row: dict) -> dict:
    """Normalize rows where the model admits no evidence but still scored."""
    if row.get("skipped"):
        return row
    ev = str(row.get("evidence_summary") or "").strip()
    if not _evidence_summary_implies_no_signal(ev):
        return row
    return {
        "facet": row["facet"],
        "score": None,
        "confidence": 0.0,
        "evidence_summary": "",
        "skipped": True,
        "skip_reason": "insufficient_evidence",
    }


def _normalize_parsed_row(row: dict) -> dict:
    row = _apply_empty_evidence_skip(row)
    row = _apply_insufficient_evidence_skip(row)
    return row


def fallback_scores(facets: list[str], reason: str) -> list[dict]:
    return [
        {
            "facet": f,
            "score": None,
            "confidence": 0.0,
            "evidence_summary": "",
            "skipped": True,
            "skip_reason": reason,
        }
        for f in facets
    ]


def _parse_json_list(raw: str) -> list | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        data = parse_json_markdown(text)
        if isinstance(data, list):
            return data
    except Exception:
        pass
    try:
        cleaned = _FENCE_STRIP.sub("", text).strip()
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except Exception:
        return None
    return None


def parse_scores(raw: str, expected_facets: list[str]) -> list[dict]:
    """
    Decode model output (JSON array of objects), validate fields, and fill missing facets.
    Uses canonical facet strings from expected_facets in the result rows.
    """
    results = _parse_json_list(raw)
    if not isinstance(results, list):
        return fallback_scores(expected_facets, "parse_error")

    validated_by_lower: dict[str, dict] = {}
    for item in results:
        if not isinstance(item, dict):
            continue
        facet = str(item.get("facet", "")).strip()
        if not facet:
            continue
        score = item.get("score")
        confidence = item.get("confidence", 0.5)

        if not isinstance(score, int) or not (1 <= score <= 5):
            score = None

        if not isinstance(confidence, (int, float)):
            confidence = 0.5
        confidence = round(max(0.0, min(1.0, float(confidence))), 3)

        validated_by_lower[facet.lower()] = {
            "score": score,
            "confidence": confidence,
            "evidence_summary": str(item.get("evidence_summary", "") or ""),
            "skipped": False,
            "skip_reason": None,
        }

    final: list[dict] = []
    for facet in expected_facets:
        key = facet.strip().lower()
        if key in validated_by_lower:
            v = validated_by_lower[key]
            final.append(
                {
                    "facet": facet,
                    "score": v["score"],
                    "confidence": v["confidence"],
                    "evidence_summary": v["evidence_summary"],
                    "skipped": v["skipped"],
                    "skip_reason": v["skip_reason"],
                }
            )
        else:
            final.append(
                {
                    "facet": facet,
                    "score": None,
                    "confidence": 0.0,
                    "evidence_summary": "",
                    "skipped": True,
                    "skip_reason": "missing_from_response",
                }
            )
    return [_normalize_parsed_row(r) for r in final]
