"""LCEL evaluation: step 1 (trait summary) once per conversation; steps 2–3 per batch."""
from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama

load_dotenv()

from evaluator.parser import parse_scores
from evaluator.prompts import step1_prompt, step2_prompt, step3_prompt

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
MODEL_NAME = os.getenv("MODEL_NAME", "llama3.2:3b-instruct-q4_K_M")

_llm = ChatOllama(base_url=OLLAMA_BASE_URL, model=MODEL_NAME, temperature=0)
_str_out = StrOutputParser()

_step1 = step1_prompt | _llm | _str_out
_step2 = step2_prompt | _llm | _str_out
_step3 = step3_prompt | _llm | _str_out

# Run once per conversation (see pipeline.run_evaluation).
_trait_summary_chain = _step1.with_retry(
    stop_after_attempt=3, wait_exponential_jitter=True
)

# Per batch: evidence → scores; caller supplies precomputed trait_summary.
_eval_chain = (
    RunnablePassthrough.assign(evidence_text=_step2)
    | RunnablePassthrough.assign(step3_raw=_step3)
).with_retry(stop_after_attempt=3, wait_exponential_jitter=True)


async def evaluate_batch(
    conversation: str, facet_batch: list[str], *, trait_summary: str
) -> list[dict]:
    """
    Run steps 2–3 for one facet batch. ``trait_summary`` must come from a single
    prior ``_trait_summary_chain`` run for the same ``conversation``.
    """
    facet_list = "\n".join(f"- {f}" for f in facet_batch)
    out = await _eval_chain.ainvoke(
        {
            "conversation": conversation,
            "facet_list": facet_list,
            "trait_summary": trait_summary,
        }
    )
    return parse_scores(out["step3_raw"], facet_batch)
