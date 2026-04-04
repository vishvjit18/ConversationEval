"""
Run full facet evaluation for one conversation (no API).

Prerequisites:
  - docker compose up -d (Ollama on localhost:11434)
  - uv run alembic upgrade head && uv run python -m db.seed
  - Conversation and turns present in data/eval.db

Usage (from repo root):
  uv run python scripts/run_eval_one.py <conversation_id>
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run evaluation pipeline for one conversation_id in the SQLite DB."
    )
    parser.add_argument(
        "conversation_id",
        help="conversations.conversation_id value",
    )
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    async def _run() -> None:
        from evaluator.pipeline import run_evaluation

        summary = await run_evaluation(args.conversation_id)
        print(summary)

    try:
        asyncio.run(_run())
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
