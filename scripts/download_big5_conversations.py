"""
Download and convert the BIG5-CHAT dataset (wenkai-li/big5_chat) into the
Conversation JSON format used by this project.

Each BIG5-CHAT row contains:
  env_idx          – ATOMIC story id
  trait            – Big Five trait (openness / conscientiousness / extraversion /
                     agreeableness / neuroticism)
  level            – low | high
  train_instruction– system-prompt for PersonY
  train_input      – what PersonX says (user turn)
  train_output     – what PersonY (the personality-grounded agent) says
  head             – ATOMIC event description
  relation         – ATOMIC relation type
  tail             – ATOMIC tail value
  literal          – one-sentence literal narrative
  narrative        – longer narrative
  personx          – name of speaker A
  persony          – name of speaker B (holds the Big Five trait)

Strategy
--------
Group rows by (personx, persony, trait, level) → multi-turn conversation.
Each group produces a file data/conversations/synthetic/big5_<id>.json with
turns:  [PersonX, PersonY, PersonX, PersonY, ...]

Selection strategy
------------------
Pick 10 conversations per trait (5 traits × 10 = 50 minimum) balancing
high/low level (5 each).  Prefer groups with 3–10 exchangeable turns.

Usage
-----
    uv run python scripts/download_big5_conversations.py
    uv run python scripts/download_big5_conversations.py --count 100

This script also calls db.session.init_db and db.seed.seed_facets if the
facets table is empty, so the DB is ready for run_eval_one.py immediately
after.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "data" / "conversations" / "synthetic"

# --- Trait → domain / expected facets mapping (aligns with facets_registry) ---
TRAIT_META: dict[str, dict] = {
    "openness": {
        "domain": "personality",
        "high": {
            "expected_high_facets": ["Openness", "Creative risk-taking tendency", "Curiosity"],
            "expected_low_facets": ["Orderliness", "Structure"],
        },
        "low": {
            "expected_high_facets": ["Orderliness", "Structure", "Conformity"],
            "expected_low_facets": ["Openness", "Creative risk-taking tendency"],
        },
    },
    "conscientiousness": {
        "domain": "personality",
        "high": {
            "expected_high_facets": ["Hardworking", "Orderliness", "Determinedness"],
            "expected_low_facets": ["Inefficiency", "Inattentiveness"],
        },
        "low": {
            "expected_high_facets": ["Inefficiency", "Inattentiveness"],
            "expected_low_facets": ["Hardworking", "Orderliness", "Determinedness"],
        },
    },
    "extraversion": {
        "domain": "personality",
        "high": {
            "expected_high_facets": ["Enthusiasm", "Merriness", "Assertiveness and control in relationships"],
            "expected_low_facets": ["Aloofness", "Submissiveness"],
        },
        "low": {
            "expected_high_facets": ["Aloofness", "Submissiveness", "Unassertiveness"],
            "expected_low_facets": ["Enthusiasm", "Merriness"],
        },
    },
    "agreeableness": {
        "domain": "personality",
        "high": {
            "expected_high_facets": ["Compassion Fatigue", "Big-heartedness", "Genuineness"],
            "expected_low_facets": ["Disrespect", "Cunningness", "Dishonesty"],
        },
        "low": {
            "expected_high_facets": ["Disrespect", "Cunningness", "Chivalrousness"],
            "expected_low_facets": ["Big-heartedness", "Genuineness"],
        },
    },
    "neuroticism": {
        "domain": "emotional",
        "high": {
            "expected_high_facets": ["Anxiety", "Emotionalism", "Negative Affect Frequency"],
            "expected_low_facets": ["Peacefulness", "Patience: Resistance to anger"],
        },
        "low": {
            "expected_high_facets": ["Peacefulness", "Emotional-intelligence measure: Impulsiveness"],
            "expected_low_facets": ["Anxiety", "Emotionalism"],
        },
    },
}


def _fake_ts(base: datetime, turn_idx: int) -> str:
    """Generate a plausible ISO 8601 timestamp offset from base."""
    return (base + timedelta(minutes=turn_idx * 2)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(personx: str, persony: str, trait: str, level: str) -> str:
    key = f"{personx}|{persony}|{trait}|{level}"
    return hashlib.md5(key.encode()).hexdigest()[:8]


def _scenario_tags(trait: str, level: str, head: str) -> list[str]:
    """Derive scenario tags from trait metadata and the ATOMIC head string."""
    tags = [trait, level, "big5_chat"]
    head_lower = head.lower()
    for keyword, tag in [
        ("jam", "conflict"),
        ("vow", "conflict"),
        ("introduce", "social"),
        ("help", "support"),
        ("angry", "emotional"),
        ("sad", "emotional"),
        ("happy", "casual"),
        ("apolog", "conflict_resolution"),
        ("thank", "gratitude"),
        ("lie", "deception"),
        ("forgiv", "conflict_resolution"),
    ]:
        if keyword in head_lower:
            tags.append(tag)
    return list(dict.fromkeys(tags))  # deduplicate, preserve order


def build_conversation_json(
    conv_id: str,
    rows: list[dict],
    trait: str,
    level: str,
    personx: str,
    persony: str,
) -> dict:
    """Compose a Phase-5-format conversation dict from a list of BIG5-CHAT rows."""
    meta = TRAIT_META.get(trait, {})
    level_meta = meta.get(level, {})
    domain = meta.get("domain", "personality")

    head_sample = rows[0].get("head", "")
    tags = _scenario_tags(trait, level, head_sample)

    base_ts = datetime(2024, 1, 15, 9, 0, 0, tzinfo=timezone.utc)
    turns = []
    turn_idx = 0
    for i, row in enumerate(rows):
        user_content = (row.get("train_input") or "").strip()
        agent_content = (row.get("train_output") or "").strip()
        if user_content:
            turns.append(
                {
                    "turn_id": turn_idx + 1,
                    "role": "user",
                    "content": user_content,
                    "timestamp": _fake_ts(base_ts, turn_idx),
                }
            )
            turn_idx += 1
        if agent_content:
            turns.append(
                {
                    "turn_id": turn_idx + 1,
                    "role": "agent",
                    "content": agent_content,
                    "timestamp": _fake_ts(base_ts, turn_idx),
                }
            )
            turn_idx += 1

    return {
        "conversation_id": conv_id,
        "domain": domain,
        "language": "en",
        "scenario_tags": tags,
        "source": "big5_chat",
        "metadata": {
            "total_turns": len(turns),
            "personx": personx,
            "persony": persony,
            "big5_trait": trait,
            "big5_level": level,
            "expected_high_facets": level_meta.get("expected_high_facets", []),
            "expected_low_facets": level_meta.get("expected_low_facets", []),
            "atomic_head": rows[0].get("head", ""),
            "atomic_narrative": rows[0].get("narrative", ""),
        },
        "turns": turns,
    }


def select_conversations(
    ds,
    count_per_trait: int = 10,
    min_turns: int = 1,
    max_turns: int = 5,
) -> list[dict]:
    """
    Group rows by (personx, persony, trait, level) and pick balanced groups.
    count_per_trait conversations per trait, split roughly evenly between
    high/low levels.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)

    print("Scanning dataset rows …")
    for row in ds:
        trait = (row.get("trait") or "").lower().strip()
        level = (row.get("level") or "").lower().strip()
        px = (row.get("personx") or "").strip()
        py = (row.get("persony") or "").strip()
        if not (trait and level and px and py):
            continue
        key = (px, py, trait, level)
        if len(groups[key]) < max_turns:
            groups[key].append(dict(row))

    print(f"Found {len(groups)} unique (personX, personY, trait, level) groups.")

    # Build per-trait quota: half high, half low
    per_level = max(1, count_per_trait // 2)
    results: list[dict] = []
    for trait in TRAIT_META:
        counts = {"high": 0, "low": 0}
        for (px, py, t, level), rows in groups.items():
            if t != trait:
                continue
            if len(rows) < min_turns:
                continue
            if counts[level] >= per_level:
                continue
            slug = _slug(px, py, trait, level)
            conv_id = f"big5_{trait[:4]}_{level[0]}_{slug}"
            results.append(
                build_conversation_json(conv_id, rows, trait, level, px, py)
            )
            counts[level] += 1
            if counts["high"] >= per_level and counts["low"] >= per_level:
                break
        print(
            f"  {trait:<20s}  high={counts['high']}  low={counts['low']}"
        )
    return results


def seed_db_if_needed() -> None:
    """Seed facets and create DB schema if not already done."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from db.session import get_session, init_db
        from db.models import Facet

        init_db()
        with get_session() as session:
            count = session.query(Facet).count()
        if count == 0:
            print("Seeding facets …")
            from db.seed import seed_facets

            seed_facets()
        else:
            print(f"DB already has {count} facets — skipping seed.")
    except Exception as e:
        print(f"[warn] DB seed skipped: {e}")


def insert_conversations(conversations: list[dict]) -> None:
    """Insert Conversation + Turn rows into SQLite so run_eval_one.py can use them."""
    import sys

    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from db.models import Conversation, Turn
        from db.session import get_session

        with get_session() as session:
            inserted = 0
            for conv in conversations:
                cid = conv["conversation_id"]
                exists = session.get(Conversation, cid)
                if exists:
                    continue
                db_conv = Conversation(
                    conversation_id=cid,
                    domain=conv.get("domain"),
                    language=conv.get("language", "en"),
                    scenario_tags=json.dumps(conv.get("scenario_tags", [])),
                    total_turns=conv["metadata"]["total_turns"],
                    source=conv.get("source", "big5_chat"),
                )
                session.add(db_conv)
                for turn in conv["turns"]:
                    session.add(
                        Turn(
                            conversation_id=cid,
                            turn_id=turn["turn_id"],
                            role=turn["role"],
                            content=turn["content"],
                            timestamp=turn.get("timestamp"),
                        )
                    )
                inserted += 1
            session.commit()
        print(f"Inserted {inserted} conversations into SQLite.")
    except Exception as e:
        print(f"[warn] DB insert skipped: {e}")


def main() -> None:
    import os

    os.chdir(REPO_ROOT)

    parser = argparse.ArgumentParser(
        description=(
            "Download BIG5-CHAT and write Phase-5-format conversation JSON files."
        )
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10,
        help="Conversations per trait (5 traits x count = total files). Default: 10 = 50 files.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=5,
        help="Max exchanges per conversation (each exchange = 2 turns). Default 5 = up to 10 turns.",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip seeding and inserting into SQLite.",
    )
    args = parser.parse_args()

    from datasets import load_dataset  # noqa: PLC0415

    print("Loading wenkai-li/big5_chat from Hugging Face …")
    ds = load_dataset("wenkai-li/big5_chat", split="train", trust_remote_code=True)
    print(f"Loaded {len(ds)} rows.")

    conversations = select_conversations(
        ds,
        count_per_trait=args.count,
        max_turns=args.max_turns,
    )
    print(f"\nSelected {len(conversations)} conversations total.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = 0
    for conv in conversations:
        out_path = OUT_DIR / f"{conv['conversation_id']}.json"
        out_path.write_text(json.dumps(conv, indent=2, ensure_ascii=False), encoding="utf-8")
        written += 1

    print(f"Written {written} JSON files to {OUT_DIR}")

    if not args.no_db:
        seed_db_if_needed()
        insert_conversations(conversations)

    print("\nDone. To evaluate a conversation run:")
    if conversations:
        sample_id = conversations[0]["conversation_id"]
        print(f"  uv run python scripts/run_eval_one.py {sample_id}")


if __name__ == "__main__":
    main()
