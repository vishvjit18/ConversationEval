"""Seed facets table from facets_registry.csv."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from db.models import Conversation, EvaluationRun, Facet, Score, Turn
from db.session import get_engine, init_db

REPO_ROOT = Path(__file__).resolve().parents[1]


def _row_to_facet_dict(row: pd.Series) -> dict:
    rowd = row.to_dict()
    if "sensitivity_flag" in rowd:
        rowd["sensitivity_flag"] = bool(rowd["sensitivity_flag"])
    if "batch_group" in rowd and pd.notna(rowd["batch_group"]):
        rowd["batch_group"] = int(rowd["batch_group"])
    for k in list(rowd.keys()):
        if pd.isna(rowd[k]):
            rowd[k] = None
    return rowd


def _clear_eval_tables(session) -> None:
    """Remove all evaluation data and facets (FK-safe order)."""
    session.execute(delete(Score))
    session.execute(delete(EvaluationRun))
    session.execute(delete(Turn))
    session.execute(delete(Conversation))
    session.execute(delete(Facet))
    session.flush()


def seed_facets(
    csv_path: str | Path | None = None,
    *,
    reset: bool = False,
) -> tuple[int, int]:
    """
    Load facets from CSV.

    - Default: upsert by ``facet_id`` (updates existing rows so registry changes apply).
    - ``reset=True``: delete scores, runs, turns, conversations, facets; then insert all
      rows (use after ``clean_facets.py`` if facet names permuted and upsert hits
      unique-constraint errors on ``facet_name``).
    """
    csv_path = Path(csv_path or REPO_ROOT / "data" / "processed" / "facets_registry.csv")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Run scripts/clean_facets.py first. Missing: {csv_path}")

    init_db()
    engine = get_engine()

    df = pd.read_csv(csv_path)
    inserted = 0
    updated = 0
    with Session(engine) as session:
        if reset:
            _clear_eval_tables(session)
        else:
            # Free facet_name unique constraint while rebinding names to facet_ids.
            for f in session.scalars(select(Facet)).all():
                f.facet_name = f"__tmp__{f.facet_id}"
            session.flush()

        for _, row in df.iterrows():
            rowd = _row_to_facet_dict(row)
            fid = rowd["facet_id"]
            existing = session.get(Facet, fid)
            if existing is None:
                session.add(Facet(**rowd))
                inserted += 1
            else:
                for key, val in rowd.items():
                    setattr(existing, key, val)
                updated += 1

        if not reset:
            session.execute(delete(Facet).where(Facet.facet_name.like("__tmp__%")))

        session.commit()

    if reset:
        print(
            f"Reset DB evaluation tables and seeded {inserted} facets "
            f"(CSV rows: {len(df)})."
        )
    else:
        print(
            f"Seeded {inserted} new facets, updated {updated} existing "
            f"(CSV rows: {len(df)})."
        )
    return inserted, updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Seed facets from facets_registry.csv")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Wipe scores, runs, turns, conversations, and facets, then insert from CSV",
    )
    args = parser.parse_args()
    seed_facets(reset=args.reset)
