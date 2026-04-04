"""Seed facets table from facets_registry.csv."""
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from db.models import Facet
from db.session import get_engine, init_db

REPO_ROOT = Path(__file__).resolve().parents[1]


def seed_facets(csv_path: str | Path | None = None) -> int:
    csv_path = Path(csv_path or REPO_ROOT / "data" / "processed" / "facets_registry.csv")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Run scripts/clean_facets.py first. Missing: {csv_path}")

    init_db()
    engine = get_engine()

    df = pd.read_csv(csv_path)
    inserted = 0
    with Session(engine) as session:
        for _, row in df.iterrows():
            rowd = row.to_dict()
            if "sensitivity_flag" in rowd:
                rowd["sensitivity_flag"] = bool(rowd["sensitivity_flag"])
            if "batch_group" in rowd and pd.notna(rowd["batch_group"]):
                rowd["batch_group"] = int(rowd["batch_group"])
            for k in list(rowd.keys()):
                if pd.isna(rowd[k]):
                    rowd[k] = None
            fid = rowd["facet_id"]
            exists = session.get(Facet, fid)
            if not exists:
                session.add(Facet(**rowd))
                inserted += 1
        session.commit()
    print(f"Seeded {inserted} new facets (total rows in CSV: {len(df)}).")
    return inserted


if __name__ == "__main__":
    seed_facets()
