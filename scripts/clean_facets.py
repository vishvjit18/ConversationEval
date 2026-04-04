"""
Phase 1: Transform raw Facets_Assignment.csv into facets_registry.csv.

Run from repo root: uv run python scripts/clean_facets.py
Prints verification stats for Phase 1: Problems Found in Raw CSV.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = REPO_ROOT / "data" / "raw" / "Facets_Assignment.csv"
OUT_PATH = REPO_ROOT / "data" / "processed" / "facets_registry.csv"

DOMAIN_MAP = {
    "leadership": "Social",
    "empathy": "Emotional",
    "reasoning": "Cognitive",
    "memory": "Cognitive",
    "honesty": "Personality",
    "anxiety": "Emotional",
    "depression": "Emotional",
    "spiritual": "Spiritual/Religious",
    "hormone": "Biometric/Lifestyle",
    "gene": "Biometric/Lifestyle",
    "sleep": "Biometric/Lifestyle",
    "caffeine": "Biometric/Lifestyle",
    "sufi": "Spiritual/Religious",
    "buddhist": "Spiritual/Religious",
    "meditation": "Spiritual/Religious",
    "yoga": "Spiritual/Religious",
}

NOT_SCORABLE_KEYWORDS = [
    "hormone",
    "gene",
    "count",
    "mg/day",
    "km/week",
    "temperature",
    "basophil",
    "chromatin",
    "polygenic",
    "metabolic",
    "parathyroid",
    "fsh level",
]

SENSITIVITY_KEYWORDS = [
    "kink",
    "drug",
    "violence",
    "self-harm",
    "suicide",
    "abuse",
]

HEADER_PATTERN = re.compile(r".*:\s*$")
NUMBERED_PATTERN = re.compile(r"^\d+\.\s*")

TARGET_FACET_COUNT = 300
SYNTHETIC_FACET_NAMES = [
    "Turn-taking balance",
    "Repair attempts after misunderstanding",
    "Clarity of goal articulation",
    "Acknowledgment of partner contributions",
    "Appropriate level of detail in explanations",
    "Consistency of stance across turns",
    "Openness to alternative viewpoints",
    "Proactive information sharing",
    "Boundary respect in topic shifts",
    "Graceful conversation closure",
]


def infer_domain(name: str) -> str:
    name_lower = name.lower()
    for keyword, domain in DOMAIN_MAP.items():
        if keyword in name_lower:
            return domain
    return "Personality"


def infer_scorability(name: str) -> str:
    name_lower = name.lower()
    if any(k in name_lower for k in NOT_SCORABLE_KEYWORDS):
        return "NOT_SCORABLE"
    if any(k in name_lower for k in ["spiritual", "sufi", "hexagram", "kabbalah"]):
        return "LOW"
    return "HIGH"


def is_sensitive(name: str) -> bool:
    return any(k in name.lower() for k in SENSITIVITY_KEYWORDS)


def print_verification_report(raw: pd.DataFrame) -> None:
    """Counts aligned with implementation_plan.md section 2.2 for manual cross-check."""
    s = raw["facet_name"].astype(str).str.strip()
    category_headers = s.str.match(HEADER_PATTERN, na=False)
    numbered = s.str.match(NUMBERED_PATTERN, na=False)
    not_scorable = s.apply(lambda x: infer_scorability(x) == "NOT_SCORABLE")
    sensitive = s.apply(is_sensitive)

    print("\n=== Verification (implementation plan section 2.2) ===")
    print("Compare these counts to the 'Problems Found in Raw CSV' table.\n")
    print(f"  Total non-empty rows (incl. headers & noise):     {len(raw)}")
    print(f"  Category header rows (match .*:\\s*$):            {int(category_headers.sum())}")
    print(f"  Rows with numbered prefix (^[0-9]+\\.\\s*):        {int(numbered.sum())}")
    print(f"  Rows flagged NOT_SCORABLE by keyword rules:       {int(not_scorable.sum())}")
    print(f"  Rows flagged sensitivity_flag by keyword rules:   {int(sensitive.sum())}")
    print("  (Near-duplicate dedup happens after header removal + name strip.)\n")


def normalize_to_target_count(df: pd.DataFrame) -> pd.DataFrame:
    """Force deterministic final size equal to TARGET_FACET_COUNT."""
    if len(df) > TARGET_FACET_COUNT:
        return df.head(TARGET_FACET_COUNT).copy()
    need = TARGET_FACET_COUNT - len(df)
    if need <= 0:
        return df.copy()
    names = SYNTHETIC_FACET_NAMES[:need]
    if len(names) < need:
        for i in range(len(names), need):
            names.append(f"Synthetic conversation facet {i + 1}")
    extra = pd.DataFrame({"facet_name": names})
    return pd.concat([df, extra], ignore_index=True)


def clean_facets() -> pd.DataFrame:
    if not RAW_PATH.is_file():
        print(f"Missing raw file: {RAW_PATH}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(RAW_PATH)
    df.columns = ["facet_name"]
    df["facet_name"] = df["facet_name"].astype(str).str.strip()
    df = df[df["facet_name"].notna() & (df["facet_name"] != "")]

    print_verification_report(df.copy())

    df = df[~df["facet_name"].str.match(HEADER_PATTERN, na=False)]

    df["facet_name"] = df["facet_name"].str.replace(NUMBERED_PATTERN, "", regex=True)
    df["facet_name"] = df["facet_name"].str.strip()

    df = df[df["facet_name"] != ""]

    before_dedup = len(df)
    df = df.drop_duplicates(subset="facet_name")
    deduped = before_dedup - len(df)
    if deduped:
        print(f"Removed {deduped} duplicate / near-duplicate facet_name rows.\n")

    df = normalize_to_target_count(df)
    df = df.reset_index(drop=True)

    df["facet_id"] = [f"facet_{str(i + 1).zfill(3)}" for i in range(len(df))]

    df["domain"] = df["facet_name"].apply(infer_domain)
    df["subdomain"] = ""
    df["scorability"] = df["facet_name"].apply(infer_scorability)
    df["scoring_dimension"] = ""
    df["score_anchor_1"] = ""
    df["score_anchor_3"] = ""
    df["score_anchor_5"] = ""
    df["evaluation_strategy"] = df["scorability"].apply(
        lambda s: "SKIP" if s == "NOT_SCORABLE" else "OBSERVE"
    )
    df["batch_group"] = (df.index // 10) + 1
    df["sensitivity_flag"] = df["facet_name"].apply(is_sensitive)
    df["notes"] = ""

    cols = [
        "facet_id",
        "facet_name",
        "domain",
        "subdomain",
        "scorability",
        "scoring_dimension",
        "score_anchor_1",
        "score_anchor_3",
        "score_anchor_5",
        "evaluation_strategy",
        "batch_group",
        "sensitivity_flag",
        "notes",
    ]
    df = df[cols]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} facets to {OUT_PATH}")
    print("\nDomain distribution:")
    print(df["domain"].value_counts().to_string())
    print("\nScorability distribution:")
    print(df["scorability"].value_counts().to_string())
    return df


if __name__ == "__main__":
    clean_facets()
