"""Create a stratified, blind annotation sample from cleaned test data.

Hides original IndoBERT pseudo-labels in a separate key file to prevent annotator bias.

Usage:
    python src/prepare_annotation.py
    python src/prepare_annotation.py --per-class 100 --seed 42
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

INTERIM_DIR = Path("data/interim")
SOURCE_FILE = INTERIM_DIR / "test_clean.parquet"
SHEET_FILE = INTERIM_DIR / "annotation_sheet.csv"
KEY_FILE = INTERIM_DIR / "annotation_key.parquet"


def build_sample(per_class: int, seed: int, force: bool = False) -> None:
    if SHEET_FILE.exists() and not force:
        raise FileExistsError(
            f"{SHEET_FILE} already exists. Pass --force to overwrite (warning: wipes existing annotations)."
        )

    df = pd.read_parquet(SOURCE_FILE)
    parts = []
    for label in ("negative", "neutral", "positive"):
        subset = df[df["sentiment_label"] == label]
        n = min(per_class, len(subset))
        parts.append(subset.sample(n=n, random_state=seed))

    sampled = (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    sampled.insert(0, "sample_id", [f"T{idx + 1:04d}" for idx in range(len(sampled))])

    # Blind sheet for human annotator (no pseudo-labels!)
    sheet = sampled[["sample_id", "original_text", "clean_text"]].copy()
    sheet["human_label"] = ""
    sheet["is_relevant"] = ""
    sheet["notes"] = ""

    # Key file with pseudo-labels for post-annotation quality audit
    key = sampled[["sample_id", "sentiment", "sentiment_label", "word_count_clean"]].rename(
        columns={"sentiment": "pseudo_sentiment", "sentiment_label": "pseudo_label"}
    )

    # utf-8-sig ensures Excel on Windows opens Indonesian text & emojis cleanly
    sheet.to_csv(SHEET_FILE, index=False, encoding="utf-8-sig")
    key.to_parquet(KEY_FILE, index=False)

    print(f"[saved] blind sheet : {SHEET_FILE} ({len(sheet)} rows)")
    print(f"[saved] audit key   : {KEY_FILE} ({len(key)} rows)")
    print("[info] stratified counts (hidden from sheet):", key["pseudo_label"].value_counts().to_dict())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare stratified blind annotation sheet.")
    parser.add_argument("--per-class", type=int, default=100, help="Samples per pseudo-label class (default: 100).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--force", action="store_true", help="Overwrite existing annotation sheet.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_sample(per_class=args.per_class, seed=args.seed, force=args.force)


if __name__ == "__main__":
    main()
