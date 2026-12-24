"""Run initial data quality & exploratory audit on raw parquet splits.

Usage:
    python src/eda_raw.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
REPORT_PATH = Path("reports/eda_raw_summary.json")

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#[A-Za-z0-9_]+")
HTML_ENTITY_RE = re.compile(r"&(?:amp|lt|gt|quot|#\d+);")
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]",
    flags=re.UNICODE,
)


LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "original_text" not in out.columns and "text" in out.columns:
        out["original_text"] = out["text"]
    if "sentiment" not in out.columns and "labels" in out.columns:
        out["sentiment"] = out["labels"]
    if "sentiment_label" not in out.columns and "sentiment" in out.columns:
        out["sentiment_label"] = out["sentiment"].map(LABEL_MAP)
    return out


def audit_split(df: pd.DataFrame, raw_columns: list[str]) -> dict:
    text = df["original_text"].fillna("").astype(str)
    word_counts = text.str.split().str.len()
    return {
        "rows": int(len(df)),
        "raw_columns": raw_columns,
        "nulls": {col: int(df[col].isna().sum()) for col in ("original_text", "sentiment", "sentiment_label")},
        "empty_original_text": int((text.str.strip() == "").sum()),
        "exact_duplicate_original_text": int(text.duplicated().sum()),
        "label_distribution": {
            str(k): int(v) for k, v in df["sentiment_label"].value_counts(dropna=False).items()
        },
        "noise_counts": {
            "has_url": int(text.str.contains(URL_RE).sum()),
            "has_mention": int(text.str.contains(MENTION_RE).sum()),
            "has_hashtag": int(text.str.contains(HASHTAG_RE).sum()),
            "has_html_entity": int(text.str.contains(HTML_ENTITY_RE).sum()),
            "has_emoji": int(text.str.contains(EMOJI_RE).sum()),
            "has_newline": int(text.str.contains(r"[\r\n]").sum()),
        },
        "word_count_stats": {
            "min": int(word_counts.min()),
            "p25": float(word_counts.quantile(0.25)),
            "median": float(word_counts.median()),
            "mean": round(float(word_counts.mean()), 2),
            "p75": float(word_counts.quantile(0.75)),
            "p95": float(word_counts.quantile(0.95)),
            "max": int(word_counts.max()),
        },
    }


def main() -> None:
    splits = {}
    frames = {}
    for name in ("train", "validation", "test"):
        path = RAW_DIR / f"{name}.parquet"
        raw_df = pd.read_parquet(path)
        raw_cols = list(raw_df.columns)
        df = normalize_schema(raw_df)
        frames[name] = df
        splits[name] = audit_split(df, raw_cols)

    # Check cross-split exact overlap on original_text (data leakage check!)
    sets = {
        name: set(df["original_text"].fillna("").astype(str).str.strip())
        for name, df in frames.items()
    }
    overlap = {
        "train_vs_validation": len(sets["train"] & sets["validation"]),
        "train_vs_test": len(sets["train"] & sets["test"]),
        "validation_vs_test": len(sets["validation"] & sets["test"]),
    }

    combined = pd.concat(frames.values(), ignore_index=True)
    combined_text = combined["original_text"].fillna("").astype(str)
    summary = {
        "total_rows": int(len(combined)),
        "total_unique_original_text": int(combined_text.nunique()),
        "total_duplicate_original_text": int(combined_text.duplicated().sum()),
        "cross_split_exact_overlap": overlap,
        "overall_label_distribution": {
            str(k): int(v) for k, v in combined["sentiment_label"].value_counts(dropna=False).items()
        },
        "splits": splits,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
