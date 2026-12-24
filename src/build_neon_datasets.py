"""Assemble Full Neon relabeled datasets from workflow checkpoint and calibrate on test_gold.

Reads:
  - data/interim/neon_shards/all_tweets.jsonl
  - data/interim/relabel_checkpoints/full_neon.jsonl
  - data/interim/{train,validation,test}_clean.parquet
  - data/processed/test_gold.parquet

Writes:
  - data/processed/{train,validation,test}_relabeled_all.parquet
  - data/processed/{train,validation,test}_relabeled.parquet
  - reports/relabeling_neon_summary.json
  - reports/relabel_neon_calibration.json

Usage:
    python src/build_neon_datasets.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
SHARDS_FILE = INTERIM_DIR / "neon_shards/all_tweets.jsonl"
CKPT_FILE = INTERIM_DIR / "relabel_checkpoints/full_neon.jsonl"

LABELS = ["negative", "neutral", "positive"]


def main() -> None:
    # Archive previous flash-lite evaluation if not already archived
    prev_eval = REPORTS_DIR / "relabeled_evaluation.json"
    archive_eval = REPORTS_DIR / "relabeled_evaluation_flash_lite.json"
    if prev_eval.exists() and not archive_eval.exists():
        shutil.copy2(prev_eval, archive_eval)

    # Load mapping gid -> (split, row_idx)
    gid_meta: dict[int, tuple[str, int]] = {}
    with SHARDS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            gid_meta[int(rec["gid"])] = (rec["split"], int(rec["row_idx"]))

    # Load Neon checkpoint
    neon_labels: dict[tuple[str, int], dict] = {}
    with CKPT_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            gid = int(rec["id"])
            if gid in gid_meta:
                neon_labels[gid_meta[gid]] = {"label": rec["l"], "is_relevant": int(rec["r"])}

    summary = {"model": "gemini-4-neon (medium)", "splits": {}}
    test_all_df = None

    for split in ["train", "validation", "test"]:
        df = pd.read_parquet(INTERIM_DIR / f"{split}_clean.parquet").reset_index(drop=True)
        labels, rels = [], []
        missing = 0
        for idx in range(len(df)):
            val = neon_labels.get((split, idx))
            if val is None:
                missing += 1
                labels.append("neutral")
                rels.append(1)
            else:
                labels.append(val["label"])
                rels.append(val["is_relevant"])

        df["llm_label"] = labels
        df["llm_is_relevant"] = rels

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(PROCESSED_DIR / f"{split}_relabeled_all.parquet", index=False)
        rel_df = df[df["llm_is_relevant"] == 1].reset_index(drop=True)
        rel_df.to_parquet(PROCESSED_DIR / f"{split}_relabeled.parquet", index=False)

        if split == "test":
            test_all_df = df

        changed = int((rel_df["llm_label"] != rel_df["sentiment_label"]).sum())
        dist = rel_df["llm_label"].value_counts().to_dict()
        summary["splits"][split] = {
            "rows_total": int(len(df)),
            "rows_relevant": int(len(rel_df)),
            "rows_off_topic": int(len(df) - len(rel_df)),
            "off_topic_pct": round((len(df) - len(rel_df)) / max(len(df), 1) * 100, 2),
            "missing_fallback_rows": missing,
            "labels_changed_vs_pseudo": changed,
            "labels_changed_pct": round(changed / max(len(rel_df), 1) * 100, 2),
            "llm_label_distribution": {k: int(dist.get(k, 0)) for k in LABELS},
        }

    (REPORTS_DIR / "relabeling_neon_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Calibrate blind Full Neon labels against human-verified test_gold (124 rows)
    gold_df = pd.read_parquet(PROCESSED_DIR / "test_gold.parquet")
    assert test_all_df is not None
    lookup = dict(zip(test_all_df["clean_text"], zip(test_all_df["llm_label"], test_all_df["llm_is_relevant"])))

    y_true, y_pred = [], []
    off_topic_on_gold = 0
    matched = 0
    for _, row in gold_df.iterrows():
        hit = lookup.get(row["clean_text"])
        if hit is not None:
            matched += 1
            lbl, rel = hit
            if rel == 0:
                off_topic_on_gold += 1
            y_true.append(row["human_label"])
            y_pred.append(lbl)

    cal = {
        "model": "gemini-4-neon (medium)",
        "matched_gold_rows": matched,
        "total_gold_rows": int(len(gold_df)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred, labels=LABELS)), 4),
        "off_topic_flagged_on_relevant_gold": off_topic_on_gold,
        "labels_order": LABELS,
        "confusion_matrix_human_rows_vs_neon_cols": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }
    (REPORTS_DIR / "relabel_neon_calibration.json").write_text(
        json.dumps(cal, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"calibration": cal, "summary": summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
