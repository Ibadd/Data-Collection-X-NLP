"""Merge pre-annotation JSON batches into the blind annotation sheet and generate a pre-audit report.

Usage:
    python src/merge_pre_annotations.py --input-dir <dir_with_pred_batch_json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

SHEET_FILE = Path("data/interim/annotation_sheet.csv")
PRIORITY_FILE = Path("data/interim/annotation_review_priority.csv")
KEY_FILE = Path("data/interim/annotation_key.parquet")
PRE_AUDIT_OUT = Path("reports/pre_annotation_audit.json")

VALID_LABELS = ("negative", "neutral", "positive")
CONF_ORDER = {"low": 0, "medium": 1, "high": 2}


def merge_batches(input_dir: Path) -> dict:
    records = []
    for i in (1, 2, 3):
        path = input_dir / f"pred_batch{i}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing batch file: {path}")
        batch = json.loads(path.read_text(encoding="utf-8"))
        records.extend(batch)

    draft_df = pd.DataFrame(records)
    required = {"sample_id", "draft_label", "draft_is_relevant", "draft_confidence", "draft_reason"}
    missing_cols = required - set(draft_df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns in pre-annotation JSON: {missing_cols}")

    draft_df["draft_label"] = draft_df["draft_label"].astype(str).str.strip().str.lower()
    draft_df["draft_confidence"] = draft_df["draft_confidence"].astype(str).str.strip().str.lower()
    draft_df["draft_is_relevant"] = draft_df["draft_is_relevant"].astype(int)

    bad_labels = draft_df[~draft_df["draft_label"].isin(VALID_LABELS)]
    if not bad_labels.empty:
        raise ValueError(f"Invalid draft_label values: {bad_labels['sample_id'].tolist()[:10]}")

    sheet = pd.read_csv(SHEET_FILE, dtype=str).fillna("")
    base_cols = ["sample_id", "original_text", "clean_text", "human_label", "is_relevant", "notes"]
    sheet = sheet[base_cols]

    if len(draft_df) != len(sheet) or set(draft_df["sample_id"]) != set(sheet["sample_id"]):
        missing_ids = sorted(set(sheet["sample_id"]) - set(draft_df["sample_id"]))
        extra_ids = sorted(set(draft_df["sample_id"]) - set(sheet["sample_id"]))
        raise ValueError(f"ID mismatch! missing={missing_ids[:10]}, extra={extra_ids[:10]}")

    merged = sheet.merge(
        draft_df[["sample_id", "draft_label", "draft_is_relevant", "draft_confidence", "draft_reason"]],
        on="sample_id",
        how="left",
    )

    col_order = [
        "sample_id",
        "original_text",
        "clean_text",
        "draft_label",
        "draft_is_relevant",
        "draft_confidence",
        "draft_reason",
        "human_label",
        "is_relevant",
        "notes",
    ]
    merged = merged[col_order]
    merged.to_csv(SHEET_FILE, index=False, encoding="utf-8-sig")

    # Priority review sheet: low & medium confidence at the top
    priority = merged.copy()
    priority["_conf_rank"] = priority["draft_confidence"].map(CONF_ORDER).fillna(1)
    priority = priority.sort_values(["_conf_rank", "sample_id"]).drop(columns=["_conf_rank"])
    priority.to_csv(PRIORITY_FILE, index=False, encoding="utf-8-sig")

    # Pre-audit comparison vs original IndoBERT pseudo-labels
    key = pd.read_parquet(KEY_FILE)
    audit = merged.merge(key, on="sample_id", how="inner")
    rel = audit[audit["draft_is_relevant"] == 1].copy()

    y_draft = rel["draft_label"]
    y_pseudo = rel["pseudo_label"]
    agreement = float((y_draft == y_pseudo).mean())
    kappa = float(cohen_kappa_score(y_draft, y_pseudo, labels=list(VALID_LABELS)))
    cm = confusion_matrix(y_draft, y_pseudo, labels=list(VALID_LABELS)).tolist()

    disagreements = rel[y_draft != y_pseudo][
        ["sample_id", "clean_text", "draft_label", "pseudo_label", "draft_confidence", "draft_reason"]
    ].head(12)

    summary = {
        "status": "llm_pre_audit_pending_human_review",
        "total_samples": int(len(audit)),
        "relevant_samples": int(len(rel)),
        "off_topic_samples": int((audit["draft_is_relevant"] == 0).sum()),
        "confidence_distribution": {
            str(k): int(v) for k, v in audit["draft_confidence"].value_counts().items()
        },
        "draft_label_distribution_relevant": {
            str(k): int(v) for k, v in y_draft.value_counts().items()
        },
        "pseudo_label_distribution_relevant": {
            str(k): int(v) for k, v in y_pseudo.value_counts().items()
        },
        "exact_agreement_draft_vs_pseudo": round(agreement, 4),
        "cohen_kappa_draft_vs_pseudo": round(kappa, 4),
        "labels_order": list(VALID_LABELS),
        "confusion_matrix_draft_rows_vs_pseudo_cols": cm,
        "sample_disagreements": disagreements.to_dict(orient="records"),
    }

    PRE_AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    PRE_AUDIT_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "sample_disagreements"}, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge pre-annotation JSON batches.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing pred_batch1..3.json")
    args = parser.parse_args()
    merge_batches(args.input_dir)


if __name__ == "__main__":
    main()
