"""Evaluate human annotations against original IndoBERT pseudo-labels and export gold test set.

Usage:
    python src/evaluate_annotation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

XLSX_FILE = Path("data/interim/annotation_review.xlsx")
SHEET_FILE = Path("data/interim/annotation_sheet.csv")
KEY_FILE = Path("data/interim/annotation_key.parquet")
GOLD_OUT = Path("data/processed/test_gold.parquet")
REPORT_OUT = Path("reports/annotation_audit.json")

VALID_LABELS = ("negative", "neutral", "positive")
LABEL_TO_INT = {"negative": 0, "neutral": 1, "positive": 2}


def load_annotations(source_path: Path | None = None) -> tuple[pd.DataFrame, Path]:
    path = source_path or (XLSX_FILE if XLSX_FILE.exists() else SHEET_FILE)
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name="Review_Anotasi", dtype=str).fillna("")
        df = df.rename(
            columns={
                "ID": "sample_id",
                "Teks Asli (Tweet)": "original_text",
                "Teks Bersih (Referensi)": "clean_text",
            }
        )
    else:
        df = pd.read_csv(path, dtype=str).fillna("")
    return df, path


def evaluate() -> dict:
    sheet, source_used = load_annotations()
    key = pd.read_parquet(KEY_FILE)
    merged = sheet.merge(key, on="sample_id", how="inner")

    merged["human_label"] = merged["human_label"].str.strip().str.lower()
    merged["is_relevant"] = merged["is_relevant"].str.strip()

    annotated = merged[merged["human_label"] != ""].copy()
    if annotated.empty:
        summary = {
            "status": "pending_annotation",
            "source_file": str(source_used).replace("\\", "/"),
            "total_samples": int(len(merged)),
            "annotated_rows": 0,
            "message": f"No rows annotated yet. Fill human_label in {source_used} first.",
        }
        print(json.dumps(summary, indent=2))
        return summary

    invalid = annotated[~annotated["human_label"].isin(VALID_LABELS)]
    if not invalid.empty:
        bad_ids = invalid["sample_id"].tolist()[:10]
        raise ValueError(
            f"Found {len(invalid)} invalid human_label values (allowed: {VALID_LABELS}). Sample IDs: {bad_ids}"
        )

    # Filter relevant rows if is_relevant was filled
    relevant_mask = annotated["is_relevant"].isin(["", "1", "true", "yes"])
    off_topic_count = int((~relevant_mask).sum())
    eval_df = annotated[relevant_mask].copy()

    y_human = eval_df["human_label"]
    y_pseudo = eval_df["pseudo_label"]

    agreement = float((y_human == y_pseudo).mean())
    kappa = float(cohen_kappa_score(y_human, y_pseudo, labels=list(VALID_LABELS)))
    cm = confusion_matrix(y_human, y_pseudo, labels=list(VALID_LABELS)).tolist()
    cls_report = classification_report(
        y_human, y_pseudo, labels=list(VALID_LABELS), output_dict=True, zero_division=0
    )

    disagreements = eval_df[y_human != y_pseudo][
        ["sample_id", "clean_text", "human_label", "pseudo_label", "notes"]
    ].head(15)

    # Export verified gold set
    GOLD_OUT.parent.mkdir(parents=True, exist_ok=True)
    gold = eval_df[["sample_id", "original_text", "clean_text", "human_label", "pseudo_label", "notes"]].copy()
    gold["sentiment"] = gold["human_label"].map(LABEL_TO_INT)
    gold.to_parquet(GOLD_OUT, index=False)

    summary = {
        "status": "completed",
        "total_samples": int(len(merged)),
        "annotated_rows": int(len(annotated)),
        "off_topic_rows": off_topic_count,
        "evaluated_relevant_rows": int(len(eval_df)),
        "exact_agreement_rate": round(agreement, 4),
        "cohen_kappa": round(kappa, 4),
        "labels_order": list(VALID_LABELS),
        "confusion_matrix_human_rows_vs_pseudo_cols": cm,
        "human_label_distribution": {str(k): int(v) for k, v in y_human.value_counts().items()},
        "pseudo_vs_human_report": cls_report,
        "sample_disagreements": disagreements.to_dict(orient="records"),
        "gold_output_file": str(GOLD_OUT).replace("\\", "/"),
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "pseudo_vs_human_report"}, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    evaluate()
