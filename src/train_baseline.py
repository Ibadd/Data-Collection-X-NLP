"""Train and evaluate Phase 5 baseline: TF-IDF (1-2 grams, emoji-aware) + Logistic Regression.

Selects regularization strength C on `validation_clean.parquet` (Macro-F1), then reports
metrics on:
  1. `validation_clean.parquet` (IndoBERT pseudo-labels)
  2. `test_clean.parquet`       (IndoBERT pseudo-labels)
  3. `test_gold.parquet`        (human-verified gold subset from Phase 4)

Outputs:
  - models/baseline_tfidf_logreg.joblib
  - reports/baseline_metrics.json
  - reports/figures/baseline_confusion_matrix.png

Usage:
    python src/train_baseline.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
MODEL_OUT = Path("models/baseline_tfidf_logreg.joblib")
METRICS_OUT = Path("reports/baseline_metrics.json")
FIG_OUT = Path("reports/figures/baseline_confusion_matrix.png")

LABELS = ["negative", "neutral", "positive"]
C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]


def build_pipeline(c_value: float) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    max_features=25000,
                    sublinear_tf=True,
                    # Keep emojis and standalone ?/! preserved during Phase 3 cleaning
                    token_pattern=r"(?u)\S+",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def evaluate_split(model: Pipeline, texts: pd.Series, y_true: pd.Series) -> dict:
    y_pred = model.predict(texts)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "rows": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report,
        "_y_pred": y_pred,
    }


def extract_top_features(model: Pipeline, top_k: int = 15) -> dict[str, list[dict]]:
    vec: TfidfVectorizer = model.named_steps["tfidf"]
    clf: LogisticRegression = model.named_steps["clf"]
    feature_names = np.array(vec.get_feature_names_out())
    top_by_class: dict[str, list[dict]] = {}
    for idx, cls_name in enumerate(clf.classes_):
        coefs = clf.coef_[idx]
        top_idx = np.argsort(coefs)[-top_k:][::-1]
        top_by_class[str(cls_name)] = [
            {"term": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_idx
        ]
    return top_by_class


def plot_confusion_matrices(cm_test: list[list[int]], cm_gold: list[list[int]], n_test: int, n_gold: int) -> None:
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)

    configs = [
        (axes[0], np.array(cm_test), f"Test Set (Pseudo-Label IndoBERT, n={n_test})"),
        (axes[1], np.array(cm_gold), f"Gold Test Set (Human-Verified, n={n_gold})"),
    ]

    for ax, cm, title in configs:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, np.where(row_sums == 0, 1, row_sums))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(range(len(LABELS)))
        ax.set_yticks(range(len(LABELS)))
        ax.set_xticklabels(LABELS, fontsize=10)
        ax.set_yticklabels(LABELS, fontsize=10)
        ax.set_xlabel("Prediksi Model", fontsize=10)
        ax.set_ylabel("Label Sebenarnya", fontsize=10)

        for i in range(len(LABELS)):
            for j in range(len(LABELS)):
                val = cm[i, j]
                pct = cm_norm[i, j] * 100
                color = "white" if cm_norm[i, j] > 0.55 else "#1E293B"
                ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9.5, fontweight="bold")

    fig.suptitle("Baseline TF-IDF + Logistic Regression: Confusion Matrix", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_OUT, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    train_df = pd.read_parquet(INTERIM_DIR / "train_clean.parquet")
    val_df = pd.read_parquet(INTERIM_DIR / "validation_clean.parquet")
    test_df = pd.read_parquet(INTERIM_DIR / "test_clean.parquet")
    gold_df = pd.read_parquet(PROCESSED_DIR / "test_gold.parquet")

    # Tune C on validation_clean using Macro-F1
    tuning_results = []
    best_model = None
    best_c = None
    best_val_f1 = -1.0

    for c_val in C_GRID:
        pipe = build_pipeline(c_val)
        pipe.fit(train_df["clean_text"], train_df["sentiment_label"])
        val_pred = pipe.predict(val_df["clean_text"])
        val_f1 = float(f1_score(val_df["sentiment_label"], val_pred, labels=LABELS, average="macro", zero_division=0))
        tuning_results.append({"C": c_val, "val_macro_f1": round(val_f1, 4)})
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val
            best_model = pipe

    assert best_model is not None

    val_res = evaluate_split(best_model, val_df["clean_text"], val_df["sentiment_label"])
    test_res = evaluate_split(best_model, test_df["clean_text"], test_df["sentiment_label"])
    gold_res = evaluate_split(best_model, gold_df["clean_text"], gold_df["human_label"])

    # Error analysis on human-verified gold set
    gold_errors_df = gold_df.copy()
    gold_errors_df["pred_label"] = gold_res.pop("_y_pred")
    proba = best_model.predict_proba(gold_df["clean_text"])
    gold_errors_df["pred_confidence"] = np.max(proba, axis=1).round(4)
    val_res.pop("_y_pred")
    test_res.pop("_y_pred")

    errors = (
        gold_errors_df[gold_errors_df["pred_label"] != gold_errors_df["human_label"]]
        .sort_values("pred_confidence", ascending=False)
        [["sample_id", "clean_text", "human_label", "pseudo_label", "pred_label", "pred_confidence"]]
        .head(15)
        .to_dict(orient="records")
    )

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_OUT)

    plot_confusion_matrices(
        cm_test=test_res["confusion_matrix"],
        cm_gold=gold_res["confusion_matrix"],
        n_test=test_res["rows"],
        n_gold=gold_res["rows"],
    )

    summary = {
        "model": "TF-IDF (1-2 gram, emoji-aware) + LogisticRegression(class_weight=balanced)",
        "train_rows": int(len(train_df)),
        "vocab_size": int(len(best_model.named_steps["tfidf"].vocabulary_)),
        "best_C": best_c,
        "tuning_validation_macro_f1": tuning_results,
        "labels_order": LABELS,
        "metrics": {
            "validation_pseudo": val_res,
            "test_pseudo": test_res,
            "test_gold_human": gold_res,
        },
        "top_features_per_class": extract_top_features(best_model, top_k=15),
        "gold_high_confidence_errors": errors,
        "artifacts": {
            "model_path": str(MODEL_OUT).replace("\\", "/"),
            "figure_path": str(FIG_OUT).replace("\\", "/"),
        },
    }

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    compact = {
        "best_C": best_c,
        "vocab_size": summary["vocab_size"],
        "validation_pseudo": {k: val_res[k] for k in ("rows", "accuracy", "macro_f1", "weighted_f1")},
        "test_pseudo": {k: test_res[k] for k in ("rows", "accuracy", "macro_f1", "weighted_f1")},
        "test_gold_human": {k: gold_res[k] for k in ("rows", "accuracy", "macro_f1", "weighted_f1")},
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
