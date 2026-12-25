"""Fine-tune IndoBERTweet on clean Full Neon relabeled dataset (9,133 relevant tweets).

Evaluates apples-to-apples on validation_relabeled (n=189), test_relabeled (n=1,740),
and human-verified test_gold (n=124), then computes corpus sentiment distribution across
all 9,133 relevant tweets and updates comparison figures.

Outputs:
  - models/indobert_finetuned/
  - reports/indobert_finetune_evaluation.json
  - reports/figures/before_vs_after_relabeling.png
  - reports/figures/indobert_confusion_matrix.png

Usage:
    python src/train_indobert.py
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = Path("models") / "indobert_finetuned"

LABELS = ["negative", "neutral", "positive"]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
ID_TO_LABEL = {idx: lbl for idx, lbl in enumerate(LABELS)}

PRIMARY_MODEL = "indolem/indobertweet-base-uncased"
FALLBACK_MODEL = "indobenchmark/indobert-base-p1"

SEED = 42
MAX_LENGTH = 128
BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
GRAD_ACCUM_STEPS = 2
EPOCHS = 4
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10

URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
SPACE_RE = re.compile(r"\s+")


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def preprocess_indobert(text: str) -> str:
    """Light normalization from original_text preserving emojis, punctuation, and slang."""
    s = "" if pd.isna(text) else str(text)
    s = URL_RE.sub("", s)
    s = MENTION_RE.sub("@USER", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


class TextClassificationDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None = None) -> None:
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        item = {"text": self.texts[idx]}
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


def make_collate_fn(tokenizer, max_length: int = MAX_LENGTH):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        texts = [b["text"] for b in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        if "label" in batch[0]:
            enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    return collate


def eval_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
            4,
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)),
            4,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def pct_breakdown(series: pd.Series) -> dict:
    total = int(len(series))
    counts = series.value_counts().to_dict()
    return {
        "total": total,
        "counts": {lbl: int(counts.get(lbl, 0)) for lbl in LABELS},
        "percentages": {
            lbl: round(int(counts.get(lbl, 0)) / max(total, 1) * 100, 2) for lbl in LABELS
        },
    }


@torch.no_grad()
def predict_loader(model, loader: DataLoader, device: torch.device, use_amp: bool) -> list[str]:
    model.eval()
    preds: list[str] = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(**inputs).logits
        pred_ids = logits.argmax(dim=-1).cpu().numpy().tolist()
        preds.extend([ID_TO_LABEL[i] for i in pred_ids])
    return preds


def load_pretrained_backbone():
    for model_name in [PRIMARY_MODEL, FALLBACK_MODEL]:
        try:
            print(f"[model] Loading {model_name} ...")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=len(LABELS),
                id2label=ID_TO_LABEL,
                label2id=LABEL_TO_ID,
            )
            print(f"[model] Successfully loaded {model_name}")
            return model_name, tokenizer, model
        except Exception as exc:
            print(f"[warn] Failed to load {model_name}: {exc}")
    raise RuntimeError("Failed to load both primary and fallback IndoBERT models.")


def plot_before_vs_after_with_indobert(
    relabeled_eval: dict,
    indobert_gold_metrics: dict,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    comp = relabeled_eval["comparison_gold_human_n124"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=150)
    models = ["TF-IDF +\nLogReg", "FastText +\nBiLSTM", "IndoBERTweet\n(Fine-Tuned)"]
    x = np.arange(len(models))
    w = 0.34

    for ax, metric_key, title in [
        (axes[0], "accuracy", "Accuracy pada Gold Test Set (Human, n=124)"),
        (axes[1], "macro_f1", "Macro-F1 pada Gold Test Set (Human, n=124)"),
    ]:
        before_vals = [
            comp["tfidf_logreg_before"][metric_key] * 100,
            comp["fasttext_bilstm_before"][metric_key] * 100,
            (40.32 if metric_key == "accuracy" else 39.99),
        ]
        after_vals = [
            comp["tfidf_logreg_after"][metric_key] * 100,
            comp["fasttext_bilstm_after"][metric_key] * 100,
            indobert_gold_metrics[metric_key] * 100,
        ]
        b1 = ax.bar(
            x - w / 2,
            before_vals,
            width=w,
            label="Sebelum (Pseudo-label IndoBERT awal)",
            color="#94A3B8",
        )
        b2 = ax.bar(
            x + w / 2,
            after_vals,
            width=w,
            label="Sesudah (Full Neon Relabeled)",
            color="#2563EB",
        )
        # Highlight IndoBERTweet bar in deeper navy/emerald accent
        b2[2].set_color("#0F766E")

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Skor (%)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.5,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold",
                )
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle(
        "Dampak Pembersihan Label (Full Neon) & Fine-Tuning IndoBERTweet pada Gold Test Set (n=124)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIG_DIR / "before_vs_after_relabeling.png", bbox_inches="tight")
    plt.close(fig)


def plot_indobert_confusion_matrix(cm: list[list[int]], acc: float, macro_f1: float) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    arr = np.array(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(arr, cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_labels = ["Negatif", "Netral", "Positif"]
    ax.set_xticks(np.arange(len(LABELS)))
    ax.set_yticks(np.arange(len(LABELS)))
    ax.set_xticklabels(tick_labels, fontsize=10.5)
    ax.set_yticklabels(tick_labels, fontsize=10.5)
    ax.set_xlabel("Prediksi Model", fontsize=11, fontweight="bold")
    ax.set_ylabel("Label Manusia (Gold)", fontsize=11, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix IndoBERTweet Fine-Tuned\nGold Test Set (n=124) | Acc {acc*100:.2f}% | Macro-F1 {macro_f1:.4f}",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    thresh = arr.max() / 2.0 if arr.max() > 0 else 0.5
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "#0F172A"
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "indobert_confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[env] torch={torch.__version__} | cuda={torch.cuda.is_available()} | device={gpu_name}")

    # Load datasets (consistent with train_relabeled.py)
    train_df = pd.read_parquet(PROCESSED_DIR / "train_relabeled.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "validation_relabeled.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test_relabeled.parquet")
    gold_df = pd.read_parquet(PROCESSED_DIR / "test_gold.parquet")

    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if "llm_is_relevant" in df.columns:
            before = len(df)
            filtered = df[df["llm_is_relevant"] == True].reset_index(drop=True)  # noqa: E712
            if name == "train":
                train_df = filtered
            elif name == "val":
                val_df = filtered
            else:
                test_df = filtered
            if len(filtered) != before:
                print(f"[filter] {name}: {before} -> {len(filtered)} relevant rows")

    # Verify zero overlap between train_relabeled and test_gold (same as train_relabeled.py)
    overlap = set(train_df["clean_text"]).intersection(set(gold_df["clean_text"]))
    if overlap:
        print(f"[warn] removing {len(overlap)} overlapping rows from train_relabeled")
        train_df = train_df[~train_df["clean_text"].isin(overlap)].reset_index(drop=True)

    print(
        f"[data] train={len(train_df):,} | val={len(val_df):,} | test={len(test_df):,} | gold={len(gold_df):,}"
    )

    # Preprocess from original_text
    train_texts = [preprocess_indobert(t) for t in train_df["original_text"]]
    val_texts = [preprocess_indobert(t) for t in val_df["original_text"]]
    test_texts = [preprocess_indobert(t) for t in test_df["original_text"]]
    gold_texts = [preprocess_indobert(t) for t in gold_df["original_text"]]

    y_train = [LABEL_TO_ID[l] for l in train_df["llm_label"]]
    y_val = [LABEL_TO_ID[l] for l in val_df["llm_label"]]
    y_test = [LABEL_TO_ID[l] for l in test_df["llm_label"]]
    y_gold = [LABEL_TO_ID[l] for l in gold_df["human_label"]]

    model_name, tokenizer, model = load_pretrained_backbone()
    model.to(device)

    collate_fn = make_collate_fn(tokenizer, MAX_LENGTH)
    train_loader = DataLoader(
        TextClassificationDataset(train_texts, y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        TextClassificationDataset(val_texts, y_val),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=use_amp,
    )
    test_loader = DataLoader(
        TextClassificationDataset(test_texts, y_test),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=use_amp,
    )
    gold_loader = DataLoader(
        TextClassificationDataset(gold_texts, y_gold),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=use_amp,
    )

    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": WEIGHT_DECAY,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=LR)

    steps_per_epoch = int(np.ceil(len(train_loader) / GRAD_ACCUM_STEPS))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    history = []

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss / GRAD_ACCUM_STEPS

            scaler.scale(loss).backward()
            total_loss += float(outputs.loss.item()) * batch["labels"].size(0)

            if step % GRAD_ACCUM_STEPS == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = total_loss / len(y_train)
        val_preds = predict_loader(model, val_loader, device, use_amp)
        val_acc = float(accuracy_score(val_df["llm_label"].tolist(), val_preds))
        val_f1 = float(
            f1_score(val_df["llm_label"].tolist(), val_preds, labels=LABELS, average="macro", zero_division=0)
        )
        ep_sec = time.time() - ep_start
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_accuracy": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
                "duration_sec": round(ep_sec, 1),
            }
        )
        print(
            f"  [indobert] epoch {epoch}/{EPOCHS} | loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} | {ep_sec:.1f}s"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            model.save_pretrained(MODELS_DIR)
            tokenizer.save_pretrained(MODELS_DIR)

    total_train_sec = time.time() - train_start
    print(f"[train] Done in {total_train_sec:.1f}s | best_epoch={best_epoch} | best_val_macro_f1={best_val_f1:.4f}")

    # Reload best checkpoint from disk to verify saved artifact
    best_model = AutoModelForSequenceClassification.from_pretrained(MODELS_DIR).to(device)
    best_tokenizer = AutoTokenizer.from_pretrained(MODELS_DIR)
    best_collate = make_collate_fn(best_tokenizer, MAX_LENGTH)

    val_preds_best = predict_loader(best_model, val_loader, device, use_amp)
    test_preds_best = predict_loader(best_model, test_loader, device, use_amp)
    gold_preds_best = predict_loader(best_model, gold_loader, device, use_amp)

    val_metrics = eval_metrics(val_df["llm_label"].tolist(), val_preds_best)
    test_metrics = eval_metrics(test_df["llm_label"].tolist(), test_preds_best)
    gold_metrics = eval_metrics(gold_df["human_label"].tolist(), gold_preds_best)

    # Full relevant corpus sentiment distribution (9,133 rows)
    full_rel_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    full_texts = [preprocess_indobert(t) for t in full_rel_df["original_text"]]
    full_loader = DataLoader(
        TextClassificationDataset(full_texts),
        batch_size=EVAL_BATCH_SIZE,
        shuffle=False,
        collate_fn=best_collate,
        pin_memory=use_amp,
    )
    full_preds = pd.Series(predict_loader(best_model, full_loader, device, use_amp))
    corpus_dist = pct_breakdown(full_preds)

    # Load existing relabeled_evaluation.json for comparison & chart update
    relabeled_eval = json.loads((REPORTS_DIR / "relabeled_evaluation.json").read_text(encoding="utf-8"))
    plot_before_vs_after_with_indobert(relabeled_eval, gold_metrics)
    plot_indobert_confusion_matrix(
        gold_metrics["confusion_matrix"],
        gold_metrics["accuracy"],
        gold_metrics["macro_f1"],
    )

    out = {
        "model_name": model_name,
        "saved_dir": str(MODELS_DIR),
        "environment": {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": gpu_name,
        },
        "hyperparameters": {
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
            "effective_batch_size": BATCH_SIZE * GRAD_ACCUM_STEPS,
            "fp16": use_amp,
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "warmup_ratio": WARMUP_RATIO,
            "epochs": EPOCHS,
            "seed": SEED,
            "preprocessing": "original_text -> remove URL, @mention -> @USER, collapse whitespace, keep emoji/punctuation/slang",
        },
        "training_duration_sec": round(total_train_sec, 1),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "training_history": history,
        "metrics": {
            "validation_relabeled": val_metrics,
            "test_relabeled": test_metrics,
            "test_gold_human": gold_metrics,
        },
        "corpus_sentiment_distribution_relevant": corpus_dist,
        "benchmark_test_gold_n124": {
            "pseudo_indobert_initial": {"accuracy": 0.4032, "macro_f1": 0.3999},
            "tfidf_logreg_full_neon": relabeled_eval["comparison_gold_human_n124"]["tfidf_logreg_after"],
            "fasttext_bilstm_full_neon": relabeled_eval["comparison_gold_human_n124"]["fasttext_bilstm_after"],
            "indobert_finetuned_full_neon": {
                "accuracy": gold_metrics["accuracy"],
                "macro_f1": gold_metrics["macro_f1"],
            },
        },
    }

    out_path = REPORTS_DIR / "indobert_finetune_evaluation.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}")
    print(
        json.dumps(
            {
                "model_name": model_name,
                "training_duration_sec": out["training_duration_sec"],
                "best_epoch": best_epoch,
                "validation_relabeled": {
                    "acc": val_metrics["accuracy"],
                    "macro_f1": val_metrics["macro_f1"],
                },
                "test_relabeled": {
                    "acc": test_metrics["accuracy"],
                    "macro_f1": test_metrics["macro_f1"],
                },
                "test_gold_human": {
                    "acc": gold_metrics["accuracy"],
                    "macro_f1": gold_metrics["macro_f1"],
                },
                "corpus_sentiment_distribution_relevant": corpus_dist,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
