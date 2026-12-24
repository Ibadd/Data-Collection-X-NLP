"""Retrain Phase 5 & Phase 6 models on clean LLM-assisted relabeled data (Jalur 2).

Compares Before (IndoBERT pseudo-labels) vs After (calibrated relabeled data) on the exact
same human-verified `data/processed/test_gold.parquet` benchmark, then computes the final
public sentiment distribution across the full relevant X corpus.

Outputs:
  - models/relabeled_tfidf_logreg.joblib
  - models/relabeled_fasttext_id.model
  - models/relabeled_fasttext_bilstm.pt
  - reports/relabeled_evaluation.json
  - reports/figures/before_vs_after_relabeling.png
  - reports/figures/final_sentiment_distribution.png

Usage:
    python src/train_relabeled.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import FastText
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = Path("models")

LABELS = ["negative", "neutral", "positive"]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]

SEED = 42
MAX_LEN = 80
EMBED_DIM = 128
HIDDEN_DIM = 64
BATCH_SIZE = 64
MAX_EPOCHS = 15
PATIENCE = 4
LR = 1.5e-3


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> list[str]:
    return str(text).split()


class TweetDataset(Dataset):
    def __init__(self, sequences: list[list[int]], labels: list[int]) -> None:
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        return self.sequences[idx], self.labels[idx]


def collate_batch(batch: list[tuple[list[int], int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, labels = zip(*batch)
    lengths = [min(max(len(s), 1), MAX_LEN) for s in seqs]
    max_len = max(lengths)
    padded = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        trunc = s[:max_len]
        if trunc:
            padded[i, : len(trunc)] = trunc
    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


class FastTextBiLSTM(nn.Module):
    def __init__(self, embedding_matrix: np.ndarray, hidden_dim: int = HIDDEN_DIM, dropout: float = 0.35) -> None:
        super().__init__()
        num_embeddings, embed_dim = embedding_matrix.shape
        self.embedding = nn.Embedding(num_embeddings, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
        self.embed_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(LABELS)),
        )

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embed_drop(self.embedding(input_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=input_ids.size(1)
        )
        mask = (input_ids != 0).unsqueeze(-1)
        lengths_f = mask.sum(dim=1).clamp(min=1).float()
        mean_pool = (out * mask).sum(dim=1) / lengths_f
        max_pool = out.masked_fill(~mask, -1e9).max(dim=1).values
        return self.head(torch.cat([mean_pool, max_pool], dim=1))


def eval_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    return {
        "rows": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def train_tfidf_logreg(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    gold_df: pd.DataFrame,
) -> tuple[Pipeline, dict]:
    best_model = None
    best_c = None
    best_val_f1 = -1.0
    tuning = []

    for c_val in C_GRID:
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        max_features=30000,
                        sublinear_tf=True,
                        token_pattern=r"(?u)\S+",
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=SEED,
                    ),
                ),
            ]
        )
        pipe.fit(train_df["clean_text"], train_df["llm_label"])
        val_pred = pipe.predict(val_df["clean_text"])
        val_f1 = float(f1_score(val_df["llm_label"], val_pred, labels=LABELS, average="macro", zero_division=0))
        tuning.append({"C": c_val, "val_macro_f1": round(val_f1, 4)})
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_c = c_val
            best_model = pipe

    assert best_model is not None
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / "relabeled_tfidf_logreg.joblib")

    res = {
        "model": "TF-IDF (1-2 gram, emoji-aware) + LogisticRegression",
        "best_C": best_c,
        "vocab_size": int(len(best_model.named_steps["tfidf"].vocabulary_)),
        "tuning_validation_macro_f1": tuning,
        "metrics": {
            "validation_relabeled": eval_metrics(val_df["llm_label"].tolist(), best_model.predict(val_df["clean_text"]).tolist()),
            "test_relabeled": eval_metrics(test_df["llm_label"].tolist(), best_model.predict(test_df["clean_text"]).tolist()),
            "test_gold_human": eval_metrics(gold_df["human_label"].tolist(), best_model.predict(gold_df["clean_text"]).tolist()),
        },
    }
    return best_model, res


def encode_texts(token_lists: list[list[str]], vocab: dict[str, int]) -> list[list[int]]:
    unk = vocab["<UNK>"]
    return [[vocab.get(t, unk) for t in toks[:MAX_LEN]] or [unk] for toks in token_lists]


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> list[str]:
    model.eval()
    preds = []
    for input_ids, lengths, _ in loader:
        logits = model(input_ids.to(device), lengths.to(device))
        pred = logits.argmax(dim=1).cpu().numpy().tolist()
        preds.extend([LABELS[i] for i in pred])
    return preds


def train_fasttext_bilstm(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    gold_df: pd.DataFrame,
) -> tuple[FastTextBiLSTM, dict[str, int], dict]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_toks = [tokenize(t) for t in train_df["clean_text"]]
    val_toks = [tokenize(t) for t in val_df["clean_text"]]
    test_toks = [tokenize(t) for t in test_df["clean_text"]]
    gold_toks = [tokenize(t) for t in gold_df["clean_text"]]

    ft = FastText(
        sentences=train_toks,
        vector_size=EMBED_DIM,
        window=5,
        min_count=2,
        sg=1,
        min_n=3,
        max_n=6,
        epochs=15,
        workers=4,
        seed=SEED,
    )
    ft.save(str(MODELS_DIR / "relabeled_fasttext_id.model"))

    vocab: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for sent in train_toks + val_toks + test_toks + gold_toks:
        for tok in sent:
            if tok not in vocab:
                vocab[tok] = len(vocab)

    emb_matrix = np.zeros((len(vocab), EMBED_DIM), dtype=np.float32)
    rng = np.random.default_rng(SEED)
    emb_matrix[1] = rng.normal(0.0, 0.05, size=EMBED_DIM).astype(np.float32)
    for tok, idx in vocab.items():
        if idx >= 2:
            emb_matrix[idx] = ft.wv[tok] if tok in ft.wv else emb_matrix[1]

    y_train = [LABEL_TO_ID[l] for l in train_df["llm_label"]]
    y_val = [LABEL_TO_ID[l] for l in val_df["llm_label"]]
    y_test = [LABEL_TO_ID[l] for l in test_df["llm_label"]]
    y_gold = [LABEL_TO_ID[l] for l in gold_df["human_label"]]

    train_loader = DataLoader(TweetDataset(encode_texts(train_toks, vocab), y_train), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(TweetDataset(encode_texts(val_toks, vocab), y_val), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(TweetDataset(encode_texts(test_toks, vocab), y_test), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)
    gold_loader = DataLoader(TweetDataset(encode_texts(gold_toks, vocab), y_gold), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)

    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float32)
    weights = counts.sum() / (len(LABELS) * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    model = FastTextBiLSTM(emb_matrix, hidden_dim=HIDDEN_DIM, dropout=0.35).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0
    wait = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for input_ids, lengths, labels in train_loader:
            input_ids, lengths, labels = input_ids.to(device), lengths.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(input_ids, lengths), labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)

        avg_loss = total_loss / len(y_train)
        val_pred = predict_loader(model, val_loader, device)
        val_f1 = float(f1_score(val_df["llm_label"].tolist(), val_pred, labels=LABELS, average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_macro_f1": round(val_f1, 4)})
        print(f"  [bilstm] epoch {epoch:02d} | loss={avg_loss:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"model_state_dict": best_state, "vocab": vocab, "labels": LABELS}, MODELS_DIR / "relabeled_fasttext_bilstm.pt")

    res = {
        "model": "FastText (128d subword) + BiLSTM",
        "best_epoch": best_epoch,
        "vocab_size": int(len(vocab)),
        "training_history": history,
        "metrics": {
            "validation_relabeled": eval_metrics(val_df["llm_label"].tolist(), predict_loader(model, val_loader, device)),
            "test_relabeled": eval_metrics(test_df["llm_label"].tolist(), predict_loader(model, test_loader, device)),
            "test_gold_human": eval_metrics(gold_df["human_label"].tolist(), predict_loader(model, gold_loader, device)),
        },
    }
    return model, vocab, res


def pct_breakdown(series: pd.Series) -> dict:
    total = int(len(series))
    counts = series.value_counts().to_dict()
    return {
        "total": total,
        "counts": {lbl: int(counts.get(lbl, 0)) for lbl in LABELS},
        "percentages": {lbl: round(int(counts.get(lbl, 0)) / max(total, 1) * 100, 2) for lbl in LABELS},
    }


def plot_before_vs_after(before_base: dict, before_lstm: dict, after_base: dict, after_lstm: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    models = ["TF-IDF + LogReg", "FastText + BiLSTM"]
    x = np.arange(len(models))
    w = 0.34

    for ax, metric_key, title in [
        (axes[0], "accuracy", "Accuracy pada Gold Test Set (Human, n=124)"),
        (axes[1], "macro_f1", "Macro-F1 pada Gold Test Set (Human, n=124)"),
    ]:
        before_vals = [
            before_base["metrics"]["test_gold_human"][metric_key] * 100,
            before_lstm["metrics"]["test_gold_human"][metric_key] * 100,
        ]
        after_vals = [
            after_base["metrics"]["test_gold_human"][metric_key] * 100,
            after_lstm["metrics"]["test_gold_human"][metric_key] * 100,
        ]
        b1 = ax.bar(x - w / 2, before_vals, width=w, label="Sebelum (Pseudo-label IndoBERT)", color="#94A3B8")
        b2 = ax.bar(x + w / 2, after_vals, width=w, label="Sesudah (Relabeled Bersih)", color="#2563EB")
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=10)
        ax.set_ylim(0, 100)
        ax.set_ylabel("Skor (%)", fontsize=10)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("Dampak Pembersihan Label Data Latih (Data-Centric AI): Sebelum vs Sesudah", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "before_vs_after_relabeling.png", bbox_inches="tight")
    plt.close(fig)


def plot_final_sentiment(pseudo_dist: dict, llm_dist: dict, model_dist: dict, best_model_name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)

    categories = ["Negatif", "Netral", "Positif"]
    x = np.arange(len(categories))
    w = 0.25

    v_pseudo = [pseudo_dist["percentages"][k] for k in LABELS]
    v_llm = [llm_dist["percentages"][k] for k in LABELS]
    v_model = [model_dist["percentages"][k] for k in LABELS]

    b1 = ax.bar(x - w, v_pseudo, width=w, label=f"Pseudo-label Awal (bising, n={pseudo_dist['total']:,})", color="#CBD5E1")
    b2 = ax.bar(x, v_llm, width=w, label=f"Relabeling Terkalibrasi (n={llm_dist['total']:,} relevan)", color="#1D4ED8")
    b3 = ax.bar(x + w, v_model, width=w, label=f"Prediksi {best_model_name} (n={model_dist['total']:,} relevan)", color="#0EA5E9")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("Distribusi Sentimen Publik X terhadap Presiden Prabowo (Korpus Bersih Relevan)", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax.set_ylim(0, max(v_pseudo + v_llm + v_model) + 12)
    ax.set_ylabel("Proporsi (%)", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9, loc="upper right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "final_sentiment_distribution.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    train_df = pd.read_parquet(PROCESSED_DIR / "train_relabeled.parquet")
    val_df = pd.read_parquet(PROCESSED_DIR / "validation_relabeled.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test_relabeled.parquet")
    gold_df = pd.read_parquet(PROCESSED_DIR / "test_gold.parquet")

    # Verify zero overlap between train_relabeled and test_gold
    overlap = set(train_df["clean_text"]).intersection(set(gold_df["clean_text"]))
    if overlap:
        print(f"[warn] removing {len(overlap)} overlapping rows from train_relabeled to keep test_gold strictly leak-free")
        train_df = train_df[~train_df["clean_text"].isin(overlap)].reset_index(drop=True)

    print(f"[data] train={len(train_df):,} | val={len(val_df):,} | test={len(test_df):,} | gold={len(gold_df):,}")

    print("[1/2] Training TF-IDF + Logistic Regression on relabeled data...")
    tfidf_model, tfidf_res = train_tfidf_logreg(train_df, val_df, test_df, gold_df)

    print("[2/2] Training FastText + BiLSTM on relabeled data...")
    bilstm_model, bilstm_vocab, bilstm_res = train_fasttext_bilstm(train_df, val_df, test_df, gold_df)

    # Compare before vs after
    before_base = json.loads((REPORTS_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
    before_lstm = json.loads((REPORTS_DIR / "fasttext_lstm_metrics.json").read_text(encoding="utf-8"))
    plot_before_vs_after(before_base, before_lstm, tfidf_res, bilstm_res)

    # Pick best retrained model on test_gold Macro-F1
    tfidf_gold_f1 = tfidf_res["metrics"]["test_gold_human"]["macro_f1"]
    bilstm_gold_f1 = bilstm_res["metrics"]["test_gold_human"]["macro_f1"]
    full_rel_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    if tfidf_gold_f1 >= bilstm_gold_f1:
        best_name = "TF-IDF + LogReg (Relabeled)"
        full_preds = pd.Series(tfidf_model.predict(full_rel_df["clean_text"]))
    else:
        best_name = "FastText + BiLSTM (Relabeled)"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        toks = [tokenize(t) for t in full_rel_df["clean_text"]]
        loader = DataLoader(
            TweetDataset(encode_texts(toks, bilstm_vocab), [0] * len(toks)),
            batch_size=BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_batch,
        )
        full_preds = pd.Series(predict_loader(bilstm_model, loader, device))

    # Full corpus distributions
    all_raw_rel = pd.concat(
        [
            pd.read_parquet(PROCESSED_DIR / "train_relabeled_all.parquet"),
            pd.read_parquet(PROCESSED_DIR / "validation_relabeled_all.parquet"),
            pd.read_parquet(PROCESSED_DIR / "test_relabeled_all.parquet"),
        ],
        ignore_index=True,
    )
    pseudo_dist = pct_breakdown(all_raw_rel["sentiment_label"])
    llm_dist = pct_breakdown(full_rel_df["llm_label"])
    model_dist = pct_breakdown(full_preds)

    plot_final_sentiment(pseudo_dist, llm_dist, model_dist, best_name)

    out = {
        "train_rows_relevant": int(len(train_df)),
        "validation_rows_relevant": int(len(val_df)),
        "test_rows_relevant": int(len(test_df)),
        "total_clean_rows": int(len(all_raw_rel)),
        "total_relevant_rows": int(len(full_rel_df)),
        "total_off_topic_rows": int(len(all_raw_rel) - len(full_rel_df)),
        "off_topic_pct": round((len(all_raw_rel) - len(full_rel_df)) / max(len(all_raw_rel), 1) * 100, 2),
        "best_retrained_model": best_name,
        "comparison_gold_human_n124": {
            "tfidf_logreg_before": {
                "accuracy": before_base["metrics"]["test_gold_human"]["accuracy"],
                "macro_f1": before_base["metrics"]["test_gold_human"]["macro_f1"],
            },
            "tfidf_logreg_after": {
                "accuracy": tfidf_res["metrics"]["test_gold_human"]["accuracy"],
                "macro_f1": tfidf_res["metrics"]["test_gold_human"]["macro_f1"],
            },
            "fasttext_bilstm_before": {
                "accuracy": before_lstm["metrics"]["test_gold_human"]["accuracy"],
                "macro_f1": before_lstm["metrics"]["test_gold_human"]["macro_f1"],
            },
            "fasttext_bilstm_after": {
                "accuracy": bilstm_res["metrics"]["test_gold_human"]["accuracy"],
                "macro_f1": bilstm_res["metrics"]["test_gold_human"]["macro_f1"],
            },
        },
        "retrained_models": {
            "tfidf_logreg": tfidf_res,
            "fasttext_bilstm": bilstm_res,
        },
        "corpus_sentiment_distribution": {
            "pseudo_label_initial_all_clean": pseudo_dist,
            "calibrated_llm_relabel_relevant": llm_dist,
            "best_retrained_model_relevant": model_dist,
        },
    }

    out_path = REPORTS_DIR / "relabeled_evaluation.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "best_retrained_model": best_name,
        "comparison_gold_human_n124": out["comparison_gold_human_n124"],
        "off_topic_pct": out["off_topic_pct"],
        "calibrated_llm_relabel_relevant": llm_dist,
        "best_retrained_model_relevant": model_dist,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
