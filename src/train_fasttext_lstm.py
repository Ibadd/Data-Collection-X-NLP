"""Train and evaluate Phase 6 model: FastText embeddings (subword) + Bidirectional LSTM.

Pipeline:
  1. Train an in-domain subword FastText model on `train_clean.parquet` tokens (keeps emojis & negation).
  2. Build an embedding matrix (initializing OOV tokens via FastText subwords) and train a
     masked mean+max pooled BiLSTM classifier in PyTorch with class-weighted CrossEntropyLoss
     and early stopping on `validation_clean.parquet` Macro-F1.
  3. Evaluate on `validation_clean`, `test_clean` (pseudo-labels), and `test_gold` (human-verified).

Outputs:
  - models/fasttext_id.model
  - models/fasttext_bilstm.pt
  - reports/fasttext_lstm_metrics.json
  - reports/figures/fasttext_lstm_confusion_matrix.png

Usage:
    python src/train_fasttext_lstm.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from gensim.models import FastText
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
FT_MODEL_OUT = Path("models/fasttext_id.model")
LSTM_MODEL_OUT = Path("models/fasttext_bilstm.pt")
METRICS_OUT = Path("reports/fasttext_lstm_metrics.json")
FIG_OUT = Path("reports/figures/fasttext_lstm_confusion_matrix.png")

LABELS = ["negative", "neutral", "positive"]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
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

        # Masked mean & max pooling over non-padding tokens
        mask = (input_ids != 0).unsqueeze(-1)  # (B, T, 1)
        lengths_f = mask.sum(dim=1).clamp(min=1).float()
        mean_pool = (out * mask).sum(dim=1) / lengths_f

        out_masked = out.masked_fill(~mask, -1e9)
        max_pool = out_masked.max(dim=1).values

        pooled = torch.cat([mean_pool, max_pool], dim=1)
        return self.head(pooled)


def build_vocab_and_embeddings(
    train_tokens: list[list[str]], all_eval_tokens: list[list[str]], ft: FastText
) -> tuple[dict[str, int], np.ndarray]:
    # Index 0 = <PAD>, 1 = <UNK>; include all tokens seen across splits so FastText
    # can synthesize subword vectors even for OOV words in validation/test/gold.
    vocab: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
    for sent in train_tokens + all_eval_tokens:
        for tok in sent:
            if tok not in vocab:
                vocab[tok] = len(vocab)

    matrix = np.zeros((len(vocab), EMBED_DIM), dtype=np.float32)
    rng = np.random.default_rng(SEED)
    matrix[1] = rng.normal(0.0, 0.05, size=EMBED_DIM).astype(np.float32)

    oov_synthesized = 0
    for tok, idx in vocab.items():
        if idx < 2:
            continue
        if tok in ft.wv:
            matrix[idx] = ft.wv[tok]
            if tok not in ft.wv.key_to_index:
                oov_synthesized += 1
        else:
            matrix[idx] = matrix[1]

    print(f"[vocab] total tokens: {len(vocab):,} (FastText subword-synthesized OOV: {oov_synthesized:,})")
    return vocab, matrix


def encode_texts(token_lists: list[list[str]], vocab: dict[str, int]) -> list[list[int]]:
    unk = vocab["<UNK>"]
    return [[vocab.get(t, unk) for t in toks[:MAX_LEN]] or [unk] for toks in token_lists]


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds, confs = [], []
    for input_ids, lengths, _ in loader:
        input_ids, lengths = input_ids.to(device), lengths.to(device)
        logits = model(input_ids, lengths)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        preds.extend(pred.cpu().numpy().tolist())
        confs.extend(conf.cpu().numpy().tolist())
    return np.array(preds), np.array(confs)


def evaluate_predictions(y_true_ids: list[int], y_pred_ids: np.ndarray) -> dict:
    y_true = [LABELS[i] for i in y_true_ids]
    y_pred = [LABELS[int(i)] for i in y_pred_ids]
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
    }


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
        ax.imshow(cm_norm, cmap="Purples", vmin=0.0, vmax=1.0)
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

    fig.suptitle("FastText Embeddings + BiLSTM: Confusion Matrix", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_OUT, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    train_df = pd.read_parquet(INTERIM_DIR / "train_clean.parquet")
    val_df = pd.read_parquet(INTERIM_DIR / "validation_clean.parquet")
    test_df = pd.read_parquet(INTERIM_DIR / "test_clean.parquet")
    gold_df = pd.read_parquet(PROCESSED_DIR / "test_gold.parquet")

    train_toks = [tokenize(t) for t in train_df["clean_text"]]
    val_toks = [tokenize(t) for t in val_df["clean_text"]]
    test_toks = [tokenize(t) for t in test_df["clean_text"]]
    gold_toks = [tokenize(t) for t in gold_df["clean_text"]]

    print("[fasttext] training skip-gram subword embeddings on train_clean...")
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
    FT_MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    ft.save(str(FT_MODEL_OUT))

    vocab, emb_matrix = build_vocab_and_embeddings(
        train_toks, val_toks + test_toks + gold_toks, ft
    )

    y_train = [LABEL_TO_ID[l] for l in train_df["sentiment_label"]]
    y_val = [LABEL_TO_ID[l] for l in val_df["sentiment_label"]]
    y_test = [LABEL_TO_ID[l] for l in test_df["sentiment_label"]]
    y_gold = [LABEL_TO_ID[l] for l in gold_df["human_label"]]

    train_loader = DataLoader(
        TweetDataset(encode_texts(train_toks, vocab), y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        TweetDataset(encode_texts(val_toks, vocab), y_val),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        TweetDataset(encode_texts(test_toks, vocab), y_test),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
    )
    gold_loader = DataLoader(
        TweetDataset(encode_texts(gold_toks, vocab), y_gold),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
    )

    # Balanced class weights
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
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)

        avg_loss = total_loss / len(y_train)
        val_preds, _ = predict_loader(model, val_loader, device)
        val_f1 = float(
            f1_score(
                [LABELS[i] for i in y_val],
                [LABELS[int(i)] for i in val_preds],
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        )
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_macro_f1": round(val_f1, 4)})
        print(f"Epoch {epoch:02d} | train_loss={avg_loss:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"[early-stop] stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"model_state_dict": best_state, "vocab": vocab, "labels": LABELS}, LSTM_MODEL_OUT)

    val_preds, _ = predict_loader(model, val_loader, device)
    test_preds, _ = predict_loader(model, test_loader, device)
    gold_preds, gold_confs = predict_loader(model, gold_loader, device)

    val_res = evaluate_predictions(y_val, val_preds)
    test_res = evaluate_predictions(y_test, test_preds)
    gold_res = evaluate_predictions(y_gold, gold_preds)

    gold_err_df = gold_df.copy()
    gold_err_df["pred_label"] = [LABELS[int(i)] for i in gold_preds]
    gold_err_df["pred_confidence"] = np.round(gold_confs, 4)
    errors = (
        gold_err_df[gold_err_df["pred_label"] != gold_err_df["human_label"]]
        .sort_values("pred_confidence", ascending=False)
        [["sample_id", "clean_text", "human_label", "pseudo_label", "pred_label", "pred_confidence"]]
        .head(15)
        .to_dict(orient="records")
    )

    plot_confusion_matrices(
        cm_test=test_res["confusion_matrix"],
        cm_gold=gold_res["confusion_matrix"],
        n_test=test_res["rows"],
        n_gold=gold_res["rows"],
    )

    summary = {
        "model": "FastText (skip-gram 128d, subword 3-6) + BiLSTM (masked mean+max pool)",
        "device": str(device),
        "train_rows": int(len(train_df)),
        "vocab_size": int(len(vocab)),
        "best_epoch": best_epoch,
        "best_val_macro_f1": round(best_val_f1, 4),
        "training_history": history,
        "labels_order": LABELS,
        "metrics": {
            "validation_pseudo": val_res,
            "test_pseudo": test_res,
            "test_gold_human": gold_res,
        },
        "gold_high_confidence_errors": errors,
        "artifacts": {
            "fasttext_path": str(FT_MODEL_OUT).replace("\\", "/"),
            "lstm_path": str(LSTM_MODEL_OUT).replace("\\", "/"),
            "figure_path": str(FIG_OUT).replace("\\", "/"),
        },
    }

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    compact = {
        "best_epoch": best_epoch,
        "validation_pseudo": {k: val_res[k] for k in ("rows", "accuracy", "macro_f1", "weighted_f1")},
        "test_pseudo": {k: test_res[k] for k in ("rows", "accuracy", "macro_f1", "weighted_f1")},
        "test_gold_human": {k: gold_res[k] for k in ("rows", "accuracy", "macro_f1", "weighted_f1")},
    }
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
