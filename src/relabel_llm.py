"""LLM-assisted relabeling pipeline calibrated against human-verified `test_gold.parquet`.

Follows the exact operational rules in `docs/ANNOTATION_GUIDELINES.md` using Gemini
structured JSON output, with checkpoint/resume support and exponential backoff.

Modes:
  1. Calibrate on `data/processed/test_gold.parquet` (124 human-verified rows):
       python src/relabel_llm.py --calibrate --models gemini-2.5-flash-lite gemini-2.5-flash
  2. Relabel splits (`train`, `validation`, `test`) with checkpointing:
       python src/relabel_llm.py --relabel --model gemini-2.5-flash --splits train validation test

API key is read from `GEMINI_API_KEY` environment variable (or `--key-file`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
REPORTS_DIR = Path("reports")
CHECKPOINT_DIR = Path("data/interim/relabel_checkpoints")

LABELS = ["negative", "neutral", "positive"]

SYSTEM_INSTRUCTION = """Kamu adalah anotator NLP bahasa Indonesia yang ketat mengikuti pedoman target-based sentiment analysis terhadap Presiden Indonesia (Prabowo Subianto) dan pemerintahannya pada teks X (Twitter).

Aturan pelabelan WAJIB:
1. Target sentimen adalah sikap penulis terhadap Presiden Prabowo Subianto dan/atau pemerintahannya.
2. Kelas `label`:
   - "positive": dukungan, pujian, apresiasi, kepuasan, optimisme, atau pembelaan EKSPLISIT terhadap Presiden/kebijakan/pemerintahan.
   - "negative": kritik, ketidakpuasan, kekecewaan, kemarahan, keraguan tajam, makian, atau sindiran/sarkasme terhadap Presiden/kebijakan/pemerintahan.
   - "neutral": berita faktual / laporan media tanpa opini penulis (MESKIPUN memuat kata negatif seperti korupsi/geram/demo), pertanyaan murni tanpa nada menyerang, pernyataan seimbang, atau "pembelaan implisit" (hanya menyerang pihak lain/kabinet lama tanpa memuji/membela Prabowo secara eksplisit).
3. Sarkasme dan ironi: ikuti makna sebenarnya (misalnya pujian/emoji tertawa/senyum yang menyindir kinerja pemerintah -> "negative").
4. Relevansi `is_relevant`:
   - 1 jika tweet membahas Presiden Prabowo, kabinet, kebijakan, atau pemerintahan Indonesia.
   - 0 jika off-topic (misalnya musik, idol, bola, gosip, atau sekadar memakai kata "presiden" sebagai kiasan). Jika is_relevant = 0, wajib isi label = "neutral".

Kembalikan array JSON berisi satu objek per item input dengan field persis: `id` (int), `label` ("positive"|"negative"|"neutral"), `is_relevant` (0|1). Jangan lewatkan satu pun ID."""

RESPONSE_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "id": {"type": "INTEGER"},
            "label": {"type": "STRING", "enum": ["positive", "negative", "neutral"]},
            "is_relevant": {"type": "INTEGER"},
        },
        "required": ["id", "label", "is_relevant"],
    },
}


def load_api_key(key_file: str | None) -> str:
    if key_file:
        return Path(key_file).read_text(encoding="utf-8").strip()
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set and --key-file not provided.")
    return key


def call_gemini_batch(
    items: list[dict],
    model: str,
    api_key: str,
    max_retries: int = 5,
) -> dict[int, dict]:
    """Send a batch of {id, text} items to Gemini and return {id: {label, is_relevant}}."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    prompt_lines = ["Klasifikasikan setiap tweet berikut sesuai pedoman:\n"]
    for item in items:
        text_clean = str(item["text"]).replace("\n", " ").strip()
        prompt_lines.append(f"[{item['id']}] {text_clean}")
    user_prompt = "\n".join(prompt_lines)

    gen_config: dict = {
        "temperature": 0.0,
        "responseMimeType": "application/json",
        "responseSchema": RESPONSE_SCHEMA,
    }
    # Minimize thinking latency on Gemini 2.5 / 3.x models
    if "3." in model or "3-" in model:
        gen_config["thinkingConfig"] = {"thinkingLevel": "minimal"}
    elif "2.5" in model:
        gen_config["thinkingConfig"] = {"thinkingBudget": 0}

    payload = {
        "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_config,
    }
    body = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            candidates = raw.get("candidates", [])
            if not candidates:
                raise ValueError(f"Empty candidates in response: {raw}")
            text_out = candidates[0]["content"]["parts"][0]["text"]
            parsed = json.loads(text_out)
            out: dict[int, dict] = {}
            for row in parsed:
                rid = int(row["id"])
                rel = 1 if int(row.get("is_relevant", 1)) != 0 else 0
                lbl = str(row.get("label", "neutral")).strip().lower()
                if lbl not in LABELS:
                    lbl = "neutral"
                if rel == 0:
                    lbl = "neutral"
                out[rid] = {"label": lbl, "is_relevant": rel}
            return out
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            sleep_s = min(2 ** attempt, 30)
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                sleep_s = min(5 * attempt, 45)
            time.sleep(sleep_s)

    raise RuntimeError(f"Gemini batch failed after {max_retries} retries: {last_err}")


def run_calibration(models: list[str], api_key: str, batch_size: int = 40) -> None:
    gold_df = pd.read_parquet(PROCESSED_DIR / "test_gold.parquet").reset_index(drop=True)
    text_col = "original_text" if "original_text" in gold_df.columns else "clean_text"
    items = [{"id": i, "text": str(gold_df.loc[i, text_col])} for i in range(len(gold_df))]
    y_true = gold_df["human_label"].tolist()

    results = {}
    for model in models:
        t0 = time.time()
        preds_map: dict[int, dict] = {}
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            res = call_gemini_batch(batch, model=model, api_key=api_key)
            preds_map.update(res)
        elapsed = round(time.time() - t0, 2)

        y_pred = [preds_map.get(i, {"label": "neutral"})["label"] for i in range(len(gold_df))]
        missing = sum(1 for i in range(len(gold_df)) if i not in preds_map)
        acc = float(accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0))
        kappa = float(cohen_kappa_score(y_true, y_pred, labels=LABELS))
        cm = confusion_matrix(y_true, y_pred, labels=LABELS).tolist()
        off_topic_flagged = sum(1 for i in range(len(gold_df)) if preds_map.get(i, {}).get("is_relevant", 1) == 0)

        results[model] = {
            "rows": len(gold_df),
            "missing_ids": missing,
            "accuracy": round(acc, 4),
            "macro_f1": round(macro_f1, 4),
            "cohen_kappa": round(kappa, 4),
            "off_topic_flagged_on_relevant_gold": off_topic_flagged,
            "elapsed_seconds": elapsed,
            "confusion_matrix_human_rows_vs_llm_cols": cm,
        }
        print(
            f"[calibrate] {model:25s} | acc={acc:.4f} | macro_f1={macro_f1:.4f} | "
            f"kappa={kappa:.4f} | off_topic={off_topic_flagged} | {elapsed}s"
        )

    out_path = REPORTS_DIR / "relabel_calibration.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"labels_order": LABELS, "models": results}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[saved] {out_path}")


def relabel_split(
    split: str,
    model: str,
    api_key: str,
    batch_size: int = 50,
    workers: int = 4,
) -> dict:
    in_path = INTERIM_DIR / f"{split}_clean.parquet"
    df = pd.read_parquet(in_path).reset_index(drop=True)
    text_col = "original_text" if "original_text" in df.columns else "clean_text"

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINT_DIR / f"{split}_{model.replace('/', '_')}.jsonl"

    done: dict[int, dict] = {}
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[int(rec["id"])] = {"label": rec["label"], "is_relevant": int(rec["is_relevant"])}

    pending_ids = [i for i in range(len(df)) if i not in done]
    print(f"[{split}] total={len(df):,} | cached={len(done):,} | pending={len(pending_ids):,}")

    if pending_ids:
        batches = [
            [{"id": idx, "text": str(df.loc[idx, text_col])} for idx in pending_ids[s : s + batch_size]]
            for s in range(0, len(pending_ids), batch_size)
        ]
        lock = threading.Lock()
        completed_rows = len(done)
        t0 = time.time()

        def process_batch(batch: list[dict]) -> dict[int, dict]:
            res = call_gemini_batch(batch, model=model, api_key=api_key)
            # Retry any missing IDs individually in one mini-batch if model skipped any
            missing = [item for item in batch if item["id"] not in res]
            if missing:
                retry_res = call_gemini_batch(missing, model=model, api_key=api_key)
                res.update(retry_res)
            return res

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(process_batch, b) for b in batches]
            for fut_idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                batch_res = fut.result()
                with lock:
                    with ckpt_path.open("a", encoding="utf-8") as f:
                        for rid, val in batch_res.items():
                            done[rid] = val
                            f.write(json.dumps({"id": rid, **val}, ensure_ascii=False) + "\n")
                    completed_rows = len(done)
                    if fut_idx % 10 == 0 or fut_idx == len(batches):
                        elapsed = time.time() - t0
                        print(f"  [{split}] batch {fut_idx}/{len(batches)} | done={completed_rows:,}/{len(df):,} | {elapsed:.1f}s")

    # Attach labels to dataframe
    llm_labels = []
    llm_relevant = []
    missing_final = 0
    for i in range(len(df)):
        val = done.get(i)
        if val is None:
            missing_final += 1
            llm_labels.append("neutral")
            llm_relevant.append(1)
        else:
            llm_labels.append(val["label"])
            llm_relevant.append(val["is_relevant"])

    df["llm_label"] = llm_labels
    df["llm_is_relevant"] = llm_relevant

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_all = PROCESSED_DIR / f"{split}_relabeled_all.parquet"
    out_rel = PROCESSED_DIR / f"{split}_relabeled.parquet"
    df.to_parquet(out_all, index=False)

    rel_df = df[df["llm_is_relevant"] == 1].reset_index(drop=True)
    rel_df.to_parquet(out_rel, index=False)

    # Compare against original IndoBERT pseudo-label on relevant rows
    changed = int((rel_df["llm_label"] != rel_df["sentiment_label"]).sum())
    dist = rel_df["llm_label"].value_counts().to_dict()
    return {
        "rows_total": int(len(df)),
        "rows_relevant": int(len(rel_df)),
        "rows_off_topic": int(len(df) - len(rel_df)),
        "off_topic_pct": round((len(df) - len(rel_df)) / max(len(df), 1) * 100, 2),
        "missing_fallback_rows": missing_final,
        "labels_changed_vs_pseudo": changed,
        "labels_changed_pct": round(changed / max(len(rel_df), 1) * 100, 2),
        "llm_label_distribution": {k: int(dist.get(k, 0)) for k in LABELS},
        "output_relevant": str(out_rel).replace("\\", "/"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate and run LLM-assisted relabeling.")
    parser.add_argument("--calibrate", action="store_true", help="Evaluate candidate models on test_gold.parquet")
    parser.add_argument("--relabel", action="store_true", help="Relabel splits and save to data/processed/")
    parser.add_argument("--models", nargs="+", default=["gemini-3.1-flash-lite"])
    parser.add_argument("--model", default="gemini-3.1-flash-lite")
    parser.add_argument("--splits", nargs="+", default=["train", "validation", "test"])
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--key-file", default=None)
    args = parser.parse_args()

    api_key = load_api_key(args.key_file)

    if args.calibrate:
        run_calibration(args.models, api_key=api_key, batch_size=min(args.batch_size, 45))

    if args.relabel:
        summary = {"model": args.model, "splits": {}}
        for split in args.splits:
            summary["splits"][split] = relabel_split(
                split=split,
                model=args.model,
                api_key=api_key,
                batch_size=args.batch_size,
                workers=args.workers,
            )
        out_path = REPORTS_DIR / "relabeling_summary.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
