"""Clean and normalize Indonesian X sentiment dataset from raw parquet splits.

Design goals (see README.md):
- Start from `original_text` so cleaning is transparent and reproducible.
- Anonymize/remove `@mention` and strip URLs for privacy and generalization.
- Preserve sentiment signals: negation words (normalized consistently) and emojis.
- Expand Indonesian reduplication markers (e.g. `orang²` -> `orang-orang`) and CamelCase hashtags.
- Remove empty texts, in-split duplicates, and cross-split leakage (`train` -> `validation`/`test`).

Usage:
    python src/clean_data.py
"""

from __future__ import annotations

import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim")
REPORT_PATH = Path("reports/cleaning_summary.json")

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[A-Za-z0-9_]+")
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
REDUPLICATION_RE = re.compile(r"\b([A-Za-z]+)²\b")
ELONGATION_RE = re.compile(r"([a-z])\1{2,}")
WHITESPACE_RE = re.compile(r"\s+")

EMOJI_PATTERN = (
    r"["
    r"\U0001F300-\U0001F5FF"
    r"\U0001F600-\U0001F64F"
    r"\U0001F680-\U0001F6FF"
    r"\U0001F900-\U0001F9FF"
    r"\U0001FA70-\U0001FAFF"
    r"\u2600-\u26FF"
    r"\u2700-\u27BF"
    r"]"
)
EMOJI_RE = re.compile(f"({EMOJI_PATTERN})", flags=re.UNICODE)
ALLOWED_CHARS_RE = re.compile(
    rf"[^a-z0-9\s\-\?\!{EMOJI_PATTERN[1:-1]}]",
    flags=re.UNICODE,
)

# Explicit, conservative Indonesian slang & negation normalization map.
# Negation words are normalized to canonical forms so models capture polarity shifts.
SLANG_MAP = {
    # Negation
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "ngga": "tidak",
    "nggak": "tidak",
    "ndak": "tidak",
    "tdk": "tidak",
    "tdak": "tidak",
    "tak": "tidak",
    "gaada": "tidak ada",
    "gakada": "tidak ada",
    "gatau": "tidak tahu",
    "gaktau": "tidak tahu",
    "gabisa": "tidak bisa",
    "gakbisa": "tidak bisa",
    "gamau": "tidak mau",
    "gakmau": "tidak mau",
    "bkn": "bukan",
    "jgn": "jangan",
    # Common abbreviations
    "yg": "yang",
    "dg": "dengan",
    "dgn": "dengan",
    "dr": "dari",
    "drpd": "daripada",
    "tp": "tapi",
    "tpi": "tapi",
    "utk": "untuk",
    "untk": "untuk",
    "udh": "sudah",
    "udah": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "bgt": "banget",
    "bgtt": "banget",
    "beut": "banget",
    "gmn": "gimana",
    "gmna": "gimana",
    "jg": "juga",
    "jga": "juga",
    "jd": "jadi",
    "jdi": "jadi",
    "krn": "karena",
    "karna": "karena",
    "klo": "kalau",
    "klu": "kalau",
    "kl": "kalau",
    "sm": "sama",
    "sma": "sama",
    "bs": "bisa",
    "bsa": "bisa",
    "aj": "saja",
    "aja": "saja",
    "lg": "lagi",
    "lgi": "lagi",
    "skrg": "sekarang",
    "emg": "memang",
    "emang": "memang",
    "org": "orang",
    "bnyk": "banyak",
    "dlm": "dalam",
    "pd": "pada",
    "pda": "pada",
    "sy": "saya",
    "gw": "saya",
    "gua": "saya",
    "gue": "saya",
    "lu": "kamu",
    "lo": "kamu",
    "km": "kamu",
    "bner": "benar",
    "bnr": "benar",
    "gt": "gitu",
    "gtu": "gitu",
    "trs": "terus",
    "dpt": "dapat",
    "biar": "agar",
    "pke": "pakai",
    "pake": "pakai",
    "smua": "semua",
    "msh": "masih",
    "kyk": "kayak",
    "bknnya": "bukannya",
    "ny": "nya",
}


def _expand_hashtag(match: re.Match[str]) -> str:
    tag = match.group(1).replace("_", " ")
    return CAMEL_SPLIT_RE.sub(" ", tag)


def clean_tweet(text: str) -> str:
    if not isinstance(text, str):
        return ""

    # 1. Decode HTML entities (&amp; -> &, etc.)
    text = html.unescape(text)

    # 2. Expand Indonesian superscript-2 reduplication before NFKC turns ² into 2
    text = REDUPLICATION_RE.sub(r"\1-\1", text)

    # 3. Normalize Unicode compatibility forms (curly quotes, fullwidth chars, etc.)
    text = unicodedata.normalize("NFKC", text)

    # 4. Strip URLs and @mentions (privacy + avoid handle memorization)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)

    # 5. Keep hashtag words (split CamelCase / underscores)
    text = HASHTAG_RE.sub(_expand_hashtag, text)

    # 6. Pad emojis so tokenizers treat them as standalone sentiment tokens
    text = EMOJI_RE.sub(r" \1 ", text)

    # 7. Lowercase & filter unwanted punctuation while keeping ?, !, -, and emojis
    text = text.lower()
    text = ALLOWED_CHARS_RE.sub(" ", text)

    # 8. Pad ? and ! so punctuation doesn't glue to words (e.g. "solusi?" -> "solusi ?")
    text = re.sub(r"([?!])", r" \1 ", text)
    # Collapse repeated ? or ! to single token
    text = re.sub(r"([?!])(?:\s*\1)+", r"\1", text)

    # 9. Normalize elongated letters (>2 -> 2) and map slang/negation tokens
    tokens = []
    for tok in WHITESPACE_RE.split(text.strip()):
        if not tok or tok == "-":
            continue
        tok = tok.strip("-")
        if not tok:
            continue
        if not EMOJI_RE.fullmatch(tok):
            tok = ELONGATION_RE.sub(r"\1\1", tok)
            tok = SLANG_MAP.get(tok, tok)
        tokens.append(tok)

    return WHITESPACE_RE.sub(" ", " ".join(tokens)).strip()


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


def process_splits() -> dict:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw_frames = {
        split: normalize_schema(pd.read_parquet(RAW_DIR / f"{split}.parquet"))
        for split in ("train", "validation", "test")
    }

    report: dict = {"splits": {}, "samples": []}
    seen_train_texts: set[str] = set()

    for split in ("train", "validation", "test"):
        df = raw_frames[split].copy()
        rows_before = len(df)

        df["clean_text"] = df["original_text"].fillna("").astype(str).map(clean_tweet)
        df["word_count_clean"] = df["clean_text"].str.split().str.len()

        empty_mask = df["clean_text"].str.strip() == ""
        dropped_empty = int(empty_mask.sum())
        df = df[~empty_mask].copy()

        dup_mask = df["clean_text"].duplicated(keep="first")
        dropped_in_split_dup = int(dup_mask.sum())
        df = df[~dup_mask].copy()

        dropped_leakage = 0
        if split == "train":
            seen_train_texts = set(df["clean_text"])
        else:
            leak_mask = df["clean_text"].isin(seen_train_texts)
            dropped_leakage = int(leak_mask.sum())
            df = df[~leak_mask].copy()

        # Keep relevant columns in a clean order
        keep_cols = [
            "original_text",
            "clean_text",
            "sentiment",
            "sentiment_label",
            "word_count_clean",
        ]
        df = df[keep_cols].reset_index(drop=True)

        out_path = INTERIM_DIR / f"{split}_clean.parquet"
        df.to_parquet(out_path, index=False)

        report["splits"][split] = {
            "rows_before": int(rows_before),
            "dropped_empty": dropped_empty,
            "dropped_in_split_duplicate": dropped_in_split_dup,
            "dropped_cross_split_leakage": dropped_leakage,
            "rows_after": int(len(df)),
            "label_distribution_after": {
                str(k): int(v) for k, v in df["sentiment_label"].value_counts().items()
            },
            "output_file": str(out_path).replace("\\", "/"),
        }

        if split == "train":
            sample_rows = df.head(8)[["original_text", "clean_text", "sentiment_label"]]
            report["samples"] = sample_rows.to_dict(orient="records")

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["splits"], indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    process_splits()
