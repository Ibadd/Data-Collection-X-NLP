"""
Build lightweight, anonymized JSON data for the public-friendly interactive dashboard
in docs/data/dashboard_data.json (ready for local preview and GitHub Pages).
"""

import json
import os
import re
from collections import Counter

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
OUT_PATH = os.path.join(BASE_DIR, "docs", "data", "dashboard_data.json")

TOPICS = [
    {
        "id": "ekonomi",
        "name": "Ekonomi, Harga & Tarif",
        "short": "Ekonomi & Tarif",
        "desc": "Harga kebutuhan pokok, pajak, tarif dagang, daya beli, PHK, UMKM, hingga hilirisasi.",
        "patterns": [
            r"\bekonomi\b", r"\bhilirisasi\b", r"\btarif\b", r"\bdagang\b",
            r"\bpajak\b", r"\bharga\b", r"\bphk\b", r"\bumkm\b", r"\bihsg\b",
            r"\brupiah\b", r"\butang\b", r"\binflasi\b", r"\bkonsumsi\b", r"\bpangan\b",
        ],
    },
    {
        "id": "kabinet",
        "name": "Kabinet & 100 Hari Kerja",
        "short": "Kabinet & Kinerja",
        "desc": "Evaluasi kinerja menteri, Kabinet Merah Putih, program 100 hari, dan efisiensi anggaran.",
        "patterns": [
            r"\bkabinet\b", r"\bmerah putih\b", r"\b100 hari\b", r"\bseratus hari\b",
            r"\bmenteri\b", r"\bkinerja\b", r"\befisiensi\b", r"\banggaran\b",
        ],
    },
    {
        "id": "hukum",
        "name": "Hukum & Korupsi",
        "short": "Hukum & Korupsi",
        "desc": "Pemberantasan korupsi, penegakan hukum, koruptor, dan keadilan.",
        "patterns": [
            r"\bhukum\b", r"\bkorupsi\b", r"\bkoruptor\b", r"\bkpk\b",
            r"\bkejaksaan\b", r"\bpolisi\b", r"\bkeadilan\b", r"\bpengadilan\b",
        ],
    },
    {
        "id": "politik",
        "name": "Dinamika Politik & Janji Kampanye",
        "short": "Politik & Janji",
        "desc": "Hubungan politik dengan Jokowi/Gibran, janji kampanye, partai, dan DPR.",
        "patterns": [
            r"\bjokowi\b", r"\bgibran\b", r"\bkampanye\b", r"\bjanji\b",
            r"\bpartai\b", r"\bkoalisi\b", r"\bdpr\b", r"\bpilpres\b",
        ],
    },
    {
        "id": "mbg",
        "name": "Makan Bergizi Gratis (MBG)",
        "short": "Program MBG",
        "desc": "Perdebatan soal pelaksanaan, anggaran, dan manfaat program Makan Bergizi Gratis.",
        "patterns": [
            r"\bmbg\b", r"\bmakan bergizi\b", r"\bmakan siang\b",
            r"\bmakan gratis\b", r"\bgizi gratis\b",
        ],
    },
    {
        "id": "ruu_tni",
        "name": "RUU TNI & Pertahanan",
        "short": "RUU TNI",
        "desc": "Sorotan publik terhadap revisi UU TNI, peran militer, dan isu pertahanan.",
        "patterns": [
            r"\bruu tni\b", r"\b(?:uu|revisi)\s*tni\b", r"\btni\b",
            r"\bdwifungsi\b", r"\bmiliter\b", r"\bpertahanan\b",
        ],
    },
    {
        "id": "pendidikan",
        "name": "Pendidikan & Kesejahteraan",
        "short": "Pendidikan & Bansos",
        "desc": "Sekolah, guru, beasiswa, kesehatan, dan bantuan sosial bagi warga.",
        "patterns": [
            r"\bpendidikan\b", r"\bguru\b", r"\bsekolah\b", r"\bbeasiswa\b",
            r"\bkesehatan\b", r"\bbansos\b", r"\bbantuan\b", r"\bmahasiswa\b",
        ],
    },
    {
        "id": "danantara",
        "name": "Danantara & BUMN",
        "short": "Danantara & BUMN",
        "desc": "Pembentukan lembaga investasi Danantara dan tata kelola BUMN.",
        "patterns": [
            r"\bdanantara\b", r"\bbumn\b", r"\bpertamina\b", r"\binvestasi\b",
        ],
    },
]

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u27BF"
    "]",
    flags=re.UNICODE,
)

EMOJI_MEANINGS = {
    "😂": "Tawa / sindiran",
    "🤣": "Ngakak / sarkasme",
    "😭": "Frustrasi / miris",
    "🙏": "Harapan / doa",
    "🇮🇩": "Bendera RI / nasionalisme",
    "🔥": "Semangat / sorotan panas",
    "👏": "Apresiasi / tepuk tangan",
    "❤": "Dukungan / cinta",
    "❤️": "Dukungan / cinta",
    "👍": "Setuju / jempol",
    "💪": "Optimis / semangat",
    "😁": "Nyengir / sindiran halus",
    "🤬": "Marah keras",
    "😡": "Kecewa / emosi",
    "🤡": "Sindiran badut",
    "💀": "Pasrah / miris",
    "🤔": "Ragu / bertanya",
    "🤲": "Doa",
    "✨": "Harapan positif",
    "🎉": "Perayaan / syukur",
    "🙄": "Jengah / skeptis",
    "😅": "Canggung / nyengir",
    "😢": "Sedih / prihatin",
    "💔": "Kecewa berat",
    "💯": "Setuju penuh",
    "👇": "Tunjuk info / utas",
    "👉": "Sorotan info",
    "📢": "Pengumuman / berita",
    "🚨": "Peringatan / breaking",
}

IGNORED_SYMBOLS = {"🔸", "🔹", "▪", "▫", "◾", "◽", "◼", "◻", "●", "○", "➡", "▶", "⬇", "⬆", "⬅", "️", "♀", "♂", "‍"}

STOPWORDS = set(
    "yang dan di ke dari ini itu untuk dengan pada tidak yg gak ga gk ada jadi juga tapi atau kalau karena sudah bisa saya aku kita kami mereka kamu dia nya aja sih lah dong deh kok kan kalo sama lagi mau masih hanya dalam oleh sebagai atas bagi tentang semua banyak lebih sangat paling terlalu seperti bukan tanpa agar supaya buat biar harus akan telah sedang belum pernah memang selalu sering baru lama besar kecil baik buruk benar salah satu dua tiga pak bapak bu ibu mas mbak bang bro gan min yuk mari nah nih tuh ya yah iya nggak tak pun kah saja apa para saat sampai menjadi punya malah makin terus adalah bersama negeri orang sekarang bikin masyarakat pemerintah pemerintahan presiden prabowo subianto indonesia negara rakyat hari tahun".split()
)


def anonymize_tweet(text: str, max_len: int = 190) -> str:
    if not isinstance(text, str):
        return ""
    s = re.sub(r"https?://\S+", "", text)
    s = re.sub(r"@\w+", "@[akun]", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Clean leading @[akun] noise
    s = re.sub(r"^(?:@\[akun\]\s*)+", "", s).strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return s


def extract_top_phrases(df: pd.DataFrame, label: str, top_n: int = 8):
    # Use log-odds style scoring so each sentiment shows its distinctive phrases
    target_counts = Counter()
    other_counts = Counter()

    for _, row in df[["clean_text", "llm_label"]].iterrows():
        tokens = [
            w for w in str(row["clean_text"]).split()
            if len(w) >= 3 and w not in STOPWORDS and not w.isdigit()
        ]
        bigrams = set(f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1))
        if row["llm_label"] == label:
            target_counts.update(bigrams)
        else:
            other_counts.update(bigrams)

    total_t = sum(target_counts.values()) + 1
    total_o = sum(other_counts.values()) + 1
    scored = []
    for bg, cnt in target_counts.items():
        if cnt < 12:
            continue
        p_t = (cnt + 1) / total_t
        p_o = (other_counts[bg] + 1) / total_o
        lift = p_t / p_o
        # Favor phrases that are both frequent and distinctive
        score = lift * (cnt ** 0.4)
        scored.append((score, bg, cnt, round(lift, 2)))

    scored.sort(reverse=True)
    # Deduplicate overlapping words so a single repeated press release doesn't fill all slots
    selected = []
    used_words = Counter()
    for _, bg, cnt, lift in scored:
        w1, w2 = bg.split()
        if used_words[w1] >= 1 or used_words[w2] >= 1:
            continue
        selected.append({"phrase": bg, "count": cnt, "lift": lift})
        used_words[w1] += 1
        used_words[w2] += 1
        if len(selected) >= top_n:
            break
    return selected


def extract_top_emojis(df: pd.DataFrame, label: str, top_n: int = 6):
    sub = df[df["llm_label"] == label]["original_text"].dropna()
    counts = Counter()
    for t in sub:
        found = EMOJI_PATTERN.findall(t)
        for ch in found:
            if ord(ch) in range(0x1F3FB, 0x1F400) or ch in IGNORED_SYMBOLS:
                continue
            counts[ch] += 1
    return [
        {
            "emoji": e,
            "count": c,
            "meaning": EMOJI_MEANINGS.get(e, "Ekspresi netizen"),
        }
        for e, c in counts.most_common(top_n)
    ]


def pick_sample_quotes(sub_df: pd.DataFrame, label: str, n: int = 2):
    cand = sub_df[
        (sub_df["llm_label"] == label)
        & (sub_df["word_count_clean"] >= 10)
        & (sub_df["word_count_clean"] <= 28)
    ].copy()
    if cand.empty:
        cand = sub_df[sub_df["llm_label"] == label].copy()
    quotes = []
    seen = set()
    for _, row in cand.head(40).iterrows():
        q = anonymize_tweet(row["original_text"], max_len=175)
        if len(q) < 40 or q.lower() in seen:
            continue
        # Skip tweets that are mostly hashtags
        if q.count("#") > 2:
            continue
        seen.add(q.lower())
        quotes.append(q)
        if len(quotes) >= n:
            break
    return quotes


def main():
    dfs = [
        pd.read_parquet(os.path.join(PROCESSED_DIR, f))
        for f in ["train_relabeled.parquet", "validation_relabeled.parquet", "test_relabeled.parquet"]
    ]
    df = pd.concat(dfs, ignore_index=True)

    with open(os.path.join(REPORTS_DIR, "relabeling_neon_summary.json"), "r", encoding="utf-8") as f:
        neon_summary = json.load(f)
    with open(os.path.join(REPORTS_DIR, "relabeled_evaluation.json"), "r", encoding="utf-8") as f:
        eval_summary = json.load(f)
    indobert_eval_path = os.path.join(REPORTS_DIR, "indobert_finetune_evaluation.json")
    indobert_eval = {}
    if os.path.exists(indobert_eval_path):
        with open(indobert_eval_path, "r", encoding="utf-8") as f:
            indobert_eval = json.load(f)

    total_clean = int(neon_summary.get("total_rows", 9465))
    total_relevant = len(df)
    total_off_topic = total_clean - total_relevant

    # 1. Overall counts & percentages
    new_counts = df["llm_label"].value_counts().to_dict()
    old_counts = df["sentiment_label"].value_counts().to_dict()

    overall = {
        "total_cleaned": total_clean,
        "total_relevant": total_relevant,
        "total_off_topic": total_off_topic,
        "off_topic_pct": round(total_off_topic / total_clean * 100, 1),
        "clean": {
            k: {
                "count": int(new_counts.get(k, 0)),
                "pct": round(new_counts.get(k, 0) / total_relevant * 100, 1),
            }
            for k in ["negative", "neutral", "positive"]
        },
        "old_ai": {
            k: {
                "count": int(old_counts.get(k, 0)),
                "pct": round(old_counts.get(k, 0) / total_relevant * 100, 1),
            }
            for k in ["negative", "neutral", "positive"]
        },
    }

    # 2. Sankey flow (old IndoBERT -> Full Neon)
    ct = pd.crosstab(df["sentiment_label"], df["llm_label"])
    flows = []
    for src in ["negative", "neutral", "positive"]:
        for dst in ["negative", "neutral", "positive"]:
            val = int(ct.loc[src, dst]) if src in ct.index and dst in ct.columns else 0
            flows.append({"from": src, "to": dst, "count": val})

    # 3. Topic breakdown
    topics_out = []
    text_series = df["clean_text"].fillna("").str.lower()
    for t in TOPICS:
        regex = "|".join(t["patterns"])
        mask = text_series.str.contains(regex, regex=True)
        sub = df[mask]
        cnt = len(sub)
        vc = sub["llm_label"].value_counts().to_dict()
        neg = int(vc.get("negative", 0))
        neu = int(vc.get("neutral", 0))
        pos = int(vc.get("positive", 0))
        topics_out.append({
            "id": t["id"],
            "name": t["name"],
            "short": t["short"],
            "desc": t["desc"],
            "total": cnt,
            "share_pct": round(cnt / total_relevant * 100, 1),
            "negative": neg,
            "neutral": neu,
            "positive": pos,
            "neg_pct": round(neg / cnt * 100, 1) if cnt else 0,
            "neu_pct": round(neu / cnt * 100, 1) if cnt else 0,
            "pos_pct": round(pos / cnt * 100, 1) if cnt else 0,
            "quotes": {
                "negative": pick_sample_quotes(sub, "negative", 2),
                "neutral": pick_sample_quotes(sub, "neutral", 1),
                "positive": pick_sample_quotes(sub, "positive", 2),
            },
        })
    topics_out.sort(key=lambda x: x["total"], reverse=True)

    # 4. Word count ("Gaya Curhat")
    word_stats = {}
    bins = [
        ("Singkat (1-10 kata)", 1, 10),
        ("Sedang (11-20 kata)", 11, 20),
        ("Panjang (21-35 kata)", 21, 35),
        ("Curhat Panjang (36+ kata)", 36, 999),
    ]
    for lbl in ["negative", "neutral", "positive"]:
        s = df[df["llm_label"] == lbl]["word_count_clean"]
        dist = []
        for bname, lo, hi in bins:
            bcnt = int(((s >= lo) & (s <= hi)).sum())
            dist.append({
                "bucket": bname,
                "count": bcnt,
                "pct": round(bcnt / len(s) * 100, 1) if len(s) else 0,
            })
        word_stats[lbl] = {
            "median": int(s.median()),
            "mean": round(float(s.mean()), 1),
            "buckets": dist,
        }

    # 5. Distinctive phrases & emojis per sentiment
    language = {
        lbl: {
            "phrases": extract_top_phrases(df, lbl, top_n=7),
            "emojis": extract_top_emojis(df, lbl, top_n=6),
        }
        for lbl in ["negative", "neutral", "positive"]
    }

    # 6. Sarcasm / Misread examples from test_gold.parquet (human-verified!)
    gold = pd.read_parquet(os.path.join(PROCESSED_DIR, "test_gold.parquet"))
    flips = gold[(gold["pseudo_label"] == "positive") & (gold["human_label"] == "negative")]
    sarcasm_examples = []
    for _, row in flips.head(4).iterrows():
        q = anonymize_tweet(row["original_text"], max_len=210)
        sarcasm_examples.append({
            "text": q,
            "old_label": "Positif (AI Lama)",
            "true_label": "Negatif (Verifikasi Manusia & Neon)",
        })

    # 7. Model accuracy before vs after (simple plain-language numbers)
    ib_gold = indobert_eval.get("metrics", {}).get("test_gold_human", {})
    ib_test = indobert_eval.get("metrics", {}).get("test_relabeled", {})
    ib_acc = round(ib_gold.get("accuracy", 0.7177) * 100, 1)
    ib_f1 = round(ib_gold.get("macro_f1", 0.7225), 4)
    ib_test_acc = round(ib_test.get("accuracy", 0.8080) * 100, 1)
    ib_test_f1 = round(ib_test.get("macro_f1", 0.8013), 4)

    before_after = {
        "human_agreement_old_pct": 40.3,
        "human_agreement_neon_pct": 82.3,
        "polarity_flips_neon": 0,
        "model_best_name": "IndoBERTweet (Fine-Tuned)",
        "model_best_before_pct": 40.3,
        "model_best_after_pct": ib_acc,
        "model_best_macro_f1": ib_f1,
        "polarity_flips_indobert": 2,
        "bilstm_dist": eval_summary.get("corpus_sentiment_distribution", {}).get("best_retrained_model_relevant", {}),
        "indobert_dist": indobert_eval.get("corpus_sentiment_distribution_relevant", {}),
        "model_comparison": [
            {
                "name": "IndoBERT Awal (Belum Dilatih Ulang)",
                "tag": "Baseline Lama",
                "acc_gold": 40.3,
                "f1_gold": 0.3999,
                "acc_test": None,
                "best": False,
                "note": "Sering tertipu sarkasme dan bahasa gaul X"
            },
            {
                "name": "TF-IDF + Regresi Logistik",
                "tag": "Dilatih Data Bersih",
                "acc_gold": 63.7,
                "f1_gold": 0.6401,
                "acc_test": 76.6,
                "best": False,
                "note": "Cepat & ringan, menangkap kata kunci dan emoji"
            },
            {
                "name": "FastText + BiLSTM",
                "tag": "Dilatih Data Bersih",
                "acc_gold": 67.7,
                "f1_gold": 0.6772,
                "acc_test": 76.2,
                "best": False,
                "note": "Lebih peka terhadap variasi ejaan & slang"
            },
            {
                "name": "IndoBERTweet (Fine-Tuned)",
                "tag": "Model Terbaik",
                "acc_gold": ib_acc,
                "f1_gold": ib_f1,
                "acc_test": ib_test_acc,
                "f1_test": ib_test_f1,
                "best": True,
                "note": "Paham konteks kalimat & sindiran; hanya 2 salah balik pos↔neg"
            },
        ],
    }

    payload = {
        "meta": {
            "title": "Suara Netizen X soal Pemerintahan RI",
            "subtitle": "Membedah 9.133 tweet berbahasa Indonesia secara jujur, bebas jebakan sarkasme.",
            "gold_n": len(gold),
        },
        "overall": overall,
        "sankey_flows": flows,
        "topics": topics_out,
        "word_stats": word_stats,
        "language": language,
        "sarcasm_examples": sarcasm_examples,
        "before_after": before_after,
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved {OUT_PATH} ({os.path.getsize(OUT_PATH):,} bytes)")
    print("Topics summary:")
    for t in topics_out:
        print(f"  - {t['short']:20s} | n={t['total']:4d} | Neg {t['neg_pct']:4.1f}% | Neu {t['neu_pct']:4.1f}% | Pos {t['pos_pct']:4.1f}%")
    print("Sarcasm examples:", len(sarcasm_examples))


if __name__ == "__main__":
    main()
