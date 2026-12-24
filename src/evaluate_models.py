"""Phase 7: Compare Phase 5 (TF-IDF + LogReg) and Phase 6 (FastText + BiLSTM) models.

Generates:
  - reports/figures/model_comparison.png
  - docs/EVALUATION_REPORT.md

Usage:
    python src/evaluate_models.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS_DIR = Path("reports")
FIG_OUT = REPORTS_DIR / "figures/model_comparison.png"
MD_OUT = Path("docs/EVALUATION_REPORT.md")

LABELS = ["negative", "neutral", "positive"]


def plot_comparison(base: dict, lstm: dict) -> None:
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    splits = [
        ("validation_pseudo", "Validation\n(Pseudo, n=199)"),
        ("test_pseudo", "Test\n(Pseudo, n=1813)"),
        ("test_gold_human", "Gold Test\n(Human, n=124)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
    x = np.arange(len(splits))
    width = 0.34

    for ax, metric, title in (
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "macro_f1", "Macro-F1"),
    ):
        b_vals = [base["metrics"][s][metric] for s, _ in splits]
        l_vals = [lstm["metrics"][s][metric] for s, _ in splits]

        bars1 = ax.bar(x - width / 2, b_vals, width, label="TF-IDF + LogReg", color="#2563EB")
        bars2 = ax.bar(x + width / 2, l_vals, width, label="FastText + BiLSTM", color="#7C3AED")

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in splits], fontsize=9.5)
        ax.set_ylim(0, 0.85)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False, fontsize=9.5)

        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                    color="#1E293B",
                )

    fig.suptitle(
        "Perbandingan Model: TF-IDF + Logistic Regression vs FastText + BiLSTM",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(FIG_OUT, bbox_inches="tight")
    plt.close(fig)


def format_per_class_table(report_dict: dict) -> str:
    lines = [
        "| Kelas | Precision | Recall | F1-Score | Support |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cls in LABELS:
        row = report_dict[cls]
        lines.append(
            f"| `{cls}` | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1-score']:.3f} | {int(row['support'])} |"
        )
    macro = report_dict["macro avg"]
    lines.append(
        f"| **Macro avg** | **{macro['precision']:.3f}** | **{macro['recall']:.3f}** | **{macro['f1-score']:.3f}** | **{int(macro['support'])}** |"
    )
    return "\n".join(lines)


def write_report(base: dict, lstm: dict, audit: dict, cleaning: dict) -> None:
    bm = base["metrics"]
    lm = lstm["metrics"]

    b_gold = bm["test_gold_human"]
    l_gold = lm["test_gold_human"]
    b_test = bm["test_pseudo"]
    l_test = lm["test_pseudo"]
    b_val = bm["validation_pseudo"]
    l_val = lm["validation_pseudo"]

    winner_pseudo = "TF-IDF + Logistic Regression" if b_test["macro_f1"] >= l_test["macro_f1"] else "FastText + BiLSTM"
    winner_gold = "TF-IDF + Logistic Regression" if b_gold["macro_f1"] >= l_gold["macro_f1"] else "FastText + BiLSTM"

    error_rows = []
    for item in base["gold_high_confidence_errors"][:6]:
        txt = item["clean_text"][:110] + ("..." if len(item["clean_text"]) > 110 else "")
        error_rows.append(
            f"| `{item['sample_id']}` | {txt} | `{item['human_label']}` | `{item['pseudo_label']}` | `{item['pred_label']}` ({item['pred_confidence']:.2f}) |"
        )
    error_table = "\n".join(
        [
            "| ID | Cuplikan Teks Bersih | Label Manusia | Pseudo IndoBERT | Prediksi Baseline |",
            "| :--- | :--- | :--- | :--- | :--- |",
            *error_rows,
        ]
    )

    md = f"""# Laporan Evaluasi & Analisis Kesalahan (Tahap 7)

Laporan ini merangkum perbandingan objektif antara **TF-IDF + Logistic Regression** (Tahap 5) dan **FastText Embeddings + BiLSTM** (Tahap 6) pada analisis sentimen publik X berbahasa Indonesia terhadap Presiden Indonesia (Prabowo Subianto).

## 1. Ringkasan Eksekutif

- **Data latih bersih:** {cleaning['splits']['train']['rows_after']:,} tweet unik (bebas duplikat internal dan kebocoran antar-split; 413 baris bocor di `validation` dan 128 di `test` telah dibersihkan pada Tahap 3).
- **Kualitas label sumber (Tahap 4):** Audit manual pada {audit['annotated_rows']} sampel ({audit['evaluated_relevant_rows']} relevan, {audit['off_topic_rows']} *off-topic*) menunjukkan bahwa *pseudo-label* IndoBERT bawaan hanya cocok **{audit['exact_agreement_rate']*100:.2f}%** dengan anotasi manusia (**Cohen's Kappa = {audit['cohen_kappa']:.4f}**).
- **Model terbaik pada `test_clean` (pseudo-label):** **{winner_pseudo}** (Macro-F1: {max(b_test['macro_f1'], l_test['macro_f1']):.4f}).
- **Model terbaik pada `test_gold` (human-verified):** **{winner_gold}** (Macro-F1: {max(b_gold['macro_f1'], l_gold['macro_f1']):.4f}).
- **Temuan utama:** Kedua model mengalami penurunan performa tajam (~20+ poin) saat beralih dari `test_clean` (*pseudo-label*) ke `test_gold` (label manusia). Ini membuktikan bahwa hambatan utama bukan pada arsitektur model, melainkan **kualitas label latih (*label noise* / *Garbage In, Garbage Out*)**.

## 2. Perbandingan Metrik Utama

| Model | Validation Pseudo (n={b_val['rows']}) Acc / Macro-F1 | Test Pseudo (n={b_test['rows']}) Acc / Macro-F1 | Gold Human (n={b_gold['rows']}) Acc / Macro-F1 |
| :--- | :---: | :---: | :---: |
| **TF-IDF (1-2 gram, emoji-aware) + LogReg** (`C={base['best_C']}`) | {b_val['accuracy']:.4f} / {b_val['macro_f1']:.4f} | {b_test['accuracy']:.4f} / {b_test['macro_f1']:.4f} | {b_gold['accuracy']:.4f} / {b_gold['macro_f1']:.4f} |
| **FastText (128d subword) + BiLSTM** (epoch {lstm['best_epoch']}) | {l_val['accuracy']:.4f} / {l_val['macro_f1']:.4f} | {l_test['accuracy']:.4f} / {l_test['macro_f1']:.4f} | {l_gold['accuracy']:.4f} / {l_gold['macro_f1']:.4f} |

Visualisasi lengkap tersimpan di:
- `reports/figures/model_comparison.png`
- `reports/figures/baseline_confusion_matrix.png`
- `reports/figures/fasttext_lstm_confusion_matrix.png`

## 3. Detail Per-Kelas pada Gold Test Set (Human-Verified, n={b_gold['rows']})

### A. TF-IDF + Logistic Regression
{format_per_class_table(b_gold['classification_report'])}

### B. FastText + BiLSTM
{format_per_class_table(l_gold['classification_report'])}

## 4. Analisis Kesalahan (*Error Analysis*)

Berikut contoh kesalahan berkeyakinan tinggi pada `test_gold` (bandingkan kolom **Label Manusia** vs **Pseudo IndoBERT** vs **Prediksi Baseline**):

{error_table}

### Pola kesalahan dominan
1. **Model meniru *label noise* dari data latih (*pseudo-label*):** Pada banyak kasus error di atas, prediksi model justru **cocok dengan `pseudo_label` IndoBERT**, bukan dengan `human_label`. Artinya model belajar dengan benar dari data latih yang salah label.
2. **Sarkasme & sindiran politik Indonesia:** Tweet dengan emoji positif (`🤣`, `💪`) atau kata positif (*bersih, makan bergizi, janji*) yang dipakai secara sarkastis sering salah diprediksi sebagai `positive` atau `neutral`.
3. **Berita faktual & pembelaan implisit:** Kutipan berita tentang korupsi/tarif dagang atau serangan terhadap pihak lain (*pembelaan implisit*) sering keliru diklasifikasikan sebagai `negative` karena kemunculan kata bermuatan emosional.

## 5. Batasan, Privasi, & Rekomendasi Iterasi Berikutnya

- **Lisensi & privasi:** Dataset sumber berlisensi `CC BY-NC-SA 4.0` (non-komersial dengan atribusi). Data mentah (`data/raw/`) dan artefak model (`models/`) tidak dilacak Git, dan `@mention` telah dihapus pada tahap pembersihan.
- **Rekomendasi paling berdampak (data-centric AI):**
  1. Memperluas anotasi manusia / *human-in-the-loop* pada data latih (misalnya 1.500-2.000 tweet berlabel bersih) sebelum melatih ulang model.
  2. Menggunakan teknik *confident learning* (seperti `cleanlab`) untuk menyaring baris *train* dengan probabilitas *label noise* tertinggi.
  3. Membandingkan dengan *fine-tuning* model transformer Indonesia (misalnya IndoBERTweet) pada data latih yang sudah dibersihkan labelnya.
"""

    MD_OUT.parent.mkdir(parents=True, exist_ok=True)
    MD_OUT.write_text(md, encoding="utf-8")
    print(f"[saved] evaluation report: {MD_OUT}")
    print(f"[saved] comparison figure: {FIG_OUT}")


def main() -> None:
    base = json.loads((REPORTS_DIR / "baseline_metrics.json").read_text(encoding="utf-8"))
    lstm = json.loads((REPORTS_DIR / "fasttext_lstm_metrics.json").read_text(encoding="utf-8"))
    audit = json.loads((REPORTS_DIR / "annotation_audit.json").read_text(encoding="utf-8"))
    cleaning = json.loads((REPORTS_DIR / "cleaning_summary.json").read_text(encoding="utf-8"))

    plot_comparison(base, lstm)
    write_report(base, lstm, audit, cleaning)


if __name__ == "__main__":
    main()
