# Analisis Sentimen Media Sosial Berbahasa Indonesia

Membangun pipeline NLP yang dapat direproduksi: pengumpulan teks publik X berbahasa Indonesia, pembersihan dan anotasi, lalu klasifikasi sentimen **positif**, **negatif**, dan **netral**. Topik yang diangkat adalah sentimen publik terhadap Presiden Indonesia saat ini (Prabowo Subianto).

> **Status:** Tahap 1 sampai 7 + Iterasi *Data-Centric AI* (**Full Gemini 4 Neon Relabeling**, Retraining TF-IDF & BiLSTM, serta **Fine-Tuning IndoBERTweet**) selesai. Fine-tuning `indolem/indobertweet-base-uncased` pada data bersih mendorong Macro-F1 pada `test_gold` manusia hingga **0,7225** (Accuracy **71,77%**, naik +32,3 poin dari *pseudo-label* IndoBERT awal). Laporan lengkap tersedia di [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md).

> **Dashboard Interaktif (GitHub Pages):** [Lihat Cerita Data Interaktif](https://ibadd.github.io/Data-Collection-X-NLP/)

## Ringkasan Hasil & Visualisasi

### 1. Distribusi Sentimen Publik X (Korpus Bersih Relevan, n = 9.133)

Setelah menyaring **3,51%** konten *off-topic* dan mengoreksi *label noise* bawaan dengan **Full Gemini 4 Neon** (kalibrasi pada `test_gold` manusia: **Accuracy 82,3%**, **Cohen's Kappa 0,7306**, **0 *polarity flip***), distribusi sentimen publik X (korpus 100 hari pertama pemerintahan Presiden Prabowo, bukan survei nasional) dari tiga estimator independen (Full Neon, BiLSTM, dan IndoBERTweet fine-tuned) konvergen ketat pada:
- **Negatif:** **47,3%–49,4%** *(IndoBERTweet: 47,29%)*
- **Netral:** **29,4%–31,0%** *(IndoBERTweet: 31,03%)*
- **Positif:** **21,3%–21,9%** *(IndoBERTweet: 21,68%)*

![Distribusi Sentimen Publik X terhadap Presiden Prabowo](reports/figures/final_sentiment_distribution.png)

### 2. Dampak Pembersihan Label (*Data-Centric AI*): Sebelum vs Sesudah

| Model & Data Latih | Gold Human (n=124) Acc / Macro-F1 | Kenaikan Macro-F1 |
| :--- | :---: | :---: |
| *Pseudo-label* IndoBERT awal *(sebelum fine-tune)* | 40,32% / 0,3999 | — |
| TF-IDF + LogReg *(sebelum: pseudo-label IndoBERT)* | 42,74% / 0,3972 | — |
| FastText + BiLSTM *(sebelum: pseudo-label IndoBERT)* | 37,10% / 0,3703 | — |
| TF-IDF + LogReg *(sesudah: Full Gemini 4 Neon)* | 63,71% / 0,6401 | **+24,3 poin** |
| FastText + BiLSTM *(sesudah: Full Gemini 4 Neon)* | 67,74% / 0,6772 | **+30,7 poin** |
| **IndoBERTweet Fine-Tuned *(sesudah: Full Gemini 4 Neon)*** | **71,77% / 0,7225** | **+32,3 poin** |

![Dampak Pembersihan Label Sebelum vs Sesudah](reports/figures/before_vs_after_relabeling.png)

<details>
<summary>Lihat grafik tambahan (Confusion Matrix IndoBERTweet & Tahap 5–6)</summary>

![Confusion Matrix IndoBERTweet Fine-Tuned](reports/figures/indobert_confusion_matrix.png)
![Perbandingan Model Tahap 5-6](reports/figures/model_comparison.png)
![Confusion Matrix Baseline TF-IDF + LogReg](reports/figures/baseline_confusion_matrix.png)
![Confusion Matrix FastText + BiLSTM](reports/figures/fasttext_lstm_confusion_matrix.png)

</details>

### 3. Alur Pipeline End-to-End

```mermaid
flowchart LR
    A["Dataset Publik X<br/>(10.660 baris)"] --> B["Pembersihan & Audit Leakage<br/>(9.465 baris unik)"]
    B --> C["Audit Manual Blind<br/>(test_gold: 124 relevan)"]
    B --> D["Model Awal<br/>(Pseudo-label: F1 0,37–0,40)"]
    B --> E["Full Gemini 4 Neon Relabeling<br/>(Kappa 0,73 | 9.133 relevan)"]
    E --> F["Retraining TF-IDF, BiLSTM & IndoBERTweet<br/>(Gold F1 naik ke 0,72)"]
    C --> D
    C --> E
    C --> F
```

## Tujuan pembelajaran

- Mendokumentasikan sumber, metode, tanggal, dan batasan pengumpulan data.
- Membersihkan dan menormalisasi teks tanpa menghilangkan sinyal seperti negasi dan emoji.
- Menyusun pedoman anotasi dan memeriksa kualitas label.
- Membandingkan TF-IDF + Logistic Regression dengan FastText embeddings + LSTM.
- Melaporkan evaluasi, analisis kesalahan, batasan, serta pertimbangan privasi dan lisensi.

## Struktur proyek

```text
.
├── data/
│   ├── raw/          # Data sumber (parquet + manifest); tidak dilacak Git
│   ├── interim/      # Hasil antara pembersihan
│   └── processed/    # Data siap analisis/model
├── docs/
│   ├── DATA_CARD.md              # Dokumentasi sumber, lisensi, dan batasan data
│   ├── ANNOTATION_GUIDELINES.md  # Pedoman anotasi sentimen & aturan edge cases
│   └── EVALUATION_REPORT.md      # Laporan perbandingan model & analisis kesalahan
├── models/                       # Artefak model; tidak dilacak Git
├── notebooks/                    # Eksplorasi dan eksperimen
├── reports/
│   ├── figures/
│   │   ├── baseline_confusion_matrix.png
│   │   ├── fasttext_lstm_confusion_matrix.png
│   │   ├── model_comparison.png
│   │   ├── before_vs_after_relabeling.png
│   │   ├── indobert_confusion_matrix.png
│   │   └── final_sentiment_distribution.png
│   ├── eda_raw_summary.json
│   ├── cleaning_summary.json
│   ├── annotation_audit.json
│   ├── baseline_metrics.json
│   ├── fasttext_lstm_metrics.json
│   ├── relabel_calibration.json
│   ├── relabeling_summary.json
│   ├── relabel_neon_calibration.json
│   ├── relabeling_neon_summary.json
│   ├── relabeled_evaluation_flash_lite.json
│   ├── relabeled_evaluation.json
│   └── indobert_finetune_evaluation.json
├── src/
│   ├── collect_data.py            # Skrip unduh & verifikasi dataset publik
│   ├── eda_raw.py                 # Audit kualitas data mentah & cek overlap
│   ├── clean_data.py              # Pipeline pembersihan teks & deduplikasi
│   ├── prepare_annotation.py      # Sampling 300 tweet blind untuk audit manual
│   ├── export_annotation_excel.py # Ekspor lembar review Excel dengan dropdown
│   ├── evaluate_annotation.py     # Hitung Cohen's Kappa & ekspor gold test set
│   ├── train_baseline.py          # Baseline TF-IDF (1-2 gram) + Logistic Regression
│   ├── train_fasttext_lstm.py     # FastText (128d subword) + BiLSTM (PyTorch)
│   ├── evaluate_models.py         # Perbandingan awal, grafik, & laporan evaluasi
│   ├── relabel_llm.py             # Kalibrasi & batch relabeling via Gemini API
│   ├── build_neon_datasets.py     # Rakit dataset & kalibrasi Full Gemini 4 Neon
│   ├── train_relabeled.py         # Retraining TF-IDF & BiLSTM & distribusi sentimen final
│   └── train_indobert.py          # Fine-tuning IndoBERTweet (GPU fp16) & evaluasi penuh
├── .gitignore
└── requirements.txt
```

Folder data mentah dan model dikecualikan dari Git. Sebelum membagikan data atau artefak apa pun, tinjau lisensi, ketentuan platform, privasi, dan batas redistribusinya. Jangan menaruh kredensial atau token akses di repository.

## Setup lokal

Dijalankan di PowerShell dari folder proyek:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Untuk mengunduh dataset publik mentah ke `data/raw/` (tidak masuk Git), menjalankan audit awal, lalu membersihkan data ke `data/interim/`:

```powershell
python src/collect_data.py
python src/eda_raw.py
python src/clean_data.py
```

Untuk menyiapkan dan mengevaluasi lembar anotasi *blind* Tahap 4 (lihat `docs/ANNOTATION_GUIDELINES.md`):

```powershell
python src/prepare_annotation.py
# Setelah mengisi data/interim/annotation_sheet.csv:
python src/evaluate_annotation.py
```

Untuk melatih dan mengevaluasi seluruh model (Tahap 5-7) serta iterasi relabeling terkalibrasi:

```powershell
python src/train_baseline.py
python src/train_fasttext_lstm.py
python src/evaluate_models.py

# Iterasi Data-Centric AI (membutuhkan env GEMINI_API_KEY):
python src/relabel_llm.py --calibrate --relabel --model gemini-3.1-flash-lite --splits train validation test
python src/train_relabeled.py
python src/train_indobert.py
```

Temuan utama, *confusion matrix*, analisis kesalahan, serta batasan *label noise* terdokumentasi lengkap di [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md).

Detail sumber, skema kolom, lisensi (`CC BY-NC-SA 4.0`), dan temuan awal kualitas label terdokumentasi di [`docs/DATA_CARD.md`](docs/DATA_CARD.md).

Untuk membuka JupyterLab:

```powershell
python -m jupyter lab
```

Di VS Code, pilih interpreter/kernel `.venv\Scripts\python.exe` untuk proyek ini.

## Rencana eksperimen

1. Setup lingkungan dan dokumentasi.
2. Menentukan sumber data dan metode pengumpulan yang diizinkan.
3. Membersihkan data serta menyimpan tahapan pemrosesan.
4. Menganotasi sampel dengan pedoman yang konsisten dan pemeriksaan kualitas.
5. Membuat baseline TF-IDF + Logistic Regression.
6. Melatih FastText + LSTM setelah data dan baseline siap.
7. Mengevaluasi model dengan precision, recall, F1-score, confusion matrix, dan analisis kesalahan.

Seluruh 7 tahap telah dijalankan. Lihat `docs/EVALUATION_REPORT.md` untuk metrik lengkap, analisis kesalahan, dan rekomendasi iterasi berikutnya.
