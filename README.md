# Analisis Sentimen Media Sosial Berbahasa Indonesia

Membangun pipeline NLP yang dapat direproduksi: pengumpulan teks publik X berbahasa Indonesia, pembersihan dan anotasi, lalu klasifikasi sentimen **positif**, **negatif**, dan **netral**. Topik yang diangkat adalah sentimen publik terhadap Presiden Indonesia saat ini (Prabowo Subianto).

> **Status:** Tahap 1 sampai 7 selesai. Pipeline end-to-end (pengumpulan data publik, pembersihan + audit kebocoran, anotasi manual 133 sampel, baseline TF-IDF + Logistic Regression, FastText + BiLSTM, serta laporan evaluasi & analisis kesalahan) telah dijalankan dan didokumentasikan secara penuh di `docs/EVALUATION_REPORT.md`.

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
│   │   └── model_comparison.png
│   ├── eda_raw_summary.json
│   ├── cleaning_summary.json
│   ├── annotation_audit.json
│   ├── baseline_metrics.json
│   └── fasttext_lstm_metrics.json
├── src/
│   ├── collect_data.py            # Skrip unduh & verifikasi dataset publik
│   ├── eda_raw.py                 # Audit kualitas data mentah & cek overlap
│   ├── clean_data.py              # Pipeline pembersihan teks & deduplikasi
│   ├── prepare_annotation.py      # Sampling 300 tweet blind untuk audit manual
│   ├── export_annotation_excel.py # Ekspor lembar review Excel dengan dropdown
│   ├── evaluate_annotation.py     # Hitung Cohen's Kappa & ekspor gold test set
│   ├── train_baseline.py          # Baseline TF-IDF (1-2 gram) + Logistic Regression
│   ├── train_fasttext_lstm.py     # FastText (128d subword) + BiLSTM (PyTorch)
│   └── evaluate_models.py         # Perbandingan akhir, grafik, & laporan evaluasi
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

Untuk melatih dan mengevaluasi seluruh model (Tahap 5-7):

```powershell
python src/train_baseline.py
python src/train_fasttext_lstm.py
python src/evaluate_models.py
```

## Ringkasan hasil eksperimen

| Model | Validation Pseudo (n=199) Acc / Macro-F1 | Test Pseudo (n=1.813) Acc / Macro-F1 | Gold Human (n=124) Acc / Macro-F1 |
| :--- | :---: | :---: | :---: |
| **TF-IDF (1-2 gram) + Logistic Regression** | 0,5628 / 0,5541 | **0,6509 / 0,6483** | **0,4274 / 0,3972** |
| **FastText (128d) + BiLSTM** | **0,6131 / 0,6054** | 0,6023 / 0,5979 | 0,3710 / 0,3703 |

Temuan utama, *confusion matrix*, analisis kesalahan, serta batasan *label noise* terdokumentasi lengkap di `docs/EVALUATION_REPORT.md`.

Detail sumber, skema kolom, lisensi (`CC BY-NC-SA 4.0`), dan temuan awal kualitas label terdokumentasi di `docs/DATA_CARD.md`.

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
