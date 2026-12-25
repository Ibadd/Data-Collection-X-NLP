# Laporan Evaluasi & Analisis Kesalahan (Tahap 7)

Laporan ini merangkum perbandingan objektif antara **TF-IDF + Logistic Regression** (Tahap 5) dan **FastText Embeddings + BiLSTM** (Tahap 6) pada analisis sentimen publik X berbahasa Indonesia terhadap Presiden Indonesia (Prabowo Subianto).

## 1. Ringkasan Eksekutif

- **Data latih bersih:** 7,453 tweet unik (bebas duplikat internal dan kebocoran antar-split; 413 baris bocor di `validation` dan 128 di `test` telah dibersihkan pada Tahap 3).
- **Kualitas label sumber (Tahap 4):** Audit manual pada 133 sampel (124 relevan, 9 *off-topic*) menunjukkan bahwa *pseudo-label* IndoBERT bawaan hanya cocok **40.32%** dengan anotasi manusia (**Cohen's Kappa = 0.1055**).
- **Model terbaik pada `test_clean` (pseudo-label):** **TF-IDF + Logistic Regression** (Macro-F1: 0.6483).
- **Model terbaik pada `test_gold` (human-verified):** **TF-IDF + Logistic Regression** (Macro-F1: 0.3972).
- **Temuan utama:** Kedua model mengalami penurunan performa tajam (~20+ poin) saat beralih dari `test_clean` (*pseudo-label*) ke `test_gold` (label manusia). Ini membuktikan bahwa hambatan utama bukan pada arsitektur model, melainkan **kualitas label latih (*label noise* / *Garbage In, Garbage Out*)**.

## 2. Perbandingan Metrik Utama

| Model | Validation Pseudo (n=199) Acc / Macro-F1 | Test Pseudo (n=1813) Acc / Macro-F1 | Gold Human (n=124) Acc / Macro-F1 |
| :--- | :---: | :---: | :---: |
| **TF-IDF (1-2 gram, emoji-aware) + LogReg** (`C=0.25`) | 0.5628 / 0.5541 | 0.6509 / 0.6483 | 0.4274 / 0.3972 |
| **FastText (128d subword) + BiLSTM** (epoch 1) | 0.6131 / 0.6054 | 0.6023 / 0.5979 | 0.3710 / 0.3703 |

Visualisasi lengkap tersimpan di:
- `reports/figures/model_comparison.png`
- `reports/figures/baseline_confusion_matrix.png`
- `reports/figures/fasttext_lstm_confusion_matrix.png`

## 3. Detail Per-Kelas pada Gold Test Set (Human-Verified, n=124)

### A. TF-IDF + Logistic Regression
| Kelas | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `negative` | 0.635 | 0.589 | 0.611 | 56 |
| `neutral` | 0.214 | 0.265 | 0.237 | 34 |
| `positive` | 0.367 | 0.324 | 0.344 | 34 |
| **Macro avg** | **0.405** | **0.393** | **0.397** | **124** |

### B. FastText + BiLSTM
| Kelas | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| `negative` | 0.621 | 0.321 | 0.424 | 56 |
| `neutral` | 0.286 | 0.412 | 0.337 | 34 |
| `positive` | 0.304 | 0.412 | 0.350 | 34 |
| **Macro avg** | **0.404** | **0.382** | **0.370** | **124** |

## 4. Analisis Kesalahan (*Error Analysis*)

Berikut contoh kesalahan berkeyakinan tinggi pada `test_gold` (bandingkan kolom **Label Manusia** vs **Pseudo IndoBERT** vs **Prediksi Baseline**):

| ID | Cuplikan Teks Bersih | Label Manusia | Pseudo IndoBERT | Prediksi Baseline |
| :--- | :--- | :--- | :--- | :--- |
| `T0192` | presiden prabowo bawa strategi ekonomi baru memperluas mitra hilirisasi sda penguatan konsumsi domestik hadapi... | `positive` | `neutral` | `neutral` (0.77) |
| `T0112` | ibu2 ini pantas skali dapat bantuan untuk dia dan anak2nya plus pendidikan gratis untuk anak-anak nya | `neutral` | `positive` | `positive` (0.74) |
| `T0017` | 100 hari kabinet merah-putih menko ahy infrastruktur kunci ketahanan pangan dan kesejahteraan rakyat kemenko i... | `neutral` | `positive` | `positive` (0.71) |
| `T0134` | presiden prabowo lakukan gebrakan ekonomi mitra dagang lebih banyak hilirisasi sda konsumsi lokal diperkuat ha... | `positive` | `neutral` | `neutral` (0.70) |
| `T0152` | strategi ekonomi prabowo perluas jaringan dagang hilirisasi sda dioptimalkan dan konsumsi lokal diperkuat | `positive` | `neutral` | `neutral` (0.67) |
| `T0182` | gebrakan prabowo pada ekonomi mitra dagang dan hilirisasi sda diberdayakan konsumsi domestik dijadikan kunci h... | `positive` | `negative` | `neutral` (0.65) |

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

---

## 6. Iterasi Lanjutan (Data-Centric AI): Relabeling Terkalibrasi (3.1 Flash Lite vs Full Gemini 4 Neon) & Konklusi Sentimen Final

Untuk membuktikan langsung bahwa hambatan utama ada pada kualitas label latih, dilakukan dua iterasi pembersihan label otomatis yang dikalibrasi secara *blind* pada `test_gold.parquet` (124 baris *human-verified*):

### A. Perbandingan Kualitas Relabeler pada `test_gold` (Human-Verified, n=124)

| Sumber Label | Accuracy | Macro-F1 | Cohen's Kappa | Polarity Flip (`pos` <-> `neg`) | *Off-topic* salah buang |
| :--- | ---: | ---: | ---: | ---: | ---: |
| *Pseudo-label* IndoBERT bawaan | 40,32% | 0,3999 | 0,1055 | 20 kasus | — |
| `gemini-3.1-flash-lite` (API) | 74,19% | 0,7265 | 0,6081 | — | 5 |
| **Full Gemini 4 Neon (`medium`)** | **82,26%** | **0,8201** | **0,7306** | **0 kasus** | **1** |

- **Full Gemini 4 Neon** mencapai kesepakatan *substantial* tinggi (**82,26%**, Kappa **0,7306**) dengan **nol kesalahan terbalik** antara `positive` dan `negative` (seluruh ketidaksepakatan hanya berada pada batas halus dengan `neutral`).
- Sebanyak **332 tweet (3,51%)** dari 9.465 tweet bersih teridentifikasi *off-topic* dan disaring, menyisakan **9.133 tweet relevan** (`train`: 7.204, `validation`: 189, `test`: 1.740). Sebanyak **56,44%** label di `train` terkoreksi dari *pseudo-label* IndoBERT awal.

### B. Dampak Sebelum vs Sesudah Pembersihan Label (Full Neon) & Fine-Tuning IndoBERTweet pada `test_gold` (n=124)

| Model | Sebelum (*Pseudo IndoBERT*) Acc / Macro-F1 | Sesudah (*Full Neon Relabeled*) Acc / Macro-F1 | Kenaikan |
| :--- | :---: | :---: | :---: |
| **TF-IDF (1-2 gram) + Logistic Regression** (`C=2.0`) | 42,74% / 0,3972 | 63,71% / 0,6401 | **+21,0% Acc / +24,3 poin F1** |
| **FastText (128d subword) + BiLSTM** (epoch 4, val F1 0,8108) | 37,10% / 0,3703 | 67,74% / 0,6772 | **+30,6% Acc / +30,7 poin F1** |
| **IndoBERTweet (`indolem/indobertweet-base-uncased`)** *(fine-tuned, epoch 3)* | 40,32% / 0,3999 *(pseudo awal)* | **71,77% / 0,7225** | **+31,5% Acc / +32,3 poin F1** |

#### Perbandingan Lengkap Antar Split (Data Bersih Full Neon)

| Model (Full Neon) | `validation_relabeled` (n=189) Acc / Macro-F1 | `test_relabeled` (n=1.740) Acc / Macro-F1 | `test_gold` Human (n=124) Acc / Macro-F1 | `test_gold` F1 per Kelas (`neg` / `neu` / `pos`) |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + LogReg** (`C=2.0`) | 79,89% / 0,8004 | 76,61% / 0,7555 | 63,71% / 0,6401 | 0,6727 / 0,4935 / 0,7541 |
| **FastText + BiLSTM** (epoch 4) | 80,95% / 0,8108 | 76,21% / 0,7506 | 67,74% / 0,6772 | 0,7103 / 0,5714 / 0,7500 |
| **IndoBERTweet Fine-Tuned** (epoch 3) | **82,54% / 0,8277** | **80,80% / 0,8013** | **71,77% / 0,7225** | **0,7525 / 0,6024 / 0,8125** |

- **Detail Fine-Tuning IndoBERTweet (`src/train_indobert.py`):** Dilatih pada `NVIDIA GeForce RTX 3050 Laptop GPU` (4 GB VRAM, `torch 2.14.1+cu126`, `fp16=True`, `max_length=128`, `batch_size=16`, `grad_accum=2`, `lr=2e-5`, 4 epoch, total durasi **382,2 detik**) menggunakan teks dari `original_text` yang mempertahankan emoji, tanda seru/tanya, dan slang Indonesia (`@mention` -> `@USER`, URL dihapus). Progres `val_macro_f1`: epoch 1 (`0,7523`) -> epoch 2 (`0,8064`) -> **epoch 3 (`0,8277`, terbaik)** -> epoch 4 (`0,8244`).
- **Keunggulan kontekstual:** Di `test_gold` manusia, **IndoBERTweet Fine-Tuned** unggul **+4,53 poin Macro-F1** atas FastText + BiLSTM (**0,7225** vs **0,6772**) dan **+8,24 poin** atas TF-IDF + LogReg, dengan hanya **2 kasus *polarity flip*** (`positive` <-> `negative`, 0 `neg->pos` dan 2 `pos->neg`) dari 124 tweet, jauh turun dari 20 kasus pada *pseudo-label* IndoBERT awal. Metrik lengkap tersimpan di `reports/indobert_finetune_evaluation.json`.

### C. Konklusi Final Distribusi Sentimen Publik X (Korpus Bersih Relevan, n=9.133)

| Sumber Distribusi | Jumlah Tweet | Negatif | Netral | Positif |
| :--- | ---: | ---: | ---: | ---: |
| *Pseudo-label* IndoBERT awal *(bising, acuan sebelum)* | 9.465 | 33,04% (3.127) | 31,74% (3.004) | 35,22% (3.334) |
| **Full Gemini 4 Neon (Terkalibrasi, Kappa 0,73)** | **9.133 relevan** | **47,64%** (4.351) | **30,50%** (2.786) | **21,85%** (1.996) |
| **Prediksi `FastText + BiLSTM (Full Neon)`** | **9.133 relevan** | **49,36%** (4.508) | **29,39%** (2.684) | **21,25%** (1.941) |
| **Prediksi Model Terbaik (`IndoBERTweet Fine-Tuned`)** | **9.133 relevan** | **47,29%** (4.319) | **31,03%** (2.834) | **21,68%** (1.980) |

- **Kesimpulan sentimen publik pada korpus ini:** Setelah menyaring **3,51%** konten *off-topic* dan memperbaiki bias *label noise* bawaan dengan Full Gemini 4 Neon, ketiga estimator independen (relabeling terkalibrasi, BiLSTM, dan IndoBERTweet fine-tuned) konvergen sangat ketat pada:
  - **Negatif: ~47,3% – 49,4%** (dominan, hampir separuh percakapan; IndoBERTweet 47,29%)
  - **Netral: ~29,4% – 31,0%** (berita faktual, pertanyaan, dan pembelaan implisit; IndoBERTweet 31,03%)
  - **Positif: ~21,3% – 21,9%** (IndoBERTweet 21,68%)
- **Visualisasi:** `reports/figures/before_vs_after_relabeling.png`, `reports/figures/indobert_confusion_matrix.png`, dan `reports/figures/final_sentiment_distribution.png`.
- **Transparansi metodologi:** Angka ini berlaku untuk korpus tweet X berbahasa Indonesia pada periode 100 hari pertama pemerintahan Presiden Prabowo dalam dataset sumber (bukan survei opini publik acak seluruh penduduk Indonesia), dan relabeling data latih bersifat *LLM-assisted* yang dikalibrasi secara eksplisit terhadap *gold set* manusia (`test_gold.parquet`).
