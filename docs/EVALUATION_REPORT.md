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
