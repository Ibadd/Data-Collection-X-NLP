# Data Card: Sentimen Publik X terhadap Presiden Indonesia

Dokumen ini mencatat sumber, metode perolehan, struktur, lisensi, dan batasan dataset yang digunakan pada Tahap 2 proyek.

## 1. Ringkasan Sumber

- **Nama dataset:** Twitter Sentiment Analysis: Prabowo's First 100 Days
- **ID Hugging Face:** `KidzRizal/twitter-sentiment-analysis`
- **Tautan sumber:** https://huggingface.co/datasets/KidzRizal/twitter-sentiment-analysis
- **Pembuat / afiliasi:** Muhammad Rizal Wicaksono (skripsi, Universitas Bina Nusantara, 2025)
- **Platform asal teks:** X (Twitter)
- **Bahasa:** Indonesia (`id`)
- **Periode cakupan:** 100 hari pertama pemerintahan Presiden Prabowo Subianto (periode 2024-2029)
- **Metode perolehan di proyek ini:** Pengunduhan otomatis file Parquet publik dari Hugging Face melalui skrip `src/collect_data.py` (tanpa scraping langsung ke X dan tanpa kredensial).
- **Tanggal verifikasi sumber:** 2026-12-24

## 2. Ukuran dan Pembagian Split

Berdasarkan inspeksi file Parquet resmi di Hugging Face (total **10.660 baris**, sedikit berbeda dari angka 10.038 yang tertulis di ringkasan kartu sumber):

| Split | Jumlah baris | File sumber |
| :--- | ---: | :--- |
| `train` | 8.030 | `data/train-00000-of-00001-74e61cd693c0467d.parquet` |
| `validation` | 622 | `data/validation-00000-of-00001-6dd9e9bbb385aa7b.parquet` |
| `test` | 2.008 | `data/test-00000-of-00001-eaa8b59960e2f3e8.parquet` |
| **Total** | **10.660** | 3 file Parquet (~2,63 MB) |

## 3. Skema Kolom

- Split `train` dan `test` memakai skema: `original_text`, `final_text`, `sentiment`, `sentiment_label`, `__index_level_0__`.
- Split `validation` memakai skema berbeda: `text`, `labels`, `__index_level_0__` (teks sudah lebih dulu dibersihkan dari URL/mention). Skrip `src/eda_raw.py` dan `src/clean_data.py` menyamakan skema ini secara otomatis.

| Kolom (setelah normalisasi) | Tipe | Keterangan |
| :--- | :--- | :--- |
| `original_text` | `string` | Teks tweet asli (atau `text` pada `validation`). |
| `final_text` | `string` | Teks hasil pra-pemrosesan bawaan (hanya di `train` & `test`). |
| `sentiment` | `int64` | Kode kelas sentimen bawaan (`0`: negative, `1`: neutral, `2`: positive). |
| `sentiment_label` | `string` | Label teks sentimen bawaan (`negative`, `neutral`, `positive`). |

## 4. Temuan Audit Kualitas & Hasil Pembersihan (Tahap 3)

Hasil lengkap tersimpan di `reports/eda_raw_summary.json` dan `reports/cleaning_summary.json`.

1. **Kebocoran data (*data leakage*) & duplikat signifikan terdeteksi:**
   Setelah teks dibersihkan dari `@mention` dan URL, terungkap banyak duplikat dan kebocoran antar-split:
   - `train`: 8.030 -> **7.453 baris** (dibuang: 51 kosong, 526 duplikat internal).
   - `validation`: 622 -> **199 baris** (dibuang: 10 duplikat internal, **413 bocor dari `train` / 66,4%**).
   - `test`: 2.008 -> **1.813 baris** (dibuang: 14 kosong, 53 duplikat internal, **128 bocor dari `train` / 6,4%**).
   - Total bersih siap lanjut ke Tahap 4: **9.465 baris** (`data/interim/*_clean.parquet`).
2. **Label bawaan adalah *pseudo-label* (bukan anotasi manusia):**
   Kartu sumber menyatakan label sentimen dihasilkan oleh model IndoBERT yang di-fine-tune. Dari pemeriksaan sampel baris awal, ditemukan *label noise* yang nyata (misalnya kritik sarkastis berlabel `positive`, atau kritik langsung terhadap kinerja berlabel `neutral`). Pada Tahap 4, disarankan melakukan audit dan re-anotasi manual pada subset sampel (misalnya 500-1.000 tweet) dengan pedoman anotasi konsisten sebagai *gold-standard evaluation set*.
3. **Keterbatasan waktu & representasi:**
   Data hanya mencerminkan percakapan pengguna X Indonesia pada 100 hari pertama pemerintahan, sehingga tidak otomatis mewakili seluruh populasi Indonesia ataupun dinamika opini pada periode setelahnya.

## 5. Lisensi, Privasi, dan Redistribusi

- **Lisensi:** `CC BY-NC-SA 4.0` (Creative Commons Attribution-NonCommercial-ShareAlike 4.0).
  - Boleh digunakan untuk pembelajaran, riset, dan portofolio non-komersial dengan mencantumkan atribusi ke pembuat asli.
  - Tidak untuk penggunaan komersial.
- **Privasi:** Kolom `original_text` masih berisi `@mention` akun publik X. Folder `data/raw/` dikecualikan dari Git (`.gitignore`), dan seluruh `@mention` akan dihapus atau diganti token anonim (misalnya `@USER`) pada tahap pembersihan.
- **Sitasi:**
  ```bibtex
  @misc{twitter_prabowo_sentiment,
    title={Twitter Sentiment Analysis of Prabowo's First 100 Days},
    author={Rizal Wicaksono, Muhammad},
    year={2025},
    howpublished={Hugging Face Datasets},
    url={https://huggingface.co/datasets/KidzRizal/twitter-sentiment-analysis}
  }
  ```
