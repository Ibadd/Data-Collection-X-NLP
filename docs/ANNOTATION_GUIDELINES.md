# Pedoman Anotasi Sentimen (Tahap 4)

Dokumen ini menjadi acuan konsisten untuk memberi label sentimen publik berbahasa Indonesia terhadap **Presiden Indonesia (Prabowo Subianto)** dan pemerintahannya dari teks X (Twitter).

Tujuan utama Tahap 4 adalah membangun **gold-standard evaluation set** (subset sampel yang diaudit manusia secara *blind* tanpa melihat label bawaan model IndoBERT) untuk:
1. Mengukur tingkat kebisingan (*label noise*) dari *pseudo-label* bawaan dataset.
2. Menyediakan tolok ukur evaluasi yang adil saat membandingkan model TF-IDF + Logistic Regression dan FastText + LSTM.

---

## 1. Definisi 3 Kelas Sentimen

| Label (`human_label`) | Definisi operasional | Indikator umum |
| :--- | :--- | :--- |
| **`positive`** | Mengekspresikan dukungan, pujian, apresiasi, kepuasan, atau optimisme terhadap Presiden, kebijakannya, atau kinerja pemerintahannya. | Kata pujian/harapan (*mantap, tegas, keren, sukses, dukung, alhamdulillah*), emoji positif (`👍`, `🙏`, `❤️`) yang tidak sarkastis. |
| **`negative`** | Mengekspresikan kritik, ketidakpuasan, kekecewaan, kemarahan, keraguan tajam, atau sindiran/sarkasme terhadap Presiden, kebijakannya, atau kinerja pemerintahannya. | Kritik kinerja/blunder, keluhan ekonomi/hukum, makian, sarkasme (*pencitraan, gagal, blunder, tidak ada benarnya*), emoji marah/kecewa (`🤬`, `😔`). |
| **`neutral`** | Menyampaikan berita faktual, informasi, kutipan tanpa opini pribadi, pertanyaan murni tanpa nada menyerang, atau pernyataan seimbang tanpa condong positif/negatif. | Judul berita, ringkasan survei, jadwal kegiatan resmi, thread informatif, atau pertanyaan teknis murni. |

---

## 2. Aturan Kasus Khusus (*Edge Cases*)

1. **Berita faktual dengan kata bernada negatif -> `neutral`**
   - *Contoh:* "Presiden Prabowo geram dengan tingkah koruptor dan memberi batas 100 hari."
   - Meskipun ada kata "geram" dan "koruptor", tweet ini adalah laporan berita faktual tanpa opini penulis -> **`neutral`**.
2. **Sarkasme dan ironi -> ikuti makna sebenarnya (`negative` / `positive`)**
   - *Contoh:* "Aelah pantes komen2 si pro pada 'yaelah baru 100 hari, sabar' 🙂"
   - Emoji `🙂` di sini bernada menyindir -> **`negative`**.
3. **Tweet tidak relevan (*off-topic*) -> tetap isi `is_relevant = 0`**
   - *Contoh:* Tweet tentang idola/musik/bola yang hanya memakai kata "presiden" sebagai perumpamaan (mis. "kebanyakan janji manis kek kampanye presiden").
   - Tandai **`is_relevant = 0`** dan beri `human_label = neutral` (agar bisa difilter saat evaluasi sentimen Presiden).
4. **Sentimen campuran (*mixed*) -> pilih nada yang dominan; jika imbang -> `neutral`**
   - Jika tweet memuji satu program tetapi menutup dengan kritik keras terhadap kebijakan utama, pilih nada kesimpulan utamanya. Jika benar-benar seimbang (50/50), pilih **`neutral`**.
5. **Posisi target sentimen & pembelaan implisit:**
   - Fokus pada sikap penulis terhadap **Presiden / pemerintahannya**, bukan terhadap pihak lain.
   - Jika teks hanya menyalahkan pihak lain (misalnya loyalis/kabinet lama) tanpa pujian atau pembelaan eksplisit ke Presiden -> **`neutral`** (beri catatan `pembelaan implisit`).
   - Jika ada kalimat eksplisit yang membela/memuji Presiden -> **`positive`**. Jika menyalahkan Presiden karena membiarkan mereka -> **`negative`**.

---

## 3. Kolom di Lembar Anotasi (`data/interim/annotation_sheet.csv`)

Lembar anotasi sengaja dibuat **blind** (kolom label bawaan IndoBERT disembunyikan di `data/interim/annotation_key.parquet`) agar tidak memengaruhi penilaian anotator.

- `sample_id`: ID unik sampel (jangan diubah).
- `original_text`: Teks tweet asli sebagai konteks penuh.
- `clean_text`: Teks hasil pembersihan Tahap 3.
- `human_label`: Isi salah satu dari `positive`, `negative`, `neutral` (huruf kecil).
- `is_relevant`: Isi `1` jika relevan dengan Presiden/pemerintahan Indonesia, atau `0` jika *off-topic*.
- `notes`: Opsional, catatan singkat untuk kasus ambigu/sarkasme/berita.

---

## 4. Pemeriksaan Kualitas Anotasi

Setelah lembar anotasi diisi (minimal 100 baris untuk pilot, idealnya 300 baris), jalankan:

```powershell
python src/evaluate_annotation.py
```

Skrip akan menghitung:
- **Exact Agreement (%)** antara `human_label` dan *pseudo-label* IndoBERT bawaan.
- **Cohen's Kappa ($\kappa$)** untuk mengukur kesepakatan di luar faktor kebetulan.
- **Confusion Matrix** (baris = label manusia, kolom = label bawaan) untuk melihat pola kesalahan IndoBERT.
- **Proporsi *off-topic*** (`is_relevant = 0`).
- Ekspor subset terverifikasi ke `data/processed/test_gold.parquet` serta laporan lengkap di `reports/annotation_audit.json`.
