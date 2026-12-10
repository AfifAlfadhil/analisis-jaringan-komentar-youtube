# Arsip skenario anotasi sentimen

## Skenario 0: prompt awal (hanya pilot)
`skenario_0_prompt_awal_pilot/`. Label pilot 150 komentar (Llama, Qwen) dengan prompt paling awal.
Contoh kalibrasi prompt ini sebagian diambil dari sampel pilot itu sendiri, sehingga nilai pilotnya
(Cohen's kappa Llama-Qwen 0,754) terlalu optimis. Tidak dipakai untuk analisis.

## Skenario 1: prompt revisi pertama, full run (selesai 10-12-2026)
`skenario_1_kappa_0721/`

| | |
|---|---|
| Anotator | Gemini 3.6 Flash, Llama 3.3 70B (Cloudflare), Qwen 3.8 27B (Groq) |
| Komentar | 6.601 (keep_sentiment = True) |
| Fleiss' kappa | **0,7214** (Substantial), persentase sepakat 82,66% |
| Cohen's kappa | Gemini-Llama 0,695 · Gemini-Qwen 0,757 · Llama-Qwen 0,721 |
| Pola | 3-0: 74,7% · 2-1: 24,1% · 1-1-1: 1,2% |
| Label akhir (voting) | positif 35,1% · netral 17,1% · negatif 47,8% |
| Uji permutasi dalam video | p = 0,020 (signifikan) |
| Sampel validasi 500 (berstrata) | Fleiss' kappa 0,707 |

Perubahan prompt dibanding skenario 0: penilaian sikap (bukan nada), aturan sikap dominan untuk komentar
campuran, aturan komentar pendek, contoh kalibrasi rekaan (tidak diambil dari dataset).

Sumber ketidaksepakatan terbesar: 216 dari 4.200 komentar dilabeli "netral" oleh Llama padahal Gemini dan
Qwen sepakat "negatif" (ejekan ringan, menyuruh tokoh mundur, "amit-amit", kritik berbentuk nasihat).
Doa/aamiin umum juga dilabeli berbeda-beda (positif vs netral).

Isi folder:
- `llm_cache/`: label per anotator (6.601 baris masing-masing)
- `sentiment_analysis/`: `sentiment_predictions.csv` (voting) dan `sentiment_agreement.csv`
- `community_comparison/`: hasil Tahap 9 dengan label skenario 1
- `sampel_500/`: hasil sampel validasi 500
- `prompt_skenario_1.txt`, `llm_annotator_skenario_1.py`: prompt dan kode yang dipakai
- `dashboard_skenario_1.html`: dashboard dengan hasil skenario 1

### Mengembalikan skenario 1 sebagai hasil aktif
```powershell
copy arsip\skenario_1_kappa_0721\llm_cache\*.csv data\processed\sentiment_analysis\llm_cache\
copy arsip\skenario_1_kappa_0721\llm_annotator_skenario_1.py src\sentiment_analysis\llm_annotator.py
python scripts/sentiment_analysis.py --aggregate-only
python scripts/run_all.py --from 9
```

## Skenario 2: perbaikan batas netral/negatif (sedang dicoba)
Lihat komentar "Revisi skenario 2" di `src/sentiment_analysis/llm_annotator.py`.

Perubahan prompt skenario 2 dibanding skenario 1:
1. Prinsip D: kritik tidak harus kasar; nada santai/bercanda tetap negatif bila isinya meremehkan/menolak.
2. Urutan keputusan (negatif -> positif -> netral); bila ragu netral vs negatif karena nada sinis -> negatif.
3. Bentuk negatif halus dibuat eksplisit: ejekan ringan, menyuruh tokoh mundur/istirahat, "amit-amit",
   kritik berbentuk nasihat/tuntutan.
4. Doa/aamiin dalam diskusi -> positif (kecuali isinya kritik).
5. Nomor/nama tokoh saja tanpa kata pilihan/dukungan -> netral, karena anotasi hanya berbasis teks tanpa
   konteks video; dengan kata pilihan/dukungan -> positif.
Contoh kalibrasi baru seluruhnya kalimat rekaan (tidak sama dengan komentar di dataset).
Rencana: skenario 2 dijadikan revisi codebook terakhir; hasilnya dilaporkan apa adanya bersama skenario 1.

### Hasil uji skenario 2 (sampel berstrata 418 komentar; Qwen baru 340)
Dibandingkan pada 340 komentar yang sama dengan label skenario 1:

| | Skenario 1 | Skenario 2 |
|---|---|---|
| Fleiss' kappa | 0,719 | 0,704 |
| Persentase sepakat | 82,8% | 82,2% |
| Gemini-Llama | 0,706 | 0,640 |
| Gemini-Qwen | 0,748 | 0,770 |
| Llama-Qwen | 0,702 | 0,706 |

Kesimpulan: tidak ada perbaikan (selisih masih dalam variasi acak untuk n = 340). Prompt yang lebih
panjang membuat Llama lebih sering memilih "netral" (49 -> 58 dari 340). Disimpan di `skenario_2_uji_sampel/`.

## Skenario 3: prompt ringkas (sedang dicoba)
Definisi tiga label dibuat singkat dan sama untuk ketiga model; aturan "bila ragu pilih negatif" dan daftar
aturan panjang dihapus; 13 contoh rekaan yang seimbang. Panjang prompt ±1.900 karakter (skenario 2 ±6.200).
Diuji pada sampel yang sama (`data/processed/sentiment_analysis/sentiment_sample_ids.csv`, 418 komentar).

### Skenario 3: prompt ringkas (uji sampel selesai)
Diuji pada sampel berstrata 418 komentar (folder `skenario_3_uji_sampel_tidak_selesai/`; nama folder lama,
isinya sudah lengkap 418 x 3 anotator). Perbandingan pada komentar yang sama:

| | Skenario 1 | Skenario 2 (n=340) | Skenario 3 |
|---|---|---|---|
| Fleiss' kappa | 0,697 | 0,704 | 0,705 |
| Persentase sepakat | 81,4% | 82,2% | 82,1% |
| Gemini-Llama | 0,680 | 0,640 | 0,652 |
| Gemini-Qwen | 0,736 | 0,770 | 0,741 |
| Llama-Qwen | 0,676 | 0,706 | 0,725 |

Kesimpulan: tiga versi prompt menghasilkan kappa yang praktis sama (selisih <= 0,01, di dalam variasi acak
untuk n = 418). Batas reliabilitas berasal dari komentar yang memang ambigu, bukan dari rumusan prompt.

Ukuran tambahan (label skenario 1, 6.601 komentar): Krippendorff's alpha nominal 0,721 (= Fleiss),
alpha ordinal 0,810 (95% CI 0,799-0,820), karena skala sentimen berurutan (negatif < netral < positif).

### Uji pengganti anotator 2: gpt-oss-120b (OpenAI) menggantikan Llama 3.3 70B
Prompt skenario 1; Gemini & Qwen memakai label skenario 1; sampel 418 yang sama.

| | Gemini + Llama + Qwen | Gemini + gpt-oss + Qwen |
|---|---|---|
| Fleiss' kappa | 0,697 | 0,657 |
| Persentase sepakat | 81,4% | 78,4% |
| Kappa dengan Gemini | 0,680 | 0,583 |
| Kappa dengan Qwen | 0,676 | 0,663 |
| Label netral (dari 418) | 66 | 124 |

Secara teknis berjalan lancar, tetapi gpt-oss jauh lebih sering memilih "netral" sehingga kappa turun.
Anotator 2 tetap Llama. Hasil uji: `uji_ganti_llama_gpt_oss_120b/`.

## KEPUTUSAN AKHIR
Hasil final memakai **skenario 1** (Fleiss' kappa 0,721, Substantial; persentase sepakat 82,7%).
Label, hasil perbandingan antar komunitas, dan dashboard aktif adalah hasil skenario 1.
Prompt di `src/sentiment_analysis/llm_annotator.py` dan anotator di `config.py` sudah kembali ke skenario 1 (Gemini, Llama 3.3 70B, Qwen).
Target kappa >= 0,85 pada proposal tidak tercapai; perlu dibahas dan dilaporkan sebagai keterbatasan.
