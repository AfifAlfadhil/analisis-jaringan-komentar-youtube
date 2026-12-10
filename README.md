# Analisis Komentar YouTube

Pipeline ini menganalisis jaringan reply, komunitas diskusi, isu, dan sentimen
komentar YouTube. Setiap tahap memiliki runner sendiri di `scripts/`.

## Tahap dan input-output

| Tahap | Runner | Input | Output |
|---|---|---|---|
| Pengumpulan | `scripts/collect_data.py` | YouTube Data API | `data/raw/` |
| Preprocessing | `scripts/preprocess.py` | raw comments | `data/processed/preprocessing/` |
| Graf dan SNA | `scripts/build_graph.py`, `scripts/analyze_network.py` | raw comments, videos | `data/processed/network_analysis/`, `outputs/network_analysis/` |
| Community detection | `scripts/detect_communities.py` | graph, raw comments, videos | `outputs/community_detection/` |
| Join | `scripts/join_communities.py` | cleaned comments, assignment komunitas | `data/processed/community_detection/` |
| Ekstraksi isu | `scripts/topic_modeling.py` | komentar hasil join | `outputs/topic_extraction/`, `data/processed/topic_extraction/` |
| Ekstraksi entitas | `scripts/extract_entities.py` | komentar hasil join | `outputs/topic_extraction/` |
| Sentimen | `scripts/sentiment_analysis.py` | komentar hasil join | `outputs/sentiment_analysis/`, `data/processed/sentiment_analysis/` |
| Perbandingan | `scripts/compare_communities.py` | hasil sentimen, isu, dan entitas | `outputs/community_comparison/` |

Community detection tidak memakai hasil preprocessing teks, isu, atau sentimen.
Tahap tersebut hanya memakai hubungan reply `penulis reply -> penulis komentar
induk`.

## Menjalankan

```bash
pip install -r requirements.txt
python scripts/collect_data.py
python scripts/preprocess.py
python scripts/build_graph.py
python scripts/analyze_network.py
python scripts/detect_communities.py
python scripts/join_communities.py
python scripts/topic_modeling.py
python scripts/extract_entities.py
python scripts/sentiment_analysis.py --pilot   # uji 150 komentar (Fleiss' kappa)
python scripts/sentiment_analysis.py           # 3 LLM, seluruh komentar (bisa dilanjutkan bila terhenti)
python scripts/compare_communities.py
```

BERTopic digunakan untuk ekstraksi isu/topik. Pasang `requirements-nlp.txt`
sebelum menjalankan `scripts/topic_modeling.py`. Opsi `--no-bertopic` hanya
menjalankan ringkasan kata kunci c-TF-IDF.

Dashboard berupa satu file HTML statis (tanpa Streamlit, tanpa server). Skrip
hanya membaca output yang sudah dibuat, lalu menulis `outputs/dashboard.html`
yang bisa dibuka langsung di browser (offline):

```bash
python scripts/build_dashboard.py
```

Bagian sentimen otomatis muncul setelah anotasi 3 LLM selesai. Tampilan diatur
di `src/dashboard/template.html`.

Sumber label sentimen di dashboard: `sentiment_predictions.csv` (voting 3 LLM) bila sudah
berisi minimal 2 kategori. Selama belum, dashboard memakai cadangan
`data/processed/sentiment_analysis/sentiment_predictions_lexicon.csv` (baseline leksikon,
diambil dari commit `0582dac`) dan menandainya "leksikon". Begitu hasil 3 LLM lengkap,
dashboard otomatis beralih tanpa perlu mengubah apa pun.

Dashboard dirancang **satu layar tanpa scroll** (diuji di 1280×720 sampai 1920×1080).
Isi yang panjang memakai toggle, paging, atau Top-N di dalam kartu. Di layar kecil
(HP) tampilan otomatis kembali bisa di-scroll. Tombol `1`–`6` berpindah tab.

## Struktur

```text
src/       fungsi reusable per tahap
scripts/   runner tahap
data/raw/  data sumber
data/processed/  data antara
outputs/   hasil analisis dan graf
docs/      proposal dan panduan
```

Alur metodologi penelitian dan rancangan final anotasi sentimen tersedia di
[`docs/alur_penelitian_final.md`](docs/alur_penelitian_final.md).
