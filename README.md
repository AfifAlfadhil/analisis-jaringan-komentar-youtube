# Analisis Jaringan Komentar YouTube — Spekulasi Pilpres 2029

Pipeline analisis jaringan interaksi (*reply network*), deteksi komunitas diskusi, pemetaan isu/topik, ekstraksi entitas tokoh/partai, analisis sentimen multi-LLM, serta dashboard visualisasi interaktif pada komentar YouTube bertema **Spekulasi Pilpres 2029**.

**Ringkasan hasil akhir di repositori ini:**
- **Dataset:** 56 video, 7.220 komentar mentah → 6.601 komentar bersih untuk sentimen, 5.672 komentar untuk pemetaan isu.
- **Jaringan & Komunitas:** 2.323 pengguna (LCC: 1.238 pengguna, 1.468 interaksi tak berarah), **11 komunitas utama (`C01`–`C11`)** hasil Leiden modularity ($Q = 0{,}846$).
- **Pemetaan Isu:** **9 topik utama** hasil BERTopic (*full-grid tuning*) dengan pelabelan kontrastif LLM + ekstraksi entitas berbasis gazetteer.
- **Analisis Sentimen:** **6.601 komentar** teranotasi melalui voting mayoritas 3 LLM dengan reliabilitas antar-anotator **Fleiss' $\kappa = 0{,}721$** (*Substantial*, kesepakatan 82,7%).

---

## Cara Cepat Melihat Hasil (Tanpa Instalasi)

Seluruh output akhir sudah tersedia di repositori ini. Jika hanya ingin mengeksplorasi hasil:

1. Buka file [`outputs/dashboard.html`](outputs/dashboard.html) langsung di browser (Chrome/Edge/Firefox).
2. Dashboard bersifat **mandiri (*self-contained*, offline, tanpa server)** dengan 6 tab analisis (pindah cepat memakai tombol keyboard `1`–`6`).
3. Pada tab **Jaringan & Komunitas**, graf mendukung **zoom** (scroll), **pan** (drag kanvas), **klik node** untuk fokus *ego-network* & profil pengguna, **klik legenda** untuk menyorot komunitas, serta tombol **Reset**.

---

## Persiapan Lingkungan

### 1. Clone dan buat *virtual environment*

Disarankan menggunakan **Python 3.10–3.12**.

**Windows (PowerShell):**
```powershell
git clone https://github.com/AfifAlfadhil/analisis-jaringan-komentar-youtube.git
cd analisis-jaringan-komentar-youtube
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
git clone https://github.com/AfifAlfadhil/analisis-jaringan-komentar-youtube.git
cd analisis-jaringan-komentar-youtube
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Pasang dependensi

```bash
pip install -r requirements.txt
```

Jika ingin menjalankan ulang **Tahap 7a (BERTopic)**, pasang juga dependensi NLP tambahan (ukuran besar karena menyertakan `torch` & `sentence-transformers`):

```bash
pip install -r requirements-nlp.txt
```

> **Catatan Windows:** jika instalasi `torch` bermasalah atau tidak memakai GPU NVIDIA, pasang versi CPU terlebih dahulu:
> ```bash
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements-nlp.txt
> ```

### 3. Konfigurasi API Key (`.env`)

Salin templat [`.env.example`](.env.example) menjadi `.env` (file `.env` diabaikan oleh Git — jangan pernah di-commit):

```powershell
# Windows (PowerShell)
Copy-Item .env.example .env
```
```bash
# macOS / Linux
cp .env.example .env
```

API key **hanya diperlukan** untuk tahap yang memanggil API eksternal:

| Variabel `.env` | Dipakai pada Tahap | Keterangan |
|---|---|---|
| `YOUTUBE_API_KEY` | Tahap 1 (`collect_data.py`) | Hanya jika ingin *crawl* ulang dari YouTube Data API v3 |
| `TOPIC_LLM_API_KEY` (+ `TOPIC_LLM_MODEL`, `TOPIC_LLM_BASE_URL`) | Tahap 7a (`topic_modeling.py`) | Pelabelan topik BERTopic (Gemini) |
| `ANNOTATOR_1_API_KEY`, `ANNOTATOR_2_BASE_URL` & `ANNOTATOR_2_API_KEY`, `ANNOTATOR_3_API_KEY` | Tahap 8 (`sentiment_analysis.py`) | Anotasi sentimen 3 LLM (Gemini, Cloudflare Llama 3.3 70B, Groq Qwen) |

Tahap **2, 3, 4, 5, 6, 7b, 9, dan 10** berjalan sepenuhnya lokal **tanpa API key**.

---

## Tahapan Pipeline (Tahap 1–10)

| Tahap | Runner | Input Utama | Output Utama | Butuh API? |
|---|---|---|---|---|
| 1 | `scripts/collect_data.py` | YouTube Data API v3 | `data/raw/videos.csv`, `data/raw/comments.csv` | Ya (YouTube) |
| 2 | `scripts/preprocess.py` | `data/raw/` | `data/processed/preprocessing/comments_clean.csv` | Tidak |
| 3 | `scripts/build_graph.py` | `data/raw/` | `data/processed/network_analysis/` | Tidak |
| 4 | `scripts/analyze_network.py` | graf & data mentah | `outputs/network_analysis/` | Tidak |
| 5 | `scripts/detect_communities.py` | graf & data mentah | `outputs/community_detection/` | Tidak |
| 6 | `scripts/join_communities.py` | komentar bersih + komunitas | `data/processed/community_detection/comments_with_community.csv` | Tidak |
| 7a | `scripts/topic_modeling.py` | komentar hasil join | `outputs/topic_extraction/`, `data/processed/topic_extraction/` | Ya (LLM topik) |
| 7b | `scripts/extract_entities.py` | komentar hasil join + gazetteer | `outputs/topic_extraction/entity_*.csv` | Tidak |
| 8 | `scripts/sentiment_analysis.py` | komentar bersih (`keep_sentiment`) | `outputs/sentiment_analysis/`, `data/processed/sentiment_analysis/` | Ya (3 LLM) |
| 9 | `scripts/compare_communities.py` | komunitas + topik + entitas + sentimen | `outputs/community_comparison/` | Tidak |
| 10 | `scripts/build_dashboard.py` | seluruh output tahap 2–9 | `outputs/dashboard.html` | Tidak |

> **Catatan metodologis:** Deteksi komunitas (Tahap 5) dibangun murni dari struktur interaksi *reply* (`penulis reply -> penulis komentar induk`) tanpa menggunakan hasil preprocessing teks, pemetaan isu, ataupun sentimen.

---

## Cara Menjalankan Pipeline

### Opsi A — Menggunakan Orchestrator (`scripts/run_all.py`)

Untuk menjalankan beberapa tahap berurutan (Tahap 2–10):

```bash
python scripts/run_all.py                  # jalankan Tahap 2 sampai 10
python scripts/run_all.py --from 5         # mulai dari Tahap 5 (deteksi komunitas) sampai 10
python scripts/run_all.py --only 7         # hanya Tahap 7a (BERTopic) & 7b (entitas)
python scripts/run_all.py --only 9 10      # hanya perbandingan komunitas & bangun ulang dashboard
```

Jika berhenti karena error di salah satu tahap, perbaiki lalu lanjutkan dengan `--from <nomor_tahap>`.

### Opsi B — Menjalankan Per Tahap Secara Manual

```bash
# Tahap 1 — Pengumpulan data (lewati jika memakai data/raw/ yang sudah tersedia di repo)
python scripts/collect_data.py

# Tahap 2–6 — Preprocessing, graf, SNA, deteksi komunitas, dan join komentar
python scripts/preprocess.py
python scripts/build_graph.py
python scripts/analyze_network.py
python scripts/detect_communities.py
python scripts/join_communities.py

# Tahap 7 — Ekstraksi isu (BERTopic + LLM) dan entitas tokoh/partai
python scripts/topic_modeling.py
python scripts/extract_entities.py

# Tahap 8 — Analisis sentimen 3 LLM (mendukung checkpoint/resume otomatis dari cache)
python scripts/sentiment_analysis.py --pilot           # uji pilot sampel (cek Fleiss' kappa)
python scripts/sentiment_analysis.py                   # full run seluruh komentar
python scripts/sentiment_analysis.py --aggregate-only  # agregasi ulang dari cache tanpa panggil API

# Tahap 9–10 — Perbandingan antar komunitas & bangun ulang dashboard HTML
python scripts/compare_communities.py
python scripts/build_dashboard.py
```

#### Opsi berguna di Tahap 7a & Tahap 8

- **Override label topik manual tanpa *refit* BERTopic:**
  ```bash
  python scripts/topic_modeling.py --apply-labels
  ```
- **Override hyperparameter BERTopic secara manual:**
  ```bash
  python scripts/topic_modeling.py --min-cluster-size 30 --nr-topics 10
  ```
- **Jalankan 1 anotator sentimen tertentu (1, 2, atau 3):**
  ```bash
  python scripts/sentiment_analysis.py --annotator 1
  ```

### Membangun Ulang Dashboard Saja

Setiap kali salah satu output CSV diperbarui atau tampilan di [`src/dashboard/template.html`](src/dashboard/template.html) diubah, bangun ulang file HTML dengan:

```bash
python scripts/build_dashboard.py
```

Skrip hanya membaca hasil yang sudah ada di `outputs/` dan `data/processed/`, lalu menulis ulang [`outputs/dashboard.html`](outputs/dashboard.html). Refresh browser untuk melihat perubahan.

---

## Struktur Direktori

```text
.
├── config.py           Konfigurasi terpusat (path, parameter pipeline, model LLM)
├── .env.example        Templat variabel lingkungan / API key
├── requirements.txt    Dependensi inti (SNA, komunitas, analisis, dashboard)
├── requirements-nlp.txt Dependensi tambahan untuk Tahap 7a (BERTopic & embeddings)
├── resources/          Kamus eksternal (stopword, slang_map, gazetteer tokoh/partai)
├── src/                Modul reusable per tahap + template dashboard HTML
├── scripts/            Runner Tahap 1–10 dan orchestrator run_all.py
├── data/
│   ├── raw/            Data mentah hasil YouTube Data API (videos.csv, comments.csv)
│   └── processed/      Data bersih, edge list, cache LLM, dan data antara per tahap
└── outputs/            Tabel hasil, grafik, file graf (.gexf), dan dashboard.html
```
