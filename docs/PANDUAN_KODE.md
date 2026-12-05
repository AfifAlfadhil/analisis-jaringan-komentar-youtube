# Panduan Kode

Runner resmi berada di `scripts/`. Wrapper dengan nama sama di root tidak
dipertahankan agar tidak ada dua cara menjalankan tahap yang sama.

## Urutan tahap

1. `python scripts/collect_data.py`
2. `python scripts/preprocess.py`
3. `python scripts/build_graph.py`
4. `python scripts/analyze_network.py`
5. `python scripts/detect_communities.py`
6. `python scripts/join_communities.py`
7. `python scripts/topic_modeling.py`
8. `python scripts/extract_entities.py`
9. `python scripts/sentiment_analysis.py`
10. `python scripts/compare_communities.py`

Tahap 5 dapat dijalankan mandiri setelah graf tersedia. Tahap 7, 8, dan 9
dapat dijalankan terpisah setelah tahap join selesai.

## Ekstraksi isu

`topic_modeling.py` memakai:

- **BERTopic** sebagai metode utama untuk mengelompokkan komentar menjadi
  topik.
- c-TF-IDF sebagai komponen internal BERTopic untuk membentuk kata kunci
  representatif, bukan sebagai metode topik kedua.
- `topics.csv`, `comment_topics.csv`, dan `topic_by_community.csv` sebagai
  hasil topik.

Jika hanya ingin memeriksa kata kunci tanpa menjalankan model:

```bash
python scripts/topic_modeling.py --no-bertopic
```

## Sentimen

Rancangan metodologi final menggunakan tiga LLM sebagai anotator independen
untuk memberi label `positif`, `netral`, dan `negatif`. Kesepakatan anotator
akan dihitung menggunakan Fleiss' kappa dengan target minimal `0,85`.
Majority vote baru digunakan setelah agreement dilaporkan.

Kode aktif saat ini masih menggunakan classifier berbasis leksikon. Kode
tersebut belum diubah menjadi pipeline anotasi LLM. Rincian rancangan,
codebook, metadata anotasi, validasi, dan penanganan disagreement tersedia di
`docs/alur_penelitian_final.md`.

## Dashboard

`dashboard.py` hanya membaca CSV dan GraphML dari `data/processed/` serta
`outputs/`. Tidak ada pemrosesan data atau pemanggilan model di dalamnya.

## Data privat

`data/processed/network_analysis/author_map.csv` memetakan ID anonim ke channel asli. File ini
tidak boleh dipublikasikan.
