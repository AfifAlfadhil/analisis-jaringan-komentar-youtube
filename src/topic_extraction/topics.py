"""Fungsi frekuensi kata, c-TF-IDF, BERTopic + LLM representation bawaan, full-grid tuning otomatis, dan koherensi c_v (gensim)."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

import config
from src.preprocessing.cleaning import TOPIC_STOPWORDS

TOKEN_PATTERN = rf"(?u)\b(?:{'|'.join(config.TOPIC_KEEP_YEARS)}|[a-zA-Z]{{2,}})\b"
REQUIRED_TOPIC_PACKAGES = (
    "bertopic",
    "sentence_transformers",
    "umap",
    "hdbscan",
    "torch",
    "gensim",
    "openai",
)

LLM_SYSTEM_PROMPT = """Anda adalah peneliti ilmu politik dan analisis media sosial berbahasa Indonesia.
Tugas Anda memberi judul topik dan 1 kalimat ringkasan representatif untuk SEMUA topik hasil BERTopic secara bersamaan agar setiap topik memiliki judul yang tajam, spesifik, dan saling membedakan.

Aturan wajib:
1. `topic_label`: judul ringkas 3 sampai 5 kata (Bahasa Indonesia baku, Title Case, tanpa nomor, tanpa tanda kutip).
2. LARANGAN KERAS PENGULANGAN:
   - JANGAN mengulang kata pembuka atau pola generik yang sama di banyak topik (hindari kata "Spekulasi", "Pilpres 2029", "Tokoh Alternatif", "Tokoh Potensial" yang membuat judul tampak seragam).
   - Setiap topik WAJIB menonjolkan sudut pandang/pembeda spesifiknya dibanding topik lain (misalnya: peran partai vs kehendak rakyat, simulasi duet pasangan kandidat, harapan kemajuan negara & dinasti politik, kriteria kualitas/integritas pemimpin, evaluasi petahana & bursa 2029, pemberantasan korupsi, polemik ijazah, kredibilitas survei, atau sindiran/kritik personal).
   - Tidak boleh ada dua topik yang terdengar sinonim atau bertumpang tindih maknanya.
3. `representative_sentence`: tepat 1 kalimat lengkap (12 sampai 24 kata, Bahasa Indonesia baku, objektif & analitis) yang merangkum inti opini utama topik tersebut berdasarkan kata kunci dan contoh komentar.
4. Kembalikan HANYA objek JSON valid tanpa teks di luar JSON dengan format:
{"topics": [{"topic": 0, "topic_label": "...", "representative_sentence": "..."}]}
Pastikan seluruh ID topik input muncul tepat satu kali."""


class _PrecomputedUMAP:
    """Pembungkus koordinat UMAP terhitung agar tuning HDBSCAN/nr_topics tidak mengulang UMAP."""

    def __init__(self, coords: np.ndarray):
        self.coords = coords

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return self.coords

    def fit_transform(self, X, y=None):
        return self.coords


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = str(raw_text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def require_bertopic_dependencies() -> None:
    """Pastikan seluruh pustaka wajib BERTopic + koherensi c_v + OpenAI client terpasang tanpa fallback."""
    missing = [pkg for pkg in REQUIRED_TOPIC_PACKAGES if importlib.util.find_spec(pkg) is None]
    if missing:
        raise RuntimeError(
            "Pustaka wajib BERTopic, koherensi c_v, & LLM representation belum terpasang: "
            f"{', '.join(missing)}. Pasang seluruh paket dengan:\n"
            "    pip install -r requirements-nlp.txt"
        )


def build_llm_representation() -> Dict[str, Any]:
    """Bangun BaseRepresentation BERTopic (1 panggilan batch Gemini agar semua judul topik kontras & unik)."""
    if not config.TOPIC_LLM_API_KEY or "masukkan_api_key" in config.TOPIC_LLM_API_KEY.lower():
        raise EnvironmentError(
            "API key Gemini untuk representation_model BERTopic belum diisi di .env.\n"
            "Salin .env.example menjadi .env lalu isi:\n"
            f"    TOPIC_LLM_MODEL={config.TOPIC_LLM_MODEL}\n"
            f"    TOPIC_LLM_BASE_URL={config.TOPIC_LLM_BASE_URL}\n"
            "    TOPIC_LLM_API_KEY=AIzaSyxxxxxxx"
        )

    import openai
    from bertopic.representation import BaseRepresentation

    client = openai.OpenAI(
        api_key=config.TOPIC_LLM_API_KEY,
        base_url=config.TOPIC_LLM_BASE_URL,
        max_retries=8,
        timeout=90.0,
    )

    class _GeminiContrastiveRepresentation(BaseRepresentation):
        """Representation model bawaan BERTopic yang menamai seluruh topik sekaligus agar tidak mirip."""

        def extract_topics(
            self,
            topic_model,
            documents: pd.DataFrame,
            c_tf_idf,
            topics: Mapping[int, List[Tuple[str, float]]],
        ) -> Mapping[int, List[Tuple[str, float]]]:
            repr_docs_map, _, _, _ = topic_model._extract_representative_docs(
                c_tf_idf, documents, topics, 500, config.TOPIC_LLM_NR_DOCS, None
            )
            valid_ids = sorted(int(tid) for tid in topics.keys() if int(tid) != -1)
            payload_items = []
            for tid in valid_ids:
                kws = [w for w, _ in (topics.get(tid) or [])[: config.TOPIC_TOP_WORDS]]
                samples = [str(d).strip()[:200] for d in (repr_docs_map.get(tid) or [])[: config.TOPIC_LLM_NR_DOCS]]
                payload_items.append({
                    "topic": tid,
                    "keywords": ", ".join(kws),
                    "sample_comments": samples,
                })

            user_prompt = (
                "Bandingkan seluruh topik berikut secara bersamaan, lalu buatkan `topic_label` yang tajam, "
                "ringkas, dan saling kontras (TIDAK mirip satu sama lain) beserta `representative_sentence` "
                "dalam JSON `{\"topics\": [...]}`:\n"
                + json.dumps(payload_items, ensure_ascii=False, indent=2)
            )
            resp = client.chat.completions.create(
                model=config.TOPIC_LLM_MODEL,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": LLM_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            )
            raw_content = str(resp.choices[0].message.content or "").strip()
            parsed = _extract_json_object(raw_content)
            items = parsed.get("topics")
            if not isinstance(items, list):
                raise RuntimeError(f"Output JSON Gemini tidak memuat list 'topics': {raw_content[:300]}")

            updated: Dict[int, List[Tuple[str, float]]] = {}
            for entry in items:
                if not isinstance(entry, dict) or "topic" not in entry:
                    continue
                tid = int(entry["topic"])
                lbl = str(entry.get("topic_label", "")).strip().strip("\"'*- ")
                sent = str(entry.get("representative_sentence", "")).strip().strip("\"' ")
                if tid in valid_ids and lbl and sent:
                    updated[tid] = [(f"{lbl} | {sent}", 1.0)]

            missing = [tid for tid in valid_ids if tid not in updated]
            if missing:
                raise RuntimeError(f"Respons Gemini tidak lengkap untuk topik {missing}: {raw_content[:350]}")
            if -1 in topics:
                updated[-1] = [(config.TOPIC_OUTLIER_LABEL, 1.0)]
            return updated

    # Tanpa kunci "Main" agar representasi utama tetap c-TF-IDF murni (koherensi c_v tidak berubah)
    # sementara aspek "LLM" diisi otomatis oleh BERTopic pada topik final.
    return {"LLM": _GeminiContrastiveRepresentation()}


def parse_llm_topic_aspect(model, topic_id: int) -> Tuple[str, str]:
    """Ekstrak (label_topik, kalimat_representatif) dari aspek 'LLM' bawaan BERTopic."""
    aspect_map = getattr(model, "topic_aspects_", {}).get("LLM", {})
    entries = aspect_map.get(topic_id) or []
    raw = str(entries[0][0]).strip() if entries else ""
    if not raw or raw == "No label returned":
        raise RuntimeError(f"BERTopic LLM representation tidak mengembalikan label valid untuk topik {topic_id}.")
    if "|" in raw:
        label, sentence = raw.split("|", 1)
        label = label.strip().strip("\"'*- ")
        sentence = sentence.strip().strip("\"' ")
    else:
        label = raw.strip().strip("\"'*- ")
        sentence = label
    if not label or not sentence:
        raise RuntimeError(f"Format output LLM tidak lengkap untuk topik {topic_id}: {raw!r}")
    return label, sentence


def _set_seeds(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def term_frequency(
    docs: Sequence[str],
    ngram: int,
    top: int = 50,
    min_df: int = 3,
) -> pd.DataFrame:
    vectorizer = CountVectorizer(
        ngram_range=(ngram, ngram),
        min_df=min_df,
        stop_words=list(TOPIC_STOPWORDS),
        token_pattern=TOKEN_PATTERN,
    )
    matrix = vectorizer.fit_transform(docs)
    frequency = np.asarray(matrix.sum(axis=0)).ravel()
    comment_count = np.asarray((matrix > 0).sum(axis=0)).ravel()
    return (
        pd.DataFrame({
            "term": vectorizer.get_feature_names_out(),
            "frequency": frequency,
            "n_comments": comment_count,
            "ngram": ngram,
        })
        .sort_values("frequency", ascending=False)
        .head(top)
        .reset_index(drop=True)
    )


def ctfidf_by_class(
    docs: Sequence[str],
    classes: Sequence[str],
    top: int = 10,
    min_df: int = 3,
) -> pd.DataFrame:
    data = pd.DataFrame({"doc": list(docs), "community_id": list(classes)})
    joined = data.groupby("community_id")["doc"].apply(" ".join)
    comment_counts = data.groupby("community_id").size()

    vectorizer = CountVectorizer(
        stop_words=list(TOPIC_STOPWORDS),
        token_pattern=TOKEN_PATTERN,
    )
    vectorizer.fit(data["doc"])
    document_matrix = vectorizer.transform(data["doc"])
    class_matrix = vectorizer.transform(joined.values).toarray().astype(float)
    document_counts = np.asarray((document_matrix > 0).sum(axis=0)).ravel()
    keep = document_counts >= min_df
    class_matrix = class_matrix[:, keep]
    terms = vectorizer.get_feature_names_out()[keep]
    document_counts = document_counts[keep]

    tf = class_matrix / np.maximum(class_matrix.sum(axis=1, keepdims=True), 1)
    average_words = class_matrix.sum() / max(len(class_matrix), 1)
    idf = np.log(1 + average_words / np.maximum(class_matrix.sum(axis=0), 1))
    scores = tf * idf

    rows = []
    for row_index, community_id in enumerate(joined.index):
        for rank, term_index in enumerate(np.argsort(-scores[row_index])[:top], 1):
            if class_matrix[row_index, term_index] == 0:
                break
            rows.append({
                "community_id": community_id,
                "rank": rank,
                "term": terms[term_index],
                "ctfidf": scores[row_index, term_index],
                "count_in_community": int(class_matrix[row_index, term_index]),
                "n_comments_overall": int(document_counts[term_index]),
                "n_comments_community": int(comment_counts[community_id]),
            })
    return pd.DataFrame(rows)


def cached_embeddings(
    texts: Sequence[str],
    ids: Sequence[str],
    model_name: str,
    cache_dir: Path,
    seed: int = config.TOPIC_SEED,
):
    """Hitung atau muat cache embedding semantik; bebaskan RAM model transformer setelah selesai."""
    digest_payload = "|".join(ids) + "||" + "|".join(str(t) for t in texts) + "||" + model_name
    key = hashlib.md5(digest_payload.encode("utf-8")).hexdigest()[:12]
    path = cache_dir / f"embeddings_{key}.npy"
    if path.exists():
        return None, np.asarray(np.load(path), dtype=np.float32)

    from sentence_transformers import SentenceTransformer

    _set_seeds(seed)
    model = SentenceTransformer(model_name)
    embeddings = np.asarray(
        model.encode(
            list(texts),
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        ),
        dtype=np.float32,
    )
    np.save(path, embeddings)
    del model
    gc.collect()
    return None, embeddings


def reduce_embeddings_umap(
    embeddings: np.ndarray,
    seed: int = config.TOPIC_SEED,
    cache_dir: Path = config.TOPIC_PROCESSED_DIR,
) -> np.ndarray:
    """Reduksi dimensi embedding satu kali dengan UMAP (ter-cache untuk reproduktibilitas & kecepatan)."""
    emb = np.asarray(embeddings, dtype=np.float32)
    h = hashlib.md5()
    h.update(emb.tobytes())
    h.update(
        f"|{config.TOPIC_UMAP_N_NEIGHBORS}|{config.TOPIC_UMAP_N_COMPONENTS}|"
        f"{config.TOPIC_UMAP_MIN_DIST}|{config.TOPIC_UMAP_METRIC}|{seed}".encode("utf-8")
    )
    cache_path = cache_dir / f"umap_{h.hexdigest()[:12]}.npy"
    if cache_path.exists():
        return np.asarray(np.load(cache_path), dtype=np.float32)

    from umap import UMAP

    _set_seeds(seed)
    reducer = UMAP(
        n_neighbors=config.TOPIC_UMAP_N_NEIGHBORS,
        n_components=config.TOPIC_UMAP_N_COMPONENTS,
        min_dist=config.TOPIC_UMAP_MIN_DIST,
        metric=config.TOPIC_UMAP_METRIC,
        low_memory=True,
        random_state=seed,
    )
    coords = np.asarray(reducer.fit_transform(emb), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, coords)
    return coords


def fit_bertopic(
    docs: List[str],
    embeddings: np.ndarray,
    embedding_model,
    min_topic_size: int = config.TOPIC_MIN_TOPIC_SIZE,
    nr_topics: int | str | None = config.TOPIC_NR_TOPICS,
    seed: int = config.TOPIC_SEED,
    top_n_words: int = config.TOPIC_TOP_WORDS,
    umap_embeddings: np.ndarray | None = None,
    representation_model: Any = None,
    verbose: bool = True,
):
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from umap import UMAP

    _set_seeds(seed)
    umap_model = (
        _PrecomputedUMAP(umap_embeddings)
        if umap_embeddings is not None
        else UMAP(
            n_neighbors=config.TOPIC_UMAP_N_NEIGHBORS,
            n_components=config.TOPIC_UMAP_N_COMPONENTS,
            min_dist=config.TOPIC_UMAP_MIN_DIST,
            metric=config.TOPIC_UMAP_METRIC,
            low_memory=True,
            random_state=seed,
        )
    )
    model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=HDBSCAN(
            min_cluster_size=min_topic_size,
            metric=config.TOPIC_HDBSCAN_METRIC,
            cluster_selection_method=config.TOPIC_HDBSCAN_SELECTION_METHOD,
            prediction_data=True,
        ),
        vectorizer_model=CountVectorizer(
            ngram_range=config.TOPIC_VECTORIZER_NGRAM_RANGE,
            min_df=config.TOPIC_VECTORIZER_MIN_DF,
            stop_words=list(TOPIC_STOPWORDS),
            token_pattern=TOKEN_PATTERN,
        ),
        representation_model=representation_model,
        top_n_words=top_n_words,
        nr_topics=nr_topics,
        calculate_probabilities=False,
        verbose=verbose,
    )
    topics, probabilities = model.fit_transform(docs, embeddings=embeddings)
    return model, list(topics), probabilities


def _doc_tokens_with_bigrams(doc: str) -> List[str]:
    """Tokenisasi unigram + bigram agar kata kunci 2-kata dari BERTopic terhitung di koherensi c_v."""
    unigrams = [tok for tok in str(doc or "").split() if tok not in TOPIC_STOPWORDS]
    bigrams = [f"{unigrams[i]} {unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams


def topic_coherence(
    model,
    docs: List[str],
    topic_ids: List[int],
    top_n: int = config.TOPIC_TOP_WORDS,
    tokens_ngram: List[List[str]] | None = None,
    dictionary=None,
) -> Dict[int, float]:
    """Hitung skor koherensi c_v per topik menggunakan Gensim CoherenceModel."""
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel

    if tokens_ngram is None:
        tokens_ngram = [_doc_tokens_with_bigrams(doc) for doc in docs]
    if dictionary is None:
        dictionary = Dictionary(tokens_ngram)

    kept_ids: List[int] = []
    kept_words: List[List[str]] = []
    for topic_id in topic_ids:
        entries = model.get_topic(topic_id) or []
        twords = [word for word, _ in entries[:top_n] if word in dictionary.token2id]
        if len(twords) >= 2:
            kept_ids.append(topic_id)
            kept_words.append(twords)

    if not kept_words:
        return {}

    cm = CoherenceModel(
        topics=kept_words,
        texts=tokens_ngram,
        dictionary=dictionary,
        coherence="c_v",
        processes=1,
    )
    return dict(zip(kept_ids, cm.get_coherence_per_topic()))


def topic_diversity(model, topic_ids: Sequence[int], top_n: int = config.TOPIC_TOP_WORDS) -> float:
    """Proporsi kata unik di antara seluruh top-N kata kunci antar topik valid (Dieng et al., 2020)."""
    all_words: List[str] = []
    for tid in topic_ids:
        entries = model.get_topic(tid) or []
        all_words.extend(w for w, _ in entries[:top_n])
    if not all_words:
        return float("nan")
    return float(len(set(all_words)) / len(all_words))


def tune_bertopic_grid(
    docs: List[str],
    embeddings: np.ndarray,
    embedding_model,
    umap_embeddings: np.ndarray,
    min_cluster_sizes: Sequence[int] = config.TOPIC_TUNING_MIN_CLUSTER_SIZES,
    nr_topics_grid: Sequence[int | str] = config.TOPIC_TUNING_NR_TOPICS,
    seed: int = config.TOPIC_SEED,
    top_n_words: int = config.TOPIC_TOP_WORDS,
) -> pd.DataFrame:
    """Full-grid tuning min_cluster_size x nr_topics dengan evaluasi koherensi c_v, topic diversity, dan outlier."""
    from gensim.corpora import Dictionary

    tokens_ngram = [_doc_tokens_with_bigrams(doc) for doc in docs]
    dictionary = Dictionary(tokens_ngram)

    rows = []
    for mcs in min_cluster_sizes:
        for nr in nr_topics_grid:
            model, t_ids, _ = fit_bertopic(
                docs,
                embeddings,
                embedding_model,
                min_topic_size=int(mcs),
                nr_topics=nr,
                seed=seed,
                top_n_words=top_n_words,
                umap_embeddings=umap_embeddings,
                representation_model=None,
                verbose=False,
            )
            info = model.get_topic_info()
            valid = [int(t) for t in info["Topic"] if int(t) != -1]
            coh = topic_coherence(
                model,
                docs,
                valid,
                top_n=top_n_words,
                tokens_ngram=tokens_ngram,
                dictionary=dictionary,
            )
            cv_vals = [v for v in coh.values() if not np.isnan(v)]
            out_n = int(sum(1 for x in t_ids if x == -1))
            out_share = out_n / max(len(docs), 1)
            div = topic_diversity(model, valid, top_n=top_n_words)
            rows.append({
                "min_cluster_size": int(mcs),
                "nr_topics_target": str(nr),
                "n_topics_valid": len(valid),
                "n_outliers": out_n,
                "outlier_share": round(out_share, 4),
                "coverage": round(1.0 - out_share, 4),
                "coherence_c_v_mean": round(float(np.mean(cv_vals)), 4) if cv_vals else np.nan,
                "coherence_c_v_median": round(float(np.median(cv_vals)), 4) if cv_vals else np.nan,
                "coherence_c_v_min": round(float(np.min(cv_vals)), 4) if cv_vals else np.nan,
                "coherence_c_v_max": round(float(np.max(cv_vals)), 4) if cv_vals else np.nan,
                "topic_diversity": round(div, 4) if not np.isnan(div) else np.nan,
            })
            del model
            gc.collect()
    return pd.DataFrame(rows)


def _minmax(series: pd.Series) -> pd.Series:
    lo, hi = float(series.min()), float(series.max())
    if hi - lo < 1e-12:
        return pd.Series(1.0, index=series.index)
    return (series - lo) / (hi - lo)


def select_best_tuning_config(
    tuning_df: pd.DataFrame,
    min_topics: int = config.TOPIC_AUTO_MIN_TOPICS,
    max_topics: int = config.TOPIC_AUTO_MAX_TOPICS,
    min_coherence: float = config.TOPIC_AUTO_MIN_COHERENCE,
    weights: Dict[str, float] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Pilih konfigurasi terbaik secara otomatis dari full-grid tuning berdasarkan skor komposit multi-kriteria."""
    w = weights or config.TOPIC_AUTO_SCORE_WEIGHTS
    df = tuning_df.copy()
    if "coverage" not in df.columns:
        df["coverage"] = (1.0 - df["outlier_share"]).round(4)

    feasible_mask = (
        df["n_topics_valid"].between(min_topics, max_topics)
        & df["coherence_c_v_min"].ge(min_coherence)
        & df["coherence_c_v_mean"].notna()
        & df["topic_diversity"].notna()
    )
    criterion_label = f"best_composite_{min_topics}_to_{max_topics}_cvmin_{min_coherence:.2f}"
    if not feasible_mask.any():
        feasible_mask = (
            df["n_topics_valid"].between(min_topics, 20)
            & df["coherence_c_v_mean"].notna()
            & df["topic_diversity"].notna()
        )
        criterion_label = f"best_composite_{min_topics}_to_20"
    if not feasible_mask.any():
        feasible_mask = df["coherence_c_v_mean"].notna()
        criterion_label = "best_composite_all"

    df["feasible"] = feasible_mask
    df["selection_score"] = np.nan
    feas = df.loc[feasible_mask]
    score = (
        float(w.get("coherence_c_v_mean", 0.50)) * _minmax(feas["coherence_c_v_mean"])
        + float(w.get("topic_diversity", 0.30)) * _minmax(feas["topic_diversity"])
        + float(w.get("coverage", 0.20)) * _minmax(feas["coverage"])
    )
    df.loc[feasible_mask, "selection_score"] = score.round(4)

    best_idx = (
        df.loc[feasible_mask]
        .sort_values(
            ["selection_score", "coherence_c_v_mean", "coherence_c_v_min", "topic_diversity"],
            ascending=[False, False, False, False],
        )
        .index[0]
    )
    df["selected"] = False
    df.loc[best_idx, "selected"] = True

    win = df.loc[best_idx]
    nr_raw = str(win["nr_topics_target"])
    nr_val: int | str = nr_raw if nr_raw == "auto" else int(nr_raw)
    winner = {
        "criterion": criterion_label,
        "min_cluster_size": int(win["min_cluster_size"]),
        "nr_topics": nr_val,
        "n_topics_valid": int(win["n_topics_valid"]),
        "selection_score": float(win["selection_score"]),
        "coherence_c_v_mean": float(win["coherence_c_v_mean"]),
        "coherence_c_v_min": float(win["coherence_c_v_min"]),
        "topic_diversity": float(win["topic_diversity"]),
        "outlier_share": float(win["outlier_share"]),
    }

    summary_rows = []
    for crit, subset, sort_cols, asc in [
        (criterion_label, df.loc[[best_idx]], ["selection_score"], [False]),
        ("best_coherence_c_v_mean", df, ["coherence_c_v_mean", "topic_diversity"], [False, False]),
        ("best_topic_diversity", df, ["topic_diversity", "coherence_c_v_mean"], [False, False]),
        ("lowest_outlier_share", df, ["outlier_share", "coherence_c_v_mean"], [True, False]),
    ]:
        row = subset.sort_values(sort_cols, ascending=asc).head(1).copy()
        row.insert(0, "selection_criterion", crit)
        summary_rows.append(row)
    best_summary = pd.concat(summary_rows, ignore_index=True)
    return df, best_summary, winner


def representative_comments(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    topic_ids: Sequence[int],
    labels: Dict[int, str],
    per_topic: int = config.TOPIC_REPRESENTATIVE_PER_TOPIC,
) -> pd.DataFrame:
    """Pilih sampel komentar paling representatif per topik berdasarkan kedekatan kosinus ke centroid."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit_emb = embeddings / np.maximum(norms, 1e-12)
    topic_arr = np.asarray(topic_ids)

    rows = []
    for tid in sorted(set(int(t) for t in topic_arr)):
        mask = np.where(topic_arr == tid)[0]
        if len(mask) == 0:
            continue
        sub_emb = unit_emb[mask]
        centroid = sub_emb.mean(axis=0)
        c_norm = np.linalg.norm(centroid)
        if c_norm > 1e-12:
            sims = sub_emb @ (centroid / c_norm)
        else:
            sims = np.zeros(len(mask))

        order = np.argsort(-sims)[:per_topic]
        for rank, local_idx in enumerate(order, 1):
            row_idx = int(mask[local_idx])
            rec = df.iloc[row_idx]
            rows.append({
                "topic": tid,
                "topic_label": labels.get(tid, str(tid)),
                "rank": rank,
                "cosine_to_centroid": round(float(sims[local_idx]), 4),
                "comment_id": rec["comment_id"],
                "video_id": rec["video_id"],
                "community_id": rec["community_id"],
                "like_count": rec["like_count"] if "like_count" in df.columns else 0,
                "text_light": rec["text_light"],
                "text_original": rec["text"] if "text" in df.columns else rec["text_light"],
            })
    return pd.DataFrame(rows)


def apply_or_init_label_mapping(
    topic_df: pd.DataFrame,
    mapping_path: Path,
) -> Tuple[pd.DataFrame, bool]:
    """Terapkan pemetaan label & tema manual bila tersedia dan cocok; selain itu buat templatnya."""
    if mapping_path.exists():
        manual = pd.read_csv(mapping_path, encoding="utf-8-sig")
        req = {"topic", "topic_label", "theme"}
        if req.issubset(manual.columns):
            manual["topic"] = manual["topic"].astype(int)
            current_ids = set(topic_df["topic"].astype(int))
            mapped_ids = set(manual["topic"])
            if current_ids == mapped_ids:
                m = manual.set_index("topic")
                out = topic_df.copy()
                out["label"] = out["topic"].map(
                    lambda t: str(m.loc[t, "topic_label"]).strip()
                    or out.loc[out["topic"] == t, "label_auto"].iloc[0]
                )
                out["theme"] = out["topic"].map(
                    lambda t: str(m.loc[t, "theme"]).strip()
                    or out.loc[out["topic"] == t, "label"].iloc[0]
                )
                return out, True

    out = topic_df.copy()
    out["label"] = out["label_auto"]
    out["theme"] = out["label_auto"]
    cols = ["topic", "label_auto", "n_comments", "keywords", "coherence_c_v"]
    if "representative_sentence" in out.columns:
        cols.append("representative_sentence")
    template = out[cols].copy()
    template["topic_label"] = out["label_auto"]
    template["theme"] = out["label_auto"]
    template["validation_notes"] = ""
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(mapping_path, index=False, encoding="utf-8-sig")
    return out, False
