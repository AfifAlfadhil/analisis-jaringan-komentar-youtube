"""Pemetaan isu dengan c-TF-IDF, BERTopic + LLM representation bawaan, dan full-grid tuning otomatis (BAB III 3.8 Proposal).

Penggunaan:
    python scripts/topic_modeling.py                          # full-grid tuning + pemenang otomatis + label LLM bawaan BERTopic
    python scripts/topic_modeling.py --min-cluster-size 30 --nr-topics 10   # override manual parameter final
    python scripts/topic_modeling.py --apply-labels           # terapkan label & tema manual tanpa refit BERTopic
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src.common import plots
from src.topic_extraction import topics as tp


def _build_community_distribution(
    df: pd.DataFrame,
    group_cols: list[str],
    label_col: str,
) -> pd.DataFrame:
    """Hitung distribusi topik/tema per komunitas lengkap dengan proporsi dan lift."""
    order = {
        cid: idx for idx, cid in enumerate(plots.community_order(df["community_id"].unique()))
    }
    by_comm = (
        df.groupby(["community_id"] + group_cols, dropna=False)
        .size()
        .rename("n_comments")
        .reset_index()
    )
    comm_totals = by_comm.groupby("community_id")["n_comments"].transform("sum")
    by_comm["share_in_community"] = by_comm["n_comments"] / np.maximum(comm_totals, 1)

    overall_share = df.groupby(label_col).size() / max(len(df), 1)
    by_comm["share_overall"] = by_comm[label_col].map(overall_share)
    by_comm["lift"] = by_comm["share_in_community"] / np.maximum(by_comm["share_overall"], 1e-12)
    by_comm = by_comm.sort_values(
        ["community_id", "n_comments"],
        ascending=[True, False],
        key=lambda s: s.map(order) if s.name == "community_id" else s,
    ).reset_index(drop=True)
    return by_comm


def _plot_tuning_tradeoff(tuning_df: pd.DataFrame, out_path: Path) -> None:
    """Plot perbandingan koherensi c_v & topic diversity pada full-grid min_cluster_size x nr_topics."""
    num_df = tuning_df[tuning_df["nr_topics_target"] != "auto"].copy()
    if num_df.empty:
        return
    num_df["nr_num"] = num_df["nr_topics_target"].astype(int)

    sel_all = tuning_df[tuning_df["selected"]]
    chosen_mcs = int(sel_all.iloc[0]["min_cluster_size"]) if not sel_all.empty else config.TOPIC_MIN_TOPIC_SIZE

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    palette = ["#94A3B8", "#1D4ED8", "#0F766E", "#B45309"]

    ax1, ax2 = axes
    for idx, mcs in enumerate(sorted(num_df["min_cluster_size"].unique())):
        sub = num_df[num_df["min_cluster_size"] == mcs].sort_values("nr_num")
        color = palette[idx % len(palette)]
        lw = 2.4 if mcs == chosen_mcs else 1.5
        ax1.plot(
            sub["n_topics_valid"],
            sub["coherence_c_v_mean"],
            marker="o",
            linewidth=lw,
            color=color,
            label=f"min_cluster_size={mcs}",
        )
        ax2.plot(
            sub["n_topics_valid"],
            sub["topic_diversity"],
            marker="s",
            linewidth=lw,
            color=color,
            label=f"min_cluster_size={mcs} (outlier {sub['outlier_share'].iloc[0] * 100:.1f}%)",
        )

    if not sel_all.empty:
        r = sel_all.iloc[0]
        ax1.scatter([r["n_topics_valid"]], [r["coherence_c_v_mean"]], color="#DC2626", s=95, zorder=5)
        ax1.annotate(
            f"Terpilih otomatis (mcs={int(r['min_cluster_size'])}, {int(r['n_topics_valid'])} topik, c_v={r['coherence_c_v_mean']:.3f})",
            xy=(r["n_topics_valid"], r["coherence_c_v_mean"]),
            xytext=(10, 12),
            textcoords="offset points",
            fontsize=8.0,
            color="#B91C1C",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#DC2626", lw=0.9),
        )
        ax2.scatter([r["n_topics_valid"]], [r["topic_diversity"]], color="#DC2626", s=95, zorder=5)
        ax2.annotate(
            f"Terpilih (div={r['topic_diversity']:.3f})",
            xy=(r["n_topics_valid"], r["topic_diversity"]),
            xytext=(10, -16),
            textcoords="offset points",
            fontsize=8.0,
            color="#B91C1C",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#DC2626", lw=0.9),
        )

    ax1.set_title("Koherensi Topik (c_v) vs Jumlah Topik", fontsize=10.5, fontweight="bold", loc="left")
    ax1.set_xlabel("Jumlah Topik Valid")
    ax1.set_ylabel("Rata-rata Coherence c_v (Gensim)")
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8)

    ax2.set_title("Keragaman Kata Kunci (Topic Diversity) & Outlier", fontsize=10.5, fontweight="bold", loc="left")
    ax2.set_xlabel("Jumlah Topik Valid")
    ax2.set_ylabel("Topic Diversity (Proporsi Kata Unik)")
    ax2.grid(linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def _plot_topic_distribution(themes_df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart distribusi tema/topik utama (non-outlier) + catatan proporsi outlier."""
    non_out = themes_df[~themes_df["theme"].astype(str).str.startswith("outlier")].copy()
    if non_out.empty:
        return
    non_out = non_out.sort_values("n_comments", ascending=False).head(15).iloc[::-1]
    outlier_rows = themes_df[themes_df["theme"].astype(str).str.startswith("outlier")]
    out_n = int(outlier_rows["n_comments"].sum()) if len(outlier_rows) else 0
    out_share = float(outlier_rows["share_comments"].sum()) if len(outlier_rows) else 0.0

    fig, ax = plt.subplots(figsize=(11.4, max(4.2, 0.46 * len(non_out) + 1.4)))
    y = np.arange(len(non_out))
    bars = ax.barh(y, non_out["n_comments"], color="#2B6CB0", alpha=0.88, edgecolor="#1E293B", linewidth=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(
        [lbl if len(lbl) <= 60 else lbl[:59] + "…" for lbl in non_out["theme"]],
        fontsize=9,
    )
    ax.set_xlim(0, float(non_out["n_comments"].max()) * 1.24)
    ax.set_xlabel("Jumlah Komentar")
    ax.set_title("Distribusi Topik Utama Hasil BERTopic", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, (_, row) in zip(bars, non_out.iterrows()):
        n_val = int(row["n_comments"])
        sh = f"{row['share_comments'] * 100:.1f}%".replace(".", ",")
        ax.text(
            n_val + float(non_out["n_comments"].max()) * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{n_val} ({sh})",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#1E293B",
        )
    if out_n > 0:
        out_n_str = f"{out_n:,}".replace(",", ".")
        out_sh_str = f"{out_share * 100:.1f}%".replace(".", ",")
        fig.text(
            0.01,
            0.01,
            f"Catatan: Komentar outlier (tidak masuk klaster topik) berjumlah {out_n_str} ({out_sh_str}).",
            fontsize=8.5,
            color="#475569",
            style="italic",
        )
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)


def _export_topic_tables(
    df: pd.DataFrame,
    topic_df: pd.DataFrame,
    diversity_score: float | None = None,
    chosen_min_cluster_size: int = config.TOPIC_MIN_TOPIC_SIZE,
    chosen_nr_topics: int | str = config.TOPIC_NR_TOPICS,
    selection_mode: str = "auto_grid_composite",
    apply_manual_override: bool = False,
) -> None:
    """Simpan seluruh tabel & grafik keluaran BERTopic + tema."""
    mapping_path = config.TOPIC_PROCESSED_DIR / "topic_label_mapping.csv"
    if apply_manual_override:
        topic_df, used_manual = tp.apply_or_init_label_mapping(topic_df, mapping_path)
    else:
        topic_df = topic_df.copy()
        topic_df["label"] = topic_df["label_auto"]
        topic_df["theme"] = topic_df["label_auto"]
        used_manual = False
        cols = ["topic", "label_auto", "n_comments", "keywords", "coherence_c_v"]
        if "representative_sentence" in topic_df.columns:
            cols.append("representative_sentence")
        template = topic_df[cols].copy()
        template["topic_label"] = topic_df["label_auto"]
        template["theme"] = topic_df["label_auto"]
        template["validation_notes"] = ""
        mapping_path.parent.mkdir(parents=True, exist_ok=True)
        template.to_csv(mapping_path, index=False, encoding="utf-8-sig")

    label_map = dict(zip(topic_df["topic"].astype(int), topic_df["label"]))
    theme_map = dict(zip(topic_df["topic"].astype(int), topic_df["theme"]))

    topic_df["share_comments"] = topic_df["n_comments"] / max(len(df), 1)
    if "representative_sentence" not in topic_df.columns:
        topic_df["representative_sentence"] = ""
    topic_cols = [
        "topic",
        "label",
        "label_auto",
        "theme",
        "n_comments",
        "share_comments",
        "keywords",
        "representative_sentence",
        "coherence_c_v",
    ]
    topic_df[topic_cols].to_csv(
        config.TOPIC_OUTPUT_DIR / "topics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    df = df.copy()
    df["topic"] = df["topic"].astype(int)
    df["topic_label"] = df["topic"].map(label_map)
    df["theme"] = df["topic"].map(theme_map)
    df[["comment_id", "video_id", "author_id", "community_id", "topic", "topic_label", "theme"]].to_csv(
        config.TOPIC_PROCESSED_DIR / "comment_topics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    topic_by_comm = _build_community_distribution(df, ["topic", "topic_label"], "topic_label")
    topic_by_comm.to_csv(
        config.TOPIC_OUTPUT_DIR / "topic_by_community.csv",
        index=False,
        encoding="utf-8-sig",
    )

    themes = (
        topic_df.groupby("theme", sort=False)
        .agg(
            n_topics=("topic", "nunique"),
            topics=("topic", lambda s: ",".join(str(int(x)) for x in s)),
            n_comments=("n_comments", "sum"),
            keywords=("keywords", lambda s: " | ".join(str(x) for x in s if pd.notna(x) and str(x).strip())),
            representative_sentence=(
                "representative_sentence",
                lambda s: " | ".join(str(x) for x in s if pd.notna(x) and str(x).strip()),
            ),
            coherence_c_v_mean=("coherence_c_v", "mean"),
        )
        .reset_index()
    )
    themes["share_comments"] = themes["n_comments"] / max(len(df), 1)
    themes = themes.sort_values(
        by=["theme", "n_comments"],
        key=lambda s: s.astype(str).str.startswith("outlier") if s.name == "theme" else -s,
    ).reset_index(drop=True)
    themes.to_csv(
        config.TOPIC_OUTPUT_DIR / "themes.csv",
        index=False,
        encoding="utf-8-sig",
    )

    theme_by_comm = _build_community_distribution(df, ["theme"], "theme")
    theme_by_comm.to_csv(
        config.TOPIC_OUTPUT_DIR / "theme_by_community.csv",
        index=False,
        encoding="utf-8-sig",
    )

    valid_rows = topic_df[topic_df["topic"] != -1]
    outlier_n = int(topic_df.loc[topic_df["topic"] == -1, "n_comments"].sum())
    summary = pd.DataFrame([
        {"metric": "n_comments_topic", "value": len(df)},
        {"metric": "n_topics_valid", "value": len(valid_rows)},
        {"metric": "n_themes_valid", "value": int((~themes["theme"].astype(str).str.startswith("outlier")).sum())},
        {"metric": "n_outliers", "value": outlier_n},
        {"metric": "outlier_share", "value": outlier_n / max(len(df), 1)},
        {"metric": "coherence_c_v_mean", "value": float(valid_rows["coherence_c_v"].mean()) if len(valid_rows) else np.nan},
        {"metric": "coherence_c_v_median", "value": float(valid_rows["coherence_c_v"].median()) if len(valid_rows) else np.nan},
        {"metric": "coherence_c_v_min", "value": float(valid_rows["coherence_c_v"].min()) if len(valid_rows) else np.nan},
        {"metric": "topic_diversity", "value": float(diversity_score) if diversity_score is not None else np.nan},
        {"metric": "selection_mode", "value": selection_mode},
        {"metric": "embedding_model", "value": config.TOPIC_EMBEDDING_MODEL},
        {"metric": "llm_representation_model", "value": config.TOPIC_LLM_MODEL},
        {"metric": "umap_n_neighbors", "value": config.TOPIC_UMAP_N_NEIGHBORS},
        {"metric": "umap_n_components", "value": config.TOPIC_UMAP_N_COMPONENTS},
        {"metric": "umap_min_dist", "value": config.TOPIC_UMAP_MIN_DIST},
        {"metric": "umap_metric", "value": config.TOPIC_UMAP_METRIC},
        {"metric": "min_topic_size", "value": chosen_min_cluster_size},
        {"metric": "hdbscan_metric", "value": config.TOPIC_HDBSCAN_METRIC},
        {"metric": "hdbscan_selection_method", "value": config.TOPIC_HDBSCAN_SELECTION_METHOD},
        {"metric": "vectorizer_ngram_range", "value": str(config.TOPIC_VECTORIZER_NGRAM_RANGE)},
        {"metric": "vectorizer_min_df", "value": config.TOPIC_VECTORIZER_MIN_DF},
        {"metric": "nr_topics_target", "value": chosen_nr_topics},
        {"metric": "seed", "value": config.TOPIC_SEED},
        {"metric": "manual_label_mapping_applied", "value": used_manual},
    ])
    summary.to_csv(
        config.TOPIC_OUTPUT_DIR / "topic_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    _plot_topic_distribution(themes, config.TOPIC_FIGURES_DIR / "topic_distribution.png")

    non_out = themes[~themes["theme"].astype(str).str.startswith("outlier")]
    top_themes = non_out.sort_values("n_comments", ascending=False)["theme"].head(12).tolist()
    if top_themes:
        comms = plots.community_order(df["community_id"].unique())
        mat = (
            theme_by_comm[theme_by_comm["theme"].isin(top_themes)]
            .pivot(index="community_id", columns="theme", values="share_in_community")
            .reindex(index=comms, columns=top_themes)
            .fillna(0.0)
            * 100.0
        )
        mat.columns = [c if len(c) <= 42 else c[:41] + "…" for c in mat.columns]
        plots.heatmap(
            mat,
            config.TOPIC_FIGURES_DIR / "theme_by_community_heatmap.png",
            title="Distribusi Topik/Tema Isu per Komunitas (% komentar)",
            cbar_label="% komentar komunitas pada topik/tema",
            row_sizes=df.groupby("community_id").size(),
            label_min=8.0,
        )

    div_str = f" | diversity={diversity_score:.4f}" if diversity_score is not None and not np.isnan(diversity_score) else ""
    print(
        f"BERTopic selesai ({selection_mode}, mcs={chosen_min_cluster_size}, nr={chosen_nr_topics}, "
        f"LLM={config.TOPIC_LLM_MODEL}): "
        f"{len(valid_rows)} topik valid | outlier={outlier_n} ({outlier_n / max(len(df), 1):.1%}) | "
        f"koherensi c_v rata-rata={valid_rows['coherence_c_v'].mean():.4f}{div_str}"
    )
    if used_manual:
        print(f"Label & tema manual diterapkan dari: {mapping_path}")
    else:
        print(f"Label & kalimat representatif otomatis ({config.TOPIC_LLM_MODEL}) tersimpan; templat: {mapping_path}")


def _parse_nr_topics(value: str | None) -> int | str | None:
    if value is None:
        return None
    v = value.strip().lower()
    return "auto" if v == "auto" else int(v)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply-labels",
        action="store_true",
        help="Terapkan label/tema manual dari topic_label_mapping.csv ke hasil BERTopic yang sudah ada.",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=None,
        help="Override manual min_cluster_size HDBSCAN (default: otomatis pilih pemenang full-grid tuning).",
    )
    parser.add_argument(
        "--nr-topics",
        type=str,
        default=None,
        help="Override manual target nr_topics, angka atau 'auto' (default: otomatis pilih pemenang full-grid tuning).",
    )
    args = parser.parse_args()

    df = pd.read_csv(config.COMMUNITY_PROCESSED_DIR / "comments_with_community.csv")
    df = df[df["keep_topic"]].copy()
    df["community_id"] = df["community_id"].map(config.normalize_community_label)
    df["text_full"] = df["text_full"].fillna("")
    df["text_light"] = df["text_light"].fillna("")
    df = df[df["text_full"].str.strip().ne("")].reset_index(drop=True)

    # 1. Frekuensi kata (1-gram & 2-gram) serta c-TF-IDF per komunitas
    frequencies = pd.concat([
        tp.term_frequency(df["text_full"], 1),
        tp.term_frequency(df["text_full"], 2),
    ])
    keywords = tp.ctfidf_by_class(
        df["text_full"],
        df["community_id"],
        top=config.TOPIC_TOP_WORDS,
    )
    order = {
        community: index
        for index, community in enumerate(plots.community_order(keywords["community_id"]))
    }
    keywords = keywords.sort_values(
        ["community_id", "rank"],
        key=lambda values: values.map(order) if values.name == "community_id" else values,
    )
    wide = (
        keywords.groupby("community_id", sort=False)
        .agg(
            n_comments=("n_comments_community", "first"),
            keywords=("term", ", ".join),
        )
        .reset_index()
    )

    frequencies.to_csv(config.TOPIC_OUTPUT_DIR / "term_frequency.csv", index=False, encoding="utf-8-sig")
    keywords.to_csv(config.TOPIC_OUTPUT_DIR / "community_keywords.csv", index=False, encoding="utf-8-sig")
    wide.to_csv(config.TOPIC_OUTPUT_DIR / "community_keywords_wide.csv", index=False, encoding="utf-8-sig")

    print(f"Komentar untuk analisis isu: {len(df)}")
    print("Kata terbanyak (non-stopword):", ", ".join(frequencies[frequencies["ngram"] == 1]["term"].head(15)))
    print(wide.to_string(index=False))

    if args.apply_labels:
        ct_path = config.TOPIC_PROCESSED_DIR / "comment_topics.csv"
        tp_path = config.TOPIC_OUTPUT_DIR / "topics.csv"
        if not ct_path.exists() or not tp_path.exists():
            raise FileNotFoundError("Hasil BERTopic belum ada; jalankan topic_modeling.py tanpa --apply-labels dahulu.")
        ct = pd.read_csv(ct_path, usecols=["comment_id", "topic"])
        merged = df.merge(ct, on="comment_id", how="inner")
        topic_df = pd.read_csv(tp_path)
        if "label_auto" not in topic_df.columns:
            topic_df["label_auto"] = topic_df["label"]
        counts = merged.groupby("topic").size().to_dict()
        topic_df["n_comments"] = topic_df["topic"].map(lambda t: int(counts.get(int(t), 0)))
        _export_topic_tables(merged, topic_df, apply_manual_override=True)
        return

    # Validasi pustaka & konfigurasi LLM API sejak awal (fail-fast sebelum proses berat UMAP/tuning)
    tp.require_bertopic_dependencies()
    llm_representation = tp.build_llm_representation()

    docs = df["text_full"].tolist()

    # 2. Embedding semantik + reduksi dimensi UMAP satu kali (reproduktif & efisien)
    embedding_model, embeddings = tp.cached_embeddings(
        docs,
        df["comment_id"].astype(str).tolist(),
        config.TOPIC_EMBEDDING_MODEL,
        config.TOPIC_PROCESSED_DIR,
        seed=config.TOPIC_SEED,
    )
    umap_embeddings = tp.reduce_embeddings_umap(embeddings, seed=config.TOPIC_SEED)

    # 3. Full-grid tuning HDBSCAN min_cluster_size x nr_topics + seleksi otomatis pemenang (0 panggilan LLM)
    raw_tuning_df = tp.tune_bertopic_grid(
        docs,
        embeddings,
        embedding_model,
        umap_embeddings,
        min_cluster_sizes=config.TOPIC_TUNING_MIN_CLUSTER_SIZES,
        nr_topics_grid=config.TOPIC_TUNING_NR_TOPICS,
        seed=config.TOPIC_SEED,
        top_n_words=config.TOPIC_TOP_WORDS,
    )
    tuning_df, best_summary_df, winner = tp.select_best_tuning_config(raw_tuning_df)

    override_nr = _parse_nr_topics(args.nr_topics)
    if args.min_cluster_size is not None or override_nr is not None:
        chosen_mcs = args.min_cluster_size if args.min_cluster_size is not None else winner["min_cluster_size"]
        chosen_nr: int | str = override_nr if override_nr is not None else winner["nr_topics"]
        selection_mode = "manual_override"
        tuning_df["selected"] = (
            tuning_df["min_cluster_size"].eq(int(chosen_mcs))
            & tuning_df["nr_topics_target"].astype(str).eq(str(chosen_nr))
        )
    else:
        chosen_mcs = int(winner["min_cluster_size"])
        chosen_nr = winner["nr_topics"]
        selection_mode = f"auto_grid ({winner['criterion']})"

    tuning_df.to_csv(
        config.TOPIC_OUTPUT_DIR / "topic_hyperparameter_tuning.csv",
        index=False,
        encoding="utf-8-sig",
    )
    best_summary_df.to_csv(
        config.TOPIC_OUTPUT_DIR / "topic_hyperparameter_best.csv",
        index=False,
        encoding="utf-8-sig",
    )
    _plot_tuning_tradeoff(tuning_df, config.TOPIC_FIGURES_DIR / "topic_tuning_tradeoff.png")
    print("\n=== HASIL FULL-GRID TUNING BERTOPIC (min_cluster_size x nr_topics) ===")
    print(tuning_df.to_string(index=False))
    print("\n=== KONFIGURASI TERBAIK PER KRITERIA ===")
    print(best_summary_df[["selection_criterion", "min_cluster_size", "nr_topics_target", "n_topics_valid", "outlier_share", "coherence_c_v_mean", "coherence_c_v_min", "topic_diversity", "selection_score"]].to_string(index=False))

    # 4. Fit model final otomatis memakai konfigurasi pemenang + representation_model LLM bawaan BERTopic
    model, topic_ids, _ = tp.fit_bertopic(
        docs,
        embeddings,
        embedding_model,
        min_topic_size=chosen_mcs,
        nr_topics=chosen_nr,
        seed=config.TOPIC_SEED,
        top_n_words=config.TOPIC_TOP_WORDS,
        umap_embeddings=umap_embeddings,
        representation_model=llm_representation,
        verbose=True,
    )

    info = model.get_topic_info()
    valid_topics = [int(t) for t in info["Topic"] if int(t) != -1]
    coherence = tp.topic_coherence(
        model,
        docs,
        valid_topics,
        top_n=config.TOPIC_TOP_WORDS,
    )
    diversity = tp.topic_diversity(model, valid_topics, top_n=config.TOPIC_TOP_WORDS)

    auto_labels: dict[int, str] = {}
    rep_sentences: dict[int, str] = {}
    topic_rows = []
    for raw_t in info["Topic"]:
        tid = int(raw_t)
        words = [] if tid == -1 else [w for w, _ in (model.get_topic(tid) or [])]
        if tid == -1:
            label_auto = config.TOPIC_OUTLIER_LABEL
            sentence = ""
        else:
            label_auto, sentence = tp.parse_llm_topic_aspect(model, tid)
        auto_labels[tid] = label_auto
        rep_sentences[tid] = sentence
        topic_rows.append({
            "topic": tid,
            "label_auto": label_auto,
            "keywords": "" if tid == -1 else ", ".join(words[:config.TOPIC_TOP_WORDS]),
            "representative_sentence": sentence,
            "n_comments": int(sum(item == tid for item in topic_ids)),
            "coherence_c_v": coherence.get(tid, np.nan),
        })

    topic_df = pd.DataFrame(topic_rows)
    df["topic"] = topic_ids

    # 5. Ekspor sampel komentar representatif tiap topik untuk validasi manual (Proposal 3.8 #4)
    reps = tp.representative_comments(
        df,
        embeddings,
        topic_ids,
        auto_labels,
        per_topic=config.TOPIC_REPRESENTATIVE_PER_TOPIC,
    )
    reps.to_csv(
        config.TOPIC_OUTPUT_DIR / "topic_representative_comments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    _export_topic_tables(
        df,
        topic_df,
        diversity_score=diversity,
        chosen_min_cluster_size=chosen_mcs,
        chosen_nr_topics=chosen_nr,
        selection_mode=selection_mode,
        apply_manual_override=False,
    )


if __name__ == "__main__":
    main()
