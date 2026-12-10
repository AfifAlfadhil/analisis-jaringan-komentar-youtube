"""
extract_entities.py
===================
Tahap 7b — Identifikasi tokoh politik & partai berbasis kamus gazetteer (BAB III 3.9 Proposal).

Jalankan setelah detect_communities.py (dan setelah topic_modeling.py agar pemetaan
tokoh per topik juga dihasilkan):

    python scripts/extract_entities.py

Input : data/processed/community_detection/comments_with_community.csv
        data/processed/topic_extraction/comment_topics.csv (opsional, untuk peta tokoh x topik)
        resources/entity_gazetteer.json (kamus tokoh dan partai)
Output: data/processed/topic_extraction/entity_mentions.csv
        outputs/topic_extraction/entity_overall.csv
        outputs/topic_extraction/entity_by_community.csv
        outputs/topic_extraction/entity_top_by_community.csv
        outputs/topic_extraction/entity_by_topic.csv        (bila comment_topics.csv tersedia)
        outputs/topic_extraction/entity_top_by_topic.csv    (bila comment_topics.csv tersedia)
        outputs/topic_extraction/party_by_community.csv
        outputs/topic_extraction/entity_validation_sample.csv (sampel audit manual)
        outputs/topic_extraction/figures/entity_by_community_heatmap.png
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import config
from src.common import plots
from src.topic_extraction.entities import (
    PATTERNS,
    SHORT_OR_NICKNAME_ALIASES,
    find_entity_matches,
)


def load() -> pd.DataFrame:
    df = pd.read_csv(config.COMMUNITY_PROCESSED_DIR / "comments_with_community.csv")
    df = df[df["keep_sentiment"]].copy()
    df["community_id"] = df["community_id"].map(config.normalize_community_label)
    df["text_light"] = df["text_light"].fillna("")
    return df


def mentions_long(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        for group in PATTERNS:
            for ent, matched_alias in find_entity_matches(r.text_light, group):
                rows.append((
                    r.comment_id,
                    r.video_id,
                    r.author_id,
                    r.community_id,
                    group,
                    ent,
                    matched_alias,
                ))
    return pd.DataFrame(
        rows,
        columns=["comment_id", "video_id", "author_id", "community_id", "group", "entity", "matched_alias"],
    )


def by_community(df: pd.DataFrame, m: pd.DataFrame, group: str) -> pd.DataFrame:
    m = m[m["group"] == group]
    base = df.groupby("community_id").agg(
        n_comments_total=("comment_id", "size"),
        n_authors_total=("author_id", "nunique"),
    )
    agg = m.groupby(["community_id", "entity"]).agg(
        n_comments=("comment_id", "nunique"),
        n_authors=("author_id", "nunique"),
    ).reset_index()
    agg = agg.merge(base, left_on="community_id", right_index=True)
    agg["share_comments"] = agg["n_comments"] / agg["n_comments_total"]
    agg["share_authors"] = agg["n_authors"] / agg["n_authors_total"]
    overall = m.groupby("entity")["comment_id"].nunique() / len(df)
    agg["share_comments_overall"] = agg["entity"].map(overall)
    agg["lift"] = agg["share_comments"] / agg["share_comments_overall"]
    agg["rank_in_community"] = (
        agg.groupby("community_id")["n_comments"].rank(method="first", ascending=False).astype(int)
    )
    order = {c: i for i, c in enumerate(plots.community_order(df["community_id"]))}
    agg = agg.sort_values(
        ["community_id", "rank_in_community"],
        key=lambda s: s.map(order) if s.name == "community_id" else s,
    )
    return agg.reset_index(drop=True)


def by_topic(df: pd.DataFrame, m: pd.DataFrame, topics_path: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Pemetaan frekuensi tokoh berdasarkan topik pembahasan (BAB III 3.9 Proposal)."""
    if not topics_path.exists():
        return None
    ct = pd.read_csv(topics_path)
    cols = [c for c in ("comment_id", "topic", "topic_label", "theme") if c in ct.columns]
    ct = ct[cols].drop_duplicates(subset=["comment_id"])
    d_top = df[["comment_id", "author_id", "video_id"]].merge(ct, on="comment_id", how="inner")
    if d_top.empty:
        return None
    if "theme" not in d_top.columns:
        d_top["theme"] = d_top["topic_label"]

    tok = m[m["group"] == "tokoh"][["comment_id", "author_id", "entity"]].drop_duplicates()
    mt = tok.merge(d_top[["comment_id", "topic", "topic_label", "theme"]], on="comment_id", how="inner")

    base = d_top.groupby(["topic", "topic_label", "theme"]).agg(
        n_comments_total=("comment_id", "size"),
        n_authors_total=("author_id", "nunique"),
    ).reset_index()
    agg = mt.groupby(["topic", "topic_label", "theme", "entity"]).agg(
        n_comments=("comment_id", "nunique"),
        n_authors=("author_id", "nunique"),
    ).reset_index()
    agg = agg.merge(base, on=["topic", "topic_label", "theme"], how="left")
    agg["share_comments"] = agg["n_comments"] / np.maximum(agg["n_comments_total"], 1)
    agg["share_authors"] = agg["n_authors"] / np.maximum(agg["n_authors_total"], 1)
    overall = mt.groupby("entity")["comment_id"].nunique() / max(len(d_top), 1)
    agg["share_comments_overall"] = agg["entity"].map(overall)
    agg["lift"] = agg["share_comments"] / np.maximum(agg["share_comments_overall"], 1e-12)
    agg["rank_in_topic"] = (
        agg.groupby("topic")["n_comments"].rank(method="first", ascending=False).astype(int)
    )
    agg = agg.sort_values(["topic", "rank_in_topic"]).reset_index(drop=True)

    with_any = mt.groupby("topic")["comment_id"].nunique()
    summary_rows = []
    for r in base.sort_values("topic").itertuples():
        sub = agg[agg["topic"] == r.topic].sort_values("n_comments", ascending=False)
        top = [f"{x.entity} ({x.share_comments:.0%})" for x in sub.head(config.ENTITY_TOP_N).itertuples()]
        distinct = sub[
            (sub["n_comments"] >= config.ENTITY_MIN_COUNT_DISTINCT)
            & (sub["lift"] >= config.ENTITY_MIN_LIFT_DISTINCT)
        ].sort_values("lift", ascending=False)
        summary_rows.append({
            "topic": int(r.topic),
            "topic_label": r.topic_label,
            "theme": r.theme,
            "n_comments": int(r.n_comments_total),
            "share_comments_with_tokoh": with_any.get(r.topic, 0) / max(int(r.n_comments_total), 1),
            **{f"top{i + 1}": (top[i] if i < len(top) else "") for i in range(config.ENTITY_TOP_N)},
            "tokoh_khas (lift)": "; ".join(f"{x.entity} (x{x.lift:.1f})" for x in distinct.head(3).itertuples()),
        })
    return agg, pd.DataFrame(summary_rows)


def validation_sample(df: pd.DataFrame, m: pd.DataFrame, seed: int = config.TOPIC_SEED) -> pd.DataFrame:
    """Sampel terstratifikasi hasil pencocokan kamus tokoh/partai untuk audit manual (BAB III 3.9)."""
    text_lookup = df.set_index("comment_id")["text_light"]
    m_work = m.copy()
    m_work["is_short_or_nickname"] = m_work["matched_alias"].isin(SHORT_OR_NICKNAME_ALIASES)

    samples = []
    rng = np.random.default_rng(seed)
    per_entity = config.ENTITY_VALIDATION_PER_ENTITY
    for (_, _), sub in m_work.groupby(["group", "entity"], sort=True):
        prio = sub[sub["is_short_or_nickname"]]
        rest = sub[~sub["is_short_or_nickname"]]
        take_parts = []
        if len(prio) > 0:
            n_prio = min(len(prio), per_entity)
            idx = rng.choice(prio.index.to_numpy(), size=n_prio, replace=False)
            take_parts.append(prio.loc[idx])
        remain = per_entity - sum(len(p) for p in take_parts)
        if remain > 0 and len(rest) > 0:
            n_rest = min(len(rest), remain)
            idx = rng.choice(rest.index.to_numpy(), size=n_rest, replace=False)
            take_parts.append(rest.loc[idx])
        if take_parts:
            samples.append(pd.concat(take_parts, ignore_index=True))

    if not samples:
        return pd.DataFrame()
    out = pd.concat(samples, ignore_index=True)
    out["text_light"] = out["comment_id"].map(text_lookup)
    out["is_valid_manual"] = ""
    out["audit_note"] = ""
    return out[[
        "group",
        "entity",
        "matched_alias",
        "is_short_or_nickname",
        "comment_id",
        "community_id",
        "text_light",
        "is_valid_manual",
        "audit_note",
    ]]


def overall_table(df: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    t = m[m["group"] == "tokoh"]
    out = t.groupby("entity").agg(
        n_comments=("comment_id", "nunique"),
        n_authors=("author_id", "nunique"),
        n_videos=("video_id", "nunique"),
        n_communities=(
            "community_id",
            lambda s: s[~s.isin([config.LABEL_SMALL, config.LABEL_NO_INTERACTION])].nunique(),
        ),
    )
    out["share_comments"] = out["n_comments"] / len(df)
    return out.sort_values("n_comments", ascending=False).reset_index()


def top_summary(df: pd.DataFrame, bc: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    tok = m[m["group"] == "tokoh"]
    with_any = tok.groupby("community_id")["comment_id"].nunique()
    rows = []
    for cid in plots.community_order(df["community_id"]):
        d = df[df["community_id"] == cid]
        sub = bc[bc["community_id"] == cid].sort_values("n_comments", ascending=False)
        top = [f"{r.entity} ({r.share_comments:.0%})" for r in sub.head(config.ENTITY_TOP_N).itertuples()]
        distinct = sub[
            (sub["n_comments"] >= config.ENTITY_MIN_COUNT_DISTINCT)
            & (sub["lift"] >= config.ENTITY_MIN_LIFT_DISTINCT)
        ].sort_values("lift", ascending=False)
        rows.append({
            "community_id": cid,
            "n_comments": len(d),
            "n_authors": d["author_id"].nunique(),
            "n_videos": d["video_id"].nunique(),
            "share_comments_with_tokoh": with_any.get(cid, 0) / len(d),
            **{f"top{i + 1}": (top[i] if i < len(top) else "") for i in range(config.ENTITY_TOP_N)},
            "tokoh_khas (lift)": "; ".join(f"{r.entity} (x{r.lift:.1f})" for r in distinct.head(3).itertuples()),
        })
    return pd.DataFrame(rows)


def plot_heatmap(bc: pd.DataFrame, overall: pd.DataFrame, df: pd.DataFrame, path) -> None:
    ents = overall["entity"].head(config.ENTITY_HEATMAP_TOP_N).tolist()
    comms = plots.community_order(df["community_id"])
    mat = (
        bc.pivot(index="community_id", columns="entity", values="share_comments")
        .reindex(index=comms, columns=ents)
        .fillna(0.0)
        * 100.0
    )
    mat.columns = [e.split(" (")[0] if "(" in e and len(e) > 22 else e for e in mat.columns]
    plots.heatmap(
        mat,
        path,
        title="Tokoh yang disebut per komunitas (% komentar)",
        cbar_label="% komentar komunitas yang menyebut tokoh",
        row_sizes=df.groupby("community_id").size(),
        label_min=10.0,
    )


def main():
    df = load()
    m = mentions_long(df)
    bc = by_community(df, m, "tokoh")
    party = by_community(df, m, "partai")
    overall = overall_table(df, m)
    summary = top_summary(df, bc, m)
    val_sample = validation_sample(df, m, seed=config.TOPIC_SEED)

    m.to_csv(config.TOPIC_PROCESSED_DIR / "entity_mentions.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(config.TOPIC_OUTPUT_DIR / "entity_overall.csv", index=False, encoding="utf-8-sig")
    bc.to_csv(config.TOPIC_OUTPUT_DIR / "entity_by_community.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(config.TOPIC_OUTPUT_DIR / "entity_top_by_community.csv", index=False, encoding="utf-8-sig")
    party.to_csv(config.TOPIC_OUTPUT_DIR / "party_by_community.csv", index=False, encoding="utf-8-sig")
    val_sample.to_csv(config.TOPIC_OUTPUT_DIR / "entity_validation_sample.csv", index=False, encoding="utf-8-sig")
    plot_heatmap(bc, overall, df, config.TOPIC_FIGURES_DIR / "entity_by_community_heatmap.png")

    topic_res = by_topic(df, m, config.TOPIC_PROCESSED_DIR / "comment_topics.csv")
    if topic_res is not None:
        bt, bt_sum = topic_res
        bt.to_csv(config.TOPIC_OUTPUT_DIR / "entity_by_topic.csv", index=False, encoding="utf-8-sig")
        bt_sum.to_csv(config.TOPIC_OUTPUT_DIR / "entity_top_by_topic.csv", index=False, encoding="utf-8-sig")
        print(f"Pemetaan tokoh per topik tersimpan ({len(bt)} baris, {len(bt_sum)} topik).")
    else:
        print("Catatan: comment_topics.csv belum tersedia; entity_by_topic.csv akan dibuat setelah topic_modeling.py.")

    n_any = m.loc[m["group"] == "tokoh", "comment_id"].nunique()
    print(f"Komentar dianalisis: {len(df)} | menyebut >= 1 tokoh: {n_any} ({n_any / len(df):.1%})")
    print(f"Sampel validasi manual kamus tokoh tersimpan: {len(val_sample)} baris")
    print("\nTokoh paling sering disebut:")
    print(overall.head(12).to_string(index=False))
    print("\nTop tokoh per komunitas:")
    print(summary[["community_id", "n_comments", "top1", "top2", "top3", "tokoh_khas (lift)"]].to_string(index=False))


if __name__ == "__main__":
    main()
