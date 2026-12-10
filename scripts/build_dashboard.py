"""
build_dashboard.py
==================
Membuat dashboard HTML statis (tanpa Streamlit) dari hasil analisis yang sudah ada.

    python scripts/build_dashboard.py

Output: outputs/dashboard.html — satu file mandiri (data, grafik, dan gaya sudah tertanam),
bisa dibuka langsung di browser tanpa server dan tanpa internet.

Skrip ini hanya MEMBACA file di outputs/ dan data/processed/. Setelah menjalankan ulang
tahap mana pun, jalankan skrip ini lagi lalu refresh browser.

Etika: hanya ID anonim (user_xxxx) yang ditampilkan; contoh komentar tanpa identitas penulis
dan tanpa @mention/URL (memakai kolom text_light).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import numpy as np
import pandas as pd

import config

TEMPLATE = config.BASE_DIR / "src" / "dashboard" / "template.html"
OUTPUT = config.OUTPUTS_DIR / "dashboard.html"

LABELS = config.SENTIMENT_LABELS
SMALL, NONE = config.LABEL_SMALL, config.LABEL_NO_INTERACTION
N_SAMPLE_COMMENTS = 50       # contoh komentar per komunitas
MAX_NETWORK_NODES = 1500     # batas node yang digambar (LCC)


# --------------------------------------------------------------------------- #
# Util
# --------------------------------------------------------------------------- #
def read(path: Path, **kw) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8-sig", **kw)
    for col in ("community_id", "community_group"):
        if col in df:
            df[col] = df[col].map(config.normalize_community_label)
    return df


def records(df: pd.DataFrame | None, cols: list[str] | None = None) -> list[dict] | None:
    if df is None:
        return None
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    out = df.astype(object).where(df.notna(), None)
    return out.to_dict(orient="records")


def clean(obj):
    """Ubah tipe numpy/NaN agar bisa di-JSON-kan."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def community_order(ids) -> list[str]:
    ids = {i for i in ids if isinstance(i, str)}
    main = sorted(i for i in ids if i not in (SMALL, NONE))
    return main + [i for i in (SMALL, NONE) if i in ids]


def mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a.values == b.values).mean())
    pe = sum(float((a == l).mean()) * float((b == l).mean()) for l in LABELS)
    return float("nan") if np.isclose(pe, 1.0) else (po - pe) / (1 - pe)


# --------------------------------------------------------------------------- #
# Bagian-bagian data
# --------------------------------------------------------------------------- #
def overview(comments: pd.DataFrame | None) -> dict:
    out: dict = {}
    videos = read(config.RAW_VIDEOS_PATH)
    if videos is not None:
        out["n_videos"] = int(videos["video_id"].nunique())
    if comments is not None:
        kept = comments[comments["keep_sentiment"]]
        out["n_comments_total"] = int(len(comments))
        out["n_comments"] = int(len(kept))
        out["n_authors"] = int(kept["author_id"].nunique())
    ns = read(config.NETWORK_OUTPUT_DIR / "network_stats.csv")
    if ns is not None:
        full = ns[ns["scope"] == "full"].set_index("metric")["value"]
        out["n_nodes"] = full.get("nodes")
        out["n_edges"] = full.get("edges_directed")
        out["lcc_share"] = full.get("lcc_share_nodes")
    cs = read(config.COMMUNITY_OUTPUT_DIR / "community_summary.csv")
    if cs is not None:
        sm = cs.set_index("metric")["value"]
        if "n_communities_min_size" in sm:
            try:
                out["n_communities_min_size"] = int(float(sm["n_communities_min_size"]))
            except (TypeError, ValueError):
                out["n_communities_min_size"] = sm["n_communities_min_size"]
        if "modularity_final" in sm:
            try:
                out["modularity"] = float(sm["modularity_final"])
            except (TypeError, ValueError):
                out["modularity"] = sm["modularity_final"]
    return out


def network_section() -> dict:
    out: dict = {}
    ns = read(config.NETWORK_OUTPUT_DIR / "network_stats.csv")
    if ns is not None:
        names = {
            "nodes": "Jumlah node (akun)", "edges_directed": "Jumlah edge (berarah)",
            "density_directed": "Density", "avg_degree": "Rata-rata degree", "median_degree": "Median degree",
            "max_degree": "Degree maksimum", "share_degree_1": "Pangsa node berdegree 1",
            "avg_clustering": "Clustering coefficient", "transitivity": "Transitivity",
            "reciprocity": "Reciprocity", "degree_assortativity": "Degree assortativity",
            "weakly_connected_components": "Komponen terhubung", "lcc_nodes": "Node di LCC",
            "lcc_share_nodes": "Pangsa node di LCC", "avg_shortest_path": "Rata-rata jarak terpendek",
            "diameter": "Diameter", "powerlaw_alpha": "Power-law alpha",
        }
        piv = ns[ns["scope"].isin(["full", "lcc"])].pivot_table(
            index="metric", columns="scope", values="value", aggfunc="first")
        rows = []
        for key, label in names.items():
            if key in piv.index:
                rows.append({"metric": label, "full": piv.at[key, "full"] if "full" in piv else None,
                             "lcc": piv.at[key, "lcc"] if "lcc" in piv else None})
        out["stats"] = rows

    cs = read(config.COMMUNITY_OUTPUT_DIR / "community_summary.csv")
    if cs is not None:
        summary = {}
        for k, v in zip(cs["metric"], cs["value"]):
            try:
                summary[k] = float(v)
            except (TypeError, ValueError):
                summary[k] = v
        out["community_summary"] = summary
    stats = read(config.COMMUNITY_OUTPUT_DIR / "community_stats.csv")
    if stats is not None:
        out["community_stats"] = records(stats)

    roles = read(config.NETWORK_OUTPUT_DIR / "actor_roles.csv")
    out["roles"] = records(roles, ["author_id", "roles", "in_degree", "out_degree", "betweenness",
                                   "pagerank", "n_comments", "n_videos", "is_channel_owner"])
    top = read(config.NETWORK_OUTPUT_DIR / "top_actors_tanpa_pemilik_channel.csv")
    out["top_actors"] = records(top, ["metric", "actor_type", "rank", "author_id", "value", "role"])

    graph_path = config.NETWORK_GRAPH_DIR / "network.graphml"
    assign = read(config.COMMUNITY_OUTPUT_DIR / "community_assignment.csv")
    if graph_path.exists():
        g_dir = nx.read_graphml(graph_path)
        g = g_dir.to_undirected()
        lcc = max(nx.connected_components(g), key=len)
        sub = g.subgraph(lcc).copy()
        if sub.number_of_nodes() > MAX_NETWORK_NODES:
            keep = sorted(sub.degree, key=lambda x: -x[1])[:MAX_NETWORK_NODES]
            sub = sub.subgraph([n for n, _ in keep]).copy()
        print(f"  Layout graf: {sub.number_of_nodes()} node, {sub.number_of_edges()} edge (LCC)...")
        pos = nx.spring_layout(sub, seed=42, k=1.4 / np.sqrt(sub.number_of_nodes()), iterations=120)
        xy = np.array(list(pos.values()))
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        span = np.where(hi - lo == 0, 1, hi - lo)
        comm = dict(zip(assign["author_id"], assign["community_id"])) if assign is not None else {}
        role_map = dict(zip(roles["author_id"], roles["roles"])) if roles is not None else {}
        index = {}
        nodes = []
        for i, n_id in enumerate(sub.nodes):
            index[n_id] = i
            x, y = (np.array(pos[n_id]) - lo) / span
            attrs = g_dir.nodes[n_id]
            in_deg = int(g_dir.in_degree(n_id)) if g_dir.is_directed() else 0
            out_deg = int(g_dir.out_degree(n_id)) if g_dir.is_directed() else 0
            n_cm = int(attrs.get("n_comments", 0))
            nodes.append([
                n_id,
                round(float(x), 4),
                round(float(y), 4),
                int(sub.degree(n_id)),
                comm.get(n_id, SMALL),
                role_map.get(n_id, ""),
                in_deg,
                out_deg,
                n_cm,
            ])
        edges = [[index[a], index[b], int(round(d.get("weight", 1.0)))] for a, b, d in sub.edges(data=True)]
        out["graph"] = {"nodes": nodes, "edges": edges, "n_total_nodes": g.number_of_nodes()}
    return out


def topic_section() -> dict:
    out: dict = {}
    topics = read(config.TOPIC_OUTPUT_DIR / "topics.csv")
    if topics is not None:
        out["topics"] = records(topics, ["topic", "label", "keywords", "n_comments", "share_comments",
                                         "coherence_c_v"])
    tbc = read(config.TOPIC_OUTPUT_DIR / "topic_by_community.csv")
    out["topic_by_community"] = records(tbc, ["community_id", "topic", "topic_label", "n_comments",
                                              "share_in_community"])
    kw = read(config.TOPIC_OUTPUT_DIR / "community_keywords_wide.csv")
    if kw is not None:
        out["keywords"] = dict(zip(kw["community_id"], kw["keywords"]))

    eo = read(config.TOPIC_OUTPUT_DIR / "entity_overall.csv")
    out["entity_overall"] = records(eo, ["entity", "n_comments", "n_authors", "n_videos", "n_communities",
                                         "share_comments"])
    eb = read(config.TOPIC_OUTPUT_DIR / "entity_by_community.csv")
    out["entity_by_community"] = records(eb, ["community_id", "entity", "n_comments", "share_comments",
                                              "share_authors", "lift"])
    et = read(config.TOPIC_OUTPUT_DIR / "entity_by_topic.csv")
    if et is not None and not et.empty:
        et = et.copy()
        if "share_in_topic" not in et.columns and "share_comments" in et.columns:
            et["share_in_topic"] = et["share_comments"]
        if "share_of_entity" not in et.columns and {"entity", "n_comments"}.issubset(et.columns):
            ent_tot = et.groupby("entity")["n_comments"].transform("sum").replace(0, np.nan)
            et["share_of_entity"] = (et["n_comments"] / ent_tot).fillna(0.0)
    out["entity_by_topic"] = records(et, ["topic", "topic_label", "entity", "n_comments", "share_in_topic",
                                          "share_of_entity"])
    return out


def _load_predictions(path: Path) -> tuple[pd.DataFrame | None, list[str]]:
    pred = read(path)
    if pred is None:
        return None, []
    return pred, sorted(pred.loc[pred["sentiment"].isin(LABELS), "sentiment"].unique())


def _sentiment_tests(df: pd.DataFrame) -> list[dict]:
    """Uji statistik yang sama dengan Tahap 9, dihitung langsung dari label yang dipakai dashboard."""
    from src.community_comparison import analysis as an
    main_comm = df[~df["community_id"].isin([SMALL, NONE])]
    tests = [
        an.chi_test(main_comm, "community_id", "(a) antar komunitas utama"),
        an.chi_test(df, "community_id", "(b) komunitas utama + small + tanpa_interaksi"),
        an.chi_test(df, "community_group", "(c) komunitas vs small vs tanpa_interaksi"),
        an.permutation_within_video(main_comm, config.COMPARE_N_PERMUTATIONS, config.COMPARE_SEED),
    ]
    return records(pd.DataFrame(tests))


def sentiment_section(comments: pd.DataFrame | None) -> dict:
    """Sentimen dipakai hanya bila label sudah valid (min. 2 kategori).

    Urutan sumber label:
    1. sentiment_predictions.csv (hasil voting 3 LLM), bila sudah berisi >= 2 kategori;
    2. sentiment_predictions_lexicon.csv (baseline leksikon) sebagai cadangan sementara,
       ditandai "baseline leksikon" di dashboard.
    Begitu hasil 3 LLM lengkap, dashboard otomatis beralih ke hasil LLM.
    """
    out: dict = {"available": False}
    pred_path = config.SENTIMENT_PROCESSED_DIR / "sentiment_predictions.csv"
    lex_path = config.SENTIMENT_PROCESSED_DIR / "sentiment_predictions_lexicon.csv"
    pred, present = _load_predictions(pred_path)
    fallback = False
    if len(present) < 2:
        isi = ", ".join(present) if present else "kosong"
        out["reason"] = (f"Label sentimen hasil LLM saat ini hanya berisi kategori '{isi}', "
                         "jadi belum merupakan hasil anotasi lengkap.")
        lex, lex_present = _load_predictions(lex_path)
        if len(lex_present) < 2:
            if pred is None:
                out["reason"] = "File sentiment_predictions.csv belum ada."
            return out
        pred, pred_path, fallback = lex, lex_path, True
    if comments is None:
        out["reason"] = "comments_with_community.csv belum ada."
        return out

    from src.community_comparison import analysis as an

    source = str(pred["sentiment_source"].iloc[0]) if "sentiment_source" in pred and len(pred) else ""
    pred = pred.drop(columns=["community_id", "community_group"], errors="ignore")
    df = pred.merge(comments[["comment_id", "community_id", "community_group"]], on="comment_id", how="inner")
    df = df[df["sentiment"].isin(LABELS)].copy()
    out.update({"available": True, "source": source, "file": pred_path.name, "fallback": fallback})
    out["baseline"] = source == "lexicon"
    if out["baseline"]:
        ev = read(config.SENTIMENT_OUTPUT_DIR / "sentiment_eval.csv")
        if ev is not None and "metric" in ev:
            m = ev[ev["model"] == "lexicon"].set_index("metric")["value"] if "model" in ev else ev.set_index("metric")["value"]
            out["eval"] = {k: float(m[k]) for k in ("accuracy", "f1_macro") if k in m}
    out["overall"] = {l: float((df["sentiment"] == l).mean()) for l in LABELS}
    out["n"] = int(len(df))
    out["by_community"] = records(an.by_community(df))
    out["residuals"] = records(an.adjusted_residuals(df, "community_id"))
    ts = an.topic_sentiment(df)
    out["topic_sentiment"] = records(ts)
    es = an.entity_sentiment(df)
    out["entity_sentiment"] = records(es)

    tests_path = config.COMPARISON_OUTPUT_DIR / "sentiment_tests.csv"
    if not fallback and tests_path.exists() and mtime(tests_path) >= mtime(pred_path):
        out["tests"] = records(read(tests_path))
    else:
        print("  Menghitung uji statistik sentimen dari label yang dipakai dashboard...")
        out["tests"] = _sentiment_tests(df)

    out["_map"] = dict(zip(df["comment_id"].astype(str), df["sentiment"]))
    return out


def annotation_section() -> dict:
    """Status anotasi tiap LLM dan kesepakatan antar-anotator dari cache yang ada."""
    from src.sentiment_analysis import sentiment as st

    target = None
    clean_path = config.PREPROCESSING_PROCESSED_DIR / "comments_clean.csv"
    if clean_path.exists():
        c = pd.read_csv(clean_path, usecols=["comment_id", "keep_sentiment"], encoding="utf-8-sig")
        target = int((c["keep_sentiment"] == True).sum())  # noqa: E712

    annotators, labels = [], {}
    for a in config.LLM_ANNOTATORS:
        path = config.SENTIMENT_LLM_CACHE_DIR / f"annotator_{a['id']}_{a['name']}.csv"
        row = {"id": a["id"], "name": a["name"], "model": a["model"], "n_done": 0, "n_pending": 0,
               "dist": {l: 0 for l in LABELS}}
        if path.exists():
            cache = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
            ok = cache[cache["label"].isin(LABELS)]
            row["n_done"] = int(len(ok))
            row["n_pending"] = int((cache["label"] == "pending").sum())
            row["dist"] = {l: int((ok["label"] == l).sum()) for l in LABELS}
            labels[a["id"]] = ok.set_index("comment_id")["label"]
        annotators.append(row)

    pairs = []
    ids = sorted(labels)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            common = labels[a].index.intersection(labels[b].index)
            if len(common):
                la, lb = labels[a].loc[common], labels[b].loc[common]
                pairs.append({"a": a, "b": b, "n": int(len(common)),
                              "agreement": float((la.values == lb.values).mean()),
                              "kappa": cohen_kappa(la, lb)})
    fleiss = None
    if len(ids) >= 2:
        common = labels[ids[0]].index
        for k in ids[1:]:
            common = common.intersection(labels[k].index)
        if len(common):
            frame = pd.DataFrame({f"a{k}": labels[k].loc[common] for k in ids})
            summary = st.compute_agreement_summary(frame, list(frame.columns), config.SENTIMENT_FLEISS_TARGET)
            summary["annotators"] = ids
            fleiss = summary

    agreements = {}
    for prefix, key in (("", "full"), ("pilot_", "pilot")):
        df = read(config.SENTIMENT_OUTPUT_DIR / f"{prefix}sentiment_agreement.csv")
        if df is not None and len(df) and int(df["n_comments"].iloc[0] or 0) > 0:
            agreements[key] = records(df)[0]
    return {"target": target, "annotators": annotators, "pairs": pairs, "fleiss_available": fleiss,
            "agreements": agreements, "kappa_target": config.SENTIMENT_FLEISS_TARGET}


def sample_comments(comments: pd.DataFrame | None, sent_map: dict | None) -> dict:
    if comments is None:
        return {}
    topics_path = config.TOPIC_PROCESSED_DIR / "comment_topics.csv"
    topic_map = {}
    if topics_path.exists():
        t = pd.read_csv(topics_path, usecols=["comment_id", "topic_label"], encoding="utf-8-sig")
        topic_map = dict(zip(t["comment_id"].astype(str), t["topic_label"]))
    d = comments[comments["keep_sentiment"]].copy()
    d["comment_id"] = d["comment_id"].astype(str)
    text_col = "text_light" if "text_light" in d.columns else "text_full"
    d["display_text"] = d[text_col].fillna("").astype(str).str.strip()
    if text_col != "text_full" and "text_full" in d.columns:
        empty_mask = d["display_text"] == ""
        d.loc[empty_mask, "display_text"] = d.loc[empty_mask, "text_full"].fillna("").astype(str).str.strip()
    d = d[d["display_text"] != ""]

    out = {}
    for cid, g in d.groupby("community_id"):
        s = g.sample(min(N_SAMPLE_COMMENTS, len(g)), random_state=1)
        out[cid] = [
            {
                "text": str(r.display_text)[:400],
                "topic": topic_map.get(r.comment_id),
                "sentiment": (sent_map or {}).get(r.comment_id),
                "likes": int(r.like_count or 0),
            }
            for r in s.itertuples()
        ]
    return out


def community_profiles(comments: pd.DataFrame | None) -> list[dict]:
    if comments is None:
        return []
    d = comments[comments["keep_sentiment"]]
    g = d.groupby("community_id").agg(n_comments=("comment_id", "size"), n_authors=("author_id", "nunique"),
                                      n_videos=("video_id", "nunique"))
    stats = read(config.COMMUNITY_OUTPUT_DIR / "community_stats.csv")
    st_map = stats.set_index("community_id") if stats is not None else None
    rows = []
    for cid in community_order(g.index):
        r = {"community_id": cid, **{k: int(v) for k, v in g.loc[cid].items()}}
        if st_map is not None and cid in st_map.index:
            s = st_map.loc[cid]
            r.update({"n_nodes": int(s["n_nodes"]), "hub_author_id": s["hub_author_id"],
                      "hub_degree": s["hub_degree"], "dominant_video_share": s["dominant_video_share"],
                      "density_internal": s["density_internal"]})
        rows.append(r)
    return rows


def num(x: float, d: int = 0) -> str:
    """Format angka gaya Indonesia: 0,85 · 12,5."""
    return f"{x:.{d}f}".replace(".", ",")


def key_findings(data: dict) -> list[str]:
    notes = []
    t = data["topics"]
    if t.get("entity_overall"):
        top = t["entity_overall"][:3]
        notes.append("Tokoh teratas: " + ", ".join(
            f"{e['entity']} ({num(e['share_comments'] * 100)}%)" for e in top) + ".")
    if t.get("topics"):
        real = sorted((x for x in t["topics"] if x["topic"] != -1), key=lambda x: -x["n_comments"])[:2]
        out = [x for x in t["topics"] if x["topic"] == -1]
        msg = "Topik terbesar: " + " & ".join(f"{x['label']} ({x['n_comments']:,})".replace(",", ".") for x in real)
        if out:
            msg += f"; outlier {num(out[0]['share_comments'] * 100, 1)}%."
        else:
            msg += "."
        notes.append(msg)
    cs = data["network"].get("community_summary", {})
    if "nmi_nodes_min_size" in cs:
        nmi = float(cs["nmi_nodes_min_size"])
        notes.append(f"Komunitas terikat video asal (NMI {num(nmi, 2)}), berbasis utas satu video.")
    s = data["sentiment"]
    if s.get("available"):
        bc = [r for r in s["by_community"] if r["community_id"] not in (SMALL, NONE)]
        if bc:
            neg = max(bc, key=lambda r: r["share_negatif_comment"])
            pos = min(bc, key=lambda r: r["share_negatif_comment"])
            notes.append(f"Negatif tertinggi di {neg['community_id']} ({neg['share_negatif_comment'] * 100:.0f}%), "
                         f"terendah di {pos['community_id']} ({pos['share_negatif_comment'] * 100:.0f}%).")
        tests = s.get("tests") or []
        perm = [x for x in tests if str(x.get("test", "")).startswith("permutasi")]
        if perm and perm[0].get("p_value") is not None:
            p = perm[0]["p_value"]
            notes.append("Kontrol video (permutasi): beda sentimen antar komunitas "
                         + ("tidak signifikan" if p >= 0.05 else "signifikan")
                         + f" (p = {num(p, 3)}).")
    return notes


# --------------------------------------------------------------------------- #
def collect() -> dict:
    """Kumpulkan semua data dashboard dari outputs/ dan data/processed/."""
    comments = read(config.COMMUNITY_PROCESSED_DIR / "comments_with_community.csv",
                    usecols=["comment_id", "video_id", "author_id", "text_light", "text_full", "like_count",
                             "keep_sentiment", "community_id", "community_group"])
    if comments is not None:
        comments["keep_sentiment"] = comments["keep_sentiment"].astype(bool)
        comments["comment_id"] = comments["comment_id"].astype(str)
        comments["text_light"] = comments["text_light"].fillna("")
        comments["text_full"] = comments["text_full"].fillna("")
        comments["like_count"] = pd.to_numeric(comments["like_count"], errors="coerce").fillna(0)

    sentiment = sentiment_section(comments)
    sent_map = sentiment.pop("_map", None)
    data = {
        "generated_at": datetime.now().strftime("%d-%m-%Y %H:%M"),
        "overview": overview(comments),
        "network": network_section(),
        "topics": topic_section(),
        "sentiment": sentiment,
        "annotation": annotation_section(),
        "communities": community_profiles(comments),
        "samples": sample_comments(comments, sent_map),
        "labels": {"small": SMALL, "none": NONE},
    }
    data["findings"] = key_findings(data)
    return data


def render(data: dict, output: Path) -> None:
    """Sisipkan data ke template, lalu tulis satu file HTML mandiri."""
    payload = json.dumps(clean(data), ensure_ascii=False, separators=(",", ":"))
    payload = payload.replace("</", "<\\/").replace("<!--", "<\\!--")
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DASHBOARD_DATA__", payload)
    output.write_text(html, encoding="utf-8")
    print(f"Tersimpan: {output}  ({output.stat().st_size / 1024:.0f} KB)")
    print("Buka file tersebut di browser (klik dua kali).")


def main() -> None:
    print("Membangun dashboard HTML...")
    data = collect()
    s = data["sentiment"]
    if s["available"]:
        print(f"Sentimen: tersedia dari {s['file']} (sumber: {s['source']})"
              + ("  <- CADANGAN baseline leksikon, hasil 3 LLM belum lengkap" if s.get("fallback") else ""))
    else:
        print(f"Sentimen: belum tersedia — {s.get('reason', '')}")
    render(data, OUTPUT)


if __name__ == "__main__":
    main()
