"""Pembentukan graf interaksi (reply & @mention dalam thread) dari data komentar mentah."""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

import networkx as nx
import pandas as pd

MENTION_PATTERN = re.compile(r"@([A-Za-z0-9_.\-]+)")


def prepare_accounts(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Anonymize channel IDs and map comment_id to the account that wrote it."""
    df = df.copy()
    df["author_id"] = df["author_id"].fillna("").astype(str).str.strip()
    df["author_name"] = df["author_name"].fillna("").astype(str).str.strip()

    df["account_key"] = df["author_id"]
    no_channel = df["account_key"].eq("")
    df.loc[no_channel, "account_key"] = "name:" + df.loc[no_channel, "author_name"].str.lower()
    df.loc[df["account_key"].eq("name:"), "account_key"] = pd.NA

    mapping = {}
    for key in df["account_key"].dropna():
        if key not in mapping:
            mapping[key] = f"user_{len(mapping) + 1:04d}"

    df["author_id"] = df["account_key"].map(mapping)
    handles = df.dropna(subset=["account_key"]).groupby("account_key")["author_name"].last()
    account_map = pd.DataFrame({
        "author_id": list(mapping.values()),
        "channel_id": list(mapping.keys()),
        "handle": [handles.get(key, "") for key in mapping],
    })
    return df, account_map


def _thread_handle_lookup(df: pd.DataFrame) -> Dict[str, List[Tuple[str, str]]]:
    """Map thread_id -> daftar (handle_norm, author_id) terurut dari handle terpanjang.

    Diutamakan pencocokan prefix terpanjang karena YouTube sering menyisipkan
    ``\\u200b@handle`` menempel langsung dengan kata pertama balasan tanpa spasi.
    """
    handle_norm = df["author_name"].fillna("").astype(str).str.strip().str.lower().str.lstrip("@")
    parent_id = df["parent_id"].fillna("").astype(str).str.strip()
    thread_id = parent_id.where(parent_id.ne(""), df["comment_id"].astype(str))

    valid = handle_norm.ne("") & df["author_id"].notna()
    table = pd.DataFrame({
        "thread_id": thread_id[valid],
        "handle_norm": handle_norm[valid],
        "author_id": df.loc[valid, "author_id"],
    })
    lookup: Dict[str, List[Tuple[str, str]]] = {}
    for tid, grp in table.groupby("thread_id", sort=False):
        pairs = dict(zip(grp["handle_norm"], grp["author_id"]))
        lookup[tid] = sorted(pairs.items(), key=lambda item: len(item[0]), reverse=True)
    return lookup


def build_edges_by_video(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bangun edge interaksi per video dari reply dan @mention dalam thread yang sama.

    Aturan target interaksi pada setiap reply:
    1. Jika teks reply mengandung ``@mention`` yang cocok dengan peserta di thread yang sama,
       target diarahkan ke akun yang di-mention (mengatasi struktur reply 1-level YouTube).
    2. Jika tidak ada ``@mention`` yang cocok di thread, target fallback ke penulis komentar
       induk (``parent_id``).
    Self-loop (``source == target``) dipisahkan ke tabel tersendiri.
    """
    prepared, account_map = prepare_accounts(df)
    comment_author = prepared.set_index("comment_id")["author_id"].to_dict()
    handle_lookup = _thread_handle_lookup(prepared)

    parent_series = prepared["parent_id"].fillna("").astype(str).str.strip()
    replies = prepared[parent_series.ne("") & prepared["author_id"].notna()].copy()
    replies["parent_id"] = parent_series.loc[replies.index]
    if "text" not in replies.columns:
        replies["text"] = ""
    replies["text"] = replies["text"].fillna("").astype(str)

    if replies.empty:
        empty_vid = pd.DataFrame(columns=["video_id", "source", "target", "weight"])
        empty_loops = pd.DataFrame(columns=["source", "target", "weight"])
        return empty_vid, empty_loops, account_map

    edge_rows: List[Tuple[str, str, str]] = []
    loop_rows: List[Tuple[str, str]] = []

    for row in replies.itertuples(index=False):
        source = row.author_id
        parent_id = row.parent_id
        parent_author = comment_author.get(parent_id)
        tokens = [match.lower() for match in MENTION_PATTERN.findall(row.text)]

        mention_targets: List[str] = []
        matched_self = False
        if tokens:
            candidates = handle_lookup.get(parent_id, [])
            for token in tokens:
                for handle, author_id in candidates:
                    if token.startswith(handle):
                        if author_id == source:
                            matched_self = True
                        elif author_id not in mention_targets:
                            mention_targets.append(author_id)
                        break

        if mention_targets:
            for target in mention_targets:
                edge_rows.append((row.video_id, source, target))
        elif pd.notna(parent_author):
            if parent_author == source:
                loop_rows.append((source, parent_author))
            else:
                edge_rows.append((row.video_id, source, parent_author))
        elif matched_self:
            loop_rows.append((source, source))

    if edge_rows:
        edges_vid = (
            pd.DataFrame(edge_rows, columns=["video_id", "source", "target"])
            .groupby(["video_id", "source", "target"])
            .size()
            .rename("weight")
            .reset_index()
        )
    else:
        edges_vid = pd.DataFrame(columns=["video_id", "source", "target", "weight"])

    if loop_rows:
        loops = (
            pd.DataFrame(loop_rows, columns=["source", "target"])
            .groupby(["source", "target"])
            .size()
            .rename("weight")
            .reset_index()
        )
    else:
        loops = pd.DataFrame(columns=["source", "target", "weight"])

    return edges_vid, loops, account_map


def build_edges(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return aggregated reply/@mention edges, self-loops, and anonymized account_map."""
    edges_vid, loops, account_map = build_edges_by_video(df)
    if edges_vid.empty:
        return pd.DataFrame(columns=["source", "target", "weight"]), loops, account_map

    edges = (
        edges_vid.groupby(["source", "target"])["weight"]
        .sum()
        .reset_index()
        .sort_values(["weight", "source", "target"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    return edges, loops, account_map


def build_graph(edges: pd.DataFrame) -> nx.DiGraph:
    g = nx.DiGraph()
    for row in edges.itertuples(index=False):
        g.add_edge(row.source, row.target, weight=int(row.weight))
    return g
