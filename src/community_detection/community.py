"""Deteksi komunitas dan full-grid hyperparameter tuning pada graf interaksi."""

from itertools import combinations, product
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import igraph as ig
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

SMALL_LABEL = "kecil"


def to_undirected_weighted(g: nx.DiGraph) -> nx.Graph:
    u = nx.Graph()
    u.add_nodes_from(g.nodes(data=True))
    for source, target, data in g.edges(data=True):
        weight = int(data.get("weight", 1))
        if u.has_edge(source, target):
            u[source][target]["weight"] += weight
        else:
            u.add_edge(source, target, weight=weight)
    return u


def largest_connected_component(u: nx.Graph) -> nx.Graph:
    """Ambil komponen terhubung terbesar (LCC) dari graf tak berarah."""
    if u.number_of_nodes() == 0:
        return u.copy()
    lcc = max(nx.connected_components(u), key=len)
    return u.subgraph(lcc).copy()


def _to_igraph(u: nx.Graph) -> Tuple[ig.Graph, List[str]]:
    nodes = list(u.nodes)
    index = {node: i for i, node in enumerate(nodes)}
    graph = ig.Graph(
        n=len(nodes),
        edges=[(index[source], index[target]) for source, target in u.edges()],
        directed=False,
    )
    graph.es["weight"] = [data.get("weight", 1) for _, _, data in u.edges(data=True)]
    return graph, nodes


def run_louvain(
    u: nx.Graph,
    resolution: float,
    seed: int,
    *,
    use_weights: bool = True,
    threshold: float = 1e-7,
    max_level: Optional[int] = None,
) -> List[Set[str]]:
    communities = nx.community.louvain_communities(
        u,
        weight="weight" if use_weights else None,
        resolution=resolution,
        threshold=threshold,
        max_level=max_level,
        seed=seed,
    )
    return [set(community) for community in communities]


def run_leiden(
    u: nx.Graph,
    resolution: float,
    seed: int,
    *,
    objective_function: str = "modularity",
    use_weights: bool = True,
    beta: float = 0.01,
    n_iterations: int = -1,
    _prebuilt: Optional[Tuple[ig.Graph, List[str]]] = None,
) -> List[Set[str]]:
    random.seed(seed)
    graph, nodes = _prebuilt if _prebuilt is not None else _to_igraph(u)
    partition = graph.community_leiden(
        objective_function=objective_function,
        weights="weight" if use_weights else None,
        resolution=resolution,
        beta=beta,
        n_iterations=n_iterations,
    )
    groups: Dict[int, Set[str]] = {}
    for node, community in zip(nodes, partition.membership):
        groups.setdefault(community, set()).add(node)
    return list(groups.values())


ALGORITHMS = {"louvain": run_louvain, "leiden": run_leiden}


def modularity(u: nx.Graph, communities: Sequence[Set[str]], use_weights: bool = True) -> float:
    return nx.community.modularity(u, communities, weight="weight" if use_weights else None)


def labels_of(communities: Sequence[Set[str]], nodes: Sequence[str]) -> np.ndarray:
    labels = {}
    for community_id, community in enumerate(communities):
        for node in community:
            labels[node] = community_id
    return np.array([labels[node] for node in nodes])


def run_many(
    u: nx.Graph,
    algorithm: str,
    resolution: float,
    seeds: Sequence[int],
    **kwargs: Any,
) -> List[List[Set[str]]]:
    runner = ALGORITHMS[algorithm]
    if algorithm == "leiden" and "_prebuilt" not in kwargs:
        kwargs = {**kwargs, "_prebuilt": _to_igraph(u)}
    return [runner(u, resolution, seed, **kwargs) for seed in seeds]


def summarize_runs(
    u: nx.Graph,
    runs: Sequence[Sequence[Set[str]]],
    min_size: int,
) -> Dict[str, float]:
    nodes = list(u.nodes)
    modularities = [modularity(u, run, use_weights=True) for run in runs]
    label_runs = [labels_of(run, nodes) for run in runs]
    ari_values = [
        adjusted_rand_score(left, right)
        for left, right in combinations(label_runs, 2)
    ] or [1.0]

    community_counts = [len(run) for run in runs]
    min_size_counts = [
        sum(1 for community in run if len(community) >= min_size)
        for run in runs
    ]
    node_shares = [
        sum(len(community) for community in run if len(community) >= min_size) / len(nodes)
        for run in runs
    ]
    min_sizes = [min(len(c) for c in run) for run in runs]
    max_sizes = [max(len(c) for c in run) for run in runs]

    return {
        "n_runs": len(runs),
        "modularity_mean": float(np.mean(modularities)),
        "modularity_std": float(np.std(modularities)),
        "n_communities_mean": float(np.mean(community_counts)),
        "n_communities_min_size_mean": float(np.mean(min_size_counts)),
        "share_nodes_in_min_size_mean": float(np.mean(node_shares)),
        "min_community_size_mean": float(np.mean(min_sizes)),
        "max_community_size_mean": float(np.mean(max_sizes)),
        "ari_pairwise_mean": float(np.mean(ari_values)),
        "ari_pairwise_min": float(np.min(ari_values)),
    }


def sweep(
    u: nx.Graph,
    resolutions: Sequence[float],
    seeds: Sequence[int],
    min_size: int,
) -> pd.DataFrame:
    rows = []
    prebuilt = _to_igraph(u)
    for algorithm in ALGORITHMS:
        for resolution in resolutions:
            extra = {"_prebuilt": prebuilt} if algorithm == "leiden" else {}
            runs = run_many(u, algorithm, resolution, seeds, **extra)
            rows.append({
                "algorithm": algorithm,
                "resolution": resolution,
                **summarize_runs(u, runs, min_size),
            })
    return pd.DataFrame(rows)


def full_grid_tuning(
    u: nx.Graph,
    leiden_modularity_grid: Dict[str, Sequence[Any]],
    leiden_cpm_grid: Dict[str, Sequence[Any]],
    louvain_grid: Dict[str, Sequence[Any]],
    seeds: Sequence[int],
    min_size: int,
) -> pd.DataFrame:
    """Jalankan full-grid hyperparameter tuning untuk seluruh parameter Leiden dan Louvain.

    Semua hasil dievaluasi dengan metrik seragam pada graf yang sama:
    - weighted modularity (``modularity_mean``, ``modularity_std``)
    - jumlah komunitas total & jumlah komunitas >= ``min_size``
    - cakupan node dalam komunitas >= ``min_size``
    - ukuran komunitas terkecil & terbesar
    - kestabilan antar-seed (``ari_pairwise_mean``, ``ari_pairwise_min``)
    - rata-rata waktu eksekusi per run (``runtime_ms_mean``)
    """
    rows: List[Dict[str, Any]] = []
    prebuilt = _to_igraph(u)

    # 1 & 2. Full Cartesian grid untuk Leiden (modularity dan CPM)
    for grid in (leiden_modularity_grid, leiden_cpm_grid):
        for objective, use_weights, resolution, beta, n_iterations in product(
            grid["objective_function"],
            grid["use_weights"],
            grid["resolution"],
            grid["beta"],
            grid["n_iterations"],
        ):
            t0 = time.perf_counter()
            runs = [
                run_leiden(
                    u,
                    resolution=resolution,
                    seed=seed,
                    objective_function=objective,
                    use_weights=use_weights,
                    beta=beta,
                    n_iterations=n_iterations,
                    _prebuilt=prebuilt,
                )
                for seed in seeds
            ]
            runtime_ms = (time.perf_counter() - t0) * 1000.0 / max(len(seeds), 1)
            rows.append({
                "algorithm": "leiden",
                "objective_function": objective,
                "use_weights": use_weights,
                "resolution": resolution,
                "beta": beta,
                "n_iterations": n_iterations,
                "threshold": np.nan,
                "max_level": "",
                **summarize_runs(u, runs, min_size),
                "runtime_ms_mean": round(runtime_ms, 3),
            })

    # 3. Full Cartesian grid untuk Louvain
    for use_weights, resolution, threshold, max_level in product(
        louvain_grid["use_weights"],
        louvain_grid["resolution"],
        louvain_grid["threshold"],
        louvain_grid["max_level"],
    ):
        t0 = time.perf_counter()
        runs = [
            run_louvain(
                u,
                resolution=resolution,
                seed=seed,
                use_weights=use_weights,
                threshold=threshold,
                max_level=max_level,
            )
            for seed in seeds
        ]
        runtime_ms = (time.perf_counter() - t0) * 1000.0 / max(len(seeds), 1)
        rows.append({
            "algorithm": "louvain",
            "objective_function": "modularity",
            "use_weights": use_weights,
            "resolution": resolution,
            "beta": np.nan,
            "n_iterations": np.nan,
            "threshold": threshold,
            "max_level": "None" if max_level is None else str(max_level),
            **summarize_runs(u, runs, min_size),
            "runtime_ms_mean": round(runtime_ms, 3),
        })

    df = pd.DataFrame(rows)
    return df.sort_values(
        ["modularity_mean", "ari_pairwise_mean", "share_nodes_in_min_size_mean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def best_tuning_summary(tuning: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan konfigurasi terbaik per (algorithm, objective_function) dan rentang jumlah komunitas."""
    selections: List[pd.DataFrame] = []

    # Terbaik secara keseluruhan per (algorithm, objective_function)
    for (alg, obj), grp in tuning.groupby(["algorithm", "objective_function"], sort=False):
        best = grp.sort_values(
            ["modularity_mean", "ari_pairwise_mean", "share_nodes_in_min_size_mean"],
            ascending=[False, False, False],
        ).head(1).copy()
        best.insert(0, "selection_criterion", f"best_modularity ({alg}/{obj})")
        selections.append(best)

    # Terbaik untuk jumlah komunitas ringkas (6-12 komunitas) per (algorithm, objective_function)
    compact = tuning[
        (tuning["n_communities_min_size_mean"] >= 6)
        & (tuning["n_communities_min_size_mean"] <= 12)
        & (tuning["share_nodes_in_min_size_mean"] >= 0.90)
    ]
    for (alg, obj), grp in compact.groupby(["algorithm", "objective_function"], sort=False):
        best = grp.sort_values(
            ["ari_pairwise_mean", "modularity_mean", "share_nodes_in_min_size_mean"],
            ascending=[False, False, False],
        ).head(1).copy()
        best.insert(0, "selection_criterion", f"best_compact_6_to_12 ({alg}/{obj})")
        selections.append(best)

    if not selections:
        return pd.DataFrame()
    return pd.concat(selections, ignore_index=True)


def medoid_partition(
    u: nx.Graph,
    runs: Sequence[Sequence[Set[str]]],
) -> List[Set[str]]:
    if len(runs) == 1:
        return list(runs[0])

    nodes = list(u.nodes)
    label_runs = [labels_of(run, nodes) for run in runs]
    scores = []
    for i in range(len(label_runs)):
        others = [
            adjusted_rand_score(label_runs[i], label_runs[j])
            for j in range(len(label_runs))
            if i != j
        ]
        scores.append(float(np.mean(others)))
    return list(runs[int(np.argmax(scores))])


def assign_labels(
    communities: Sequence[Set[str]],
    min_size: int,
    extra_small_nodes: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    community_number = 0
    for community in sorted(communities, key=len, reverse=True):
        if len(community) >= min_size:
            community_number += 1
            label = f"C{community_number:02d}"
        else:
            label = SMALL_LABEL
        for node in community:
            mapping[node] = label
    if extra_small_nodes is not None:
        for node in extra_small_nodes:
            mapping.setdefault(node, SMALL_LABEL)
    return mapping


def edges_by_video(raw_comments: pd.DataFrame) -> pd.DataFrame:
    from src.network_analysis.network import build_edges_by_video

    edges_vid, _, _ = build_edges_by_video(raw_comments)
    return edges_vid


def primary_video(edges: pd.DataFrame) -> pd.Series:
    long = edges.melt(
        id_vars=["video_id", "weight"],
        value_vars=["source", "target"],
        value_name="author_id",
    )
    weights = long.groupby(["author_id", "video_id"])["weight"].sum().reset_index()
    weights = weights.sort_values(
        ["author_id", "weight", "video_id"],
        ascending=[True, False, True],
    )
    return weights.drop_duplicates("author_id").set_index("author_id")["video_id"]


def community_stats(
    u: nx.Graph,
    mapping: Dict[str, str],
    edges: pd.DataFrame,
    lcc_nodes: Optional[Set[str]] = None,
) -> pd.DataFrame:
    rows = []
    labels = sorted(set(mapping.values()), key=lambda value: (value == SMALL_LABEL, value))

    edge_data = edges.copy()
    edge_data["source_community"] = edge_data["source"].map(mapping)
    edge_data["target_community"] = edge_data["target"].map(mapping)

    for label in labels:
        members = [node for node, community in mapping.items() if community == label]
        subgraph = u.subgraph(members)
        degree = sorted(subgraph.degree(weight="weight"), key=lambda item: item[1], reverse=True)

        internal = edge_data[
            edge_data["source_community"].eq(label)
            & edge_data["target_community"].eq(label)
        ]
        video_weights = internal.groupby("video_id")["weight"].sum()
        dominant_video = video_weights.idxmax() if len(video_weights) else ""
        dominant_share = (
            float(video_weights.max() / video_weights.sum())
            if len(video_weights)
            else np.nan
        )

        row = {
            "community_id": label,
            "n_nodes": len(members),
            "n_edges_internal": subgraph.number_of_edges(),
            "density_internal": nx.density(subgraph) if len(members) > 1 else np.nan,
            "hub_author_id": degree[0][0] if degree else "",
            "hub_degree": degree[0][1] if degree else 0,
            "dominant_video_id": dominant_video,
            "dominant_video_share": dominant_share,
        }
        if lcc_nodes is not None:
            row["n_nodes_in_lcc"] = sum(1 for node in members if node in lcc_nodes)
        rows.append(row)
    return pd.DataFrame(rows)


def video_association(
    mapping: Dict[str, str],
    primary_videos: pd.Series,
) -> Dict[str, float]:
    nodes = [node for node in mapping if node in primary_videos.index]
    communities = [mapping[node] for node in nodes]
    videos = [primary_videos[node] for node in nodes]
    major = [i for i, label in enumerate(communities) if label != SMALL_LABEL]

    return {
        "nmi_all_nodes": float(normalized_mutual_info_score(communities, videos)),
        "ari_all_nodes": float(adjusted_rand_score(communities, videos)),
        "nmi_nodes_min_size": float(normalized_mutual_info_score(
            [communities[i] for i in major],
            [videos[i] for i in major],
        )) if major else np.nan,
        "ari_nodes_min_size": float(adjusted_rand_score(
            [communities[i] for i in major],
            [videos[i] for i in major],
        )) if major else np.nan,
    }


def annotate_graph_for_gephi(
    directed: nx.DiGraph,
    undirected: nx.Graph,
    mapping: Dict[str, str],
    lcc_nodes: Set[str],
    owner_ids: Set[str],
) -> nx.DiGraph:
    """Tambahkan atribut komunitas dan topologi ke graf berarah untuk visualisasi di Gephi."""
    annotated = directed.copy()
    core_num = nx.core_number(undirected)
    deg = dict(undirected.degree())
    wdeg = dict(undirected.degree(weight="weight"))
    in_deg = dict(directed.in_degree())
    out_deg = dict(directed.out_degree())

    for node in annotated.nodes:
        cid = mapping.get(node, SMALL_LABEL)
        annotated.nodes[node]["community_id"] = str(cid)
        annotated.nodes[node]["in_lcc"] = bool(node in lcc_nodes)
        annotated.nodes[node]["is_main_community"] = bool(cid != SMALL_LABEL)
        annotated.nodes[node]["degree"] = int(deg.get(node, 0))
        annotated.nodes[node]["weighted_degree"] = int(wdeg.get(node, 0))
        annotated.nodes[node]["in_degree"] = int(in_deg.get(node, 0))
        annotated.nodes[node]["out_degree"] = int(out_deg.get(node, 0))
        annotated.nodes[node]["k_core"] = int(core_num.get(node, 0))
        annotated.nodes[node]["is_channel_owner"] = bool(node in owner_ids)
    return annotated
