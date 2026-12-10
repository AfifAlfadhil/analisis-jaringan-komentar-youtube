"""Deteksi komunitas + full-grid hyperparameter tuning pada graf interaksi YouTube.

Fokus pada komponen terhubung terbesar (LCC) agar ratusan komponen kecil terpisah
tidak mencemari jumlah komunitas maupun modularitas, serta mengekspor:
- hasil full-grid hyperparameter tuning semua parameter Leiden & Louvain;
- ringkasan konfigurasi terbaik;
- visualisasi kurva trade-off resolusi serta peta jaringan komunitas LCC asli;
- graf siap-buka untuk Gephi (LCC penuh, inti 2-core LCC, dan graf penuh).
"""

import argparse
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import config
from src.community_detection import community as cm

COMMUNITY_PALETTE = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#393b79",
    "#637939",
    "#7f7f7f",
]


def save_resolution_tradeoff_plot(sweep: pd.DataFrame, out_path: Path) -> None:
    """Simpan kurva trade-off sederhana (2 panel): Modularitas dan Jumlah Komunitas vs Resolusi."""
    leiden = sweep[sweep["algorithm"] == "leiden"].sort_values("resolution")
    louvain = sweep[sweep["algorithm"] == "louvain"].sort_values("resolution")
    chosen_res = float(config.COMMUNITY_RESOLUTION)
    chosen_row = leiden.loc[(leiden["resolution"] - chosen_res).abs().idxmin()]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220)

    # Panel (a): Modularitas
    ax = axes[0]
    ax.plot(
        leiden["resolution"],
        leiden["modularity_mean"],
        "-o",
        color="#1d5fa7",
        linewidth=2.2,
        markersize=6,
        label="Leiden (berbobot)",
    )
    ax.plot(
        louvain["resolution"],
        louvain["modularity_mean"],
        "--s",
        color="#8b95a5",
        linewidth=1.8,
        markersize=5.5,
        label="Louvain (berbobot)",
    )
    ax.axvline(chosen_res, color="#c0392b", linestyle=":", linewidth=1.5)
    ax.scatter(
        [chosen_res],
        [chosen_row["modularity_mean"]],
        color="#c0392b",
        s=75,
        zorder=5,
    )
    ax.annotate(
        f"Terpilih (γ = {chosen_res:.2f}, Q = {chosen_row['modularity_mean']:.3f})",
        xy=(chosen_res, float(chosen_row["modularity_mean"])),
        xytext=(chosen_res + 0.14, float(chosen_row["modularity_mean"]) - 0.045),
        fontsize=8.5,
        fontweight="bold",
        color="#96281b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdecea", ec="#e6b0aa", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
    )
    ax.set_title("(a) Modularitas (Q) terhadap Resolusi", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Resolusi (γ)", fontsize=9.5)
    ax.set_ylabel("Modularitas Rata-rata (Q)", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Jumlah Komunitas
    ax = axes[1]
    ax.axhspan(6, 12, color="#d4efdf", alpha=0.5, label="Zona kompak (6–12 komunitas)")
    ax.plot(
        leiden["resolution"],
        leiden["n_communities_mean"],
        "-o",
        color="#1d5fa7",
        linewidth=2.2,
        markersize=6,
    )
    ax.plot(
        louvain["resolution"],
        louvain["n_communities_mean"],
        "--s",
        color="#8b95a5",
        linewidth=1.8,
        markersize=5.5,
    )
    ax.axvline(chosen_res, color="#c0392b", linestyle=":", linewidth=1.5)
    ax.scatter(
        [chosen_res],
        [chosen_row["n_communities_mean"]],
        color="#c0392b",
        s=75,
        zorder=5,
    )
    ax.annotate(
        f"{int(round(float(chosen_row['n_communities_mean'])))} komunitas (100% LCC)",
        xy=(chosen_res, float(chosen_row["n_communities_mean"])),
        xytext=(chosen_res + 0.26, 9.0),
        fontsize=8.5,
        fontweight="bold",
        color="#96281b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdecea", ec="#e6b0aa", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2),
    )
    ax.set_title("(b) Jumlah Komunitas terhadap Resolusi", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Resolusi (γ)", fontsize=9.5)
    ax.set_ylabel("Jumlah Komunitas", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles0, labels0 = axes[0].get_legend_handles_labels()
    handles1, labels1 = axes[1].get_legend_handles_labels()
    fig.legend(
        handles0 + handles1,
        labels0 + labels1,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=8.8,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_community_network_plot(
    lcc_graph: nx.Graph,
    mapping: Dict[str, str],
    stats: pd.DataFrame,
    out_path: Path,
) -> None:
    """Visualisasikan graf LCC asli (1.238 simpul, 1.468 sisi) beserta ukuran 11 komunitas."""
    major_stats = (
        stats[stats["community_id"] != "kecil"]
        .sort_values("n_nodes", ascending=False)
        .reset_index(drop=True)
    )
    comm_ids = list(major_stats["community_id"])
    color_map = {
        cid: COMMUNITY_PALETTE[idx % len(COMMUNITY_PALETTE)]
        for idx, cid in enumerate(comm_ids)
    }

    # Hitung tata letak deterministik langsung dari graf LCC asli
    pos = nx.spring_layout(lcc_graph, k=2.2 / np.sqrt(lcc_graph.number_of_nodes()), iterations=120, seed=42)

    fig, (ax_net, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(11.2, 5.0),
        dpi=220,
        gridspec_kw={"width_ratios": [1.22, 1.0]},
    )

    # Panel (a): Peta Jaringan LCC Asli
    edge_segments = [(pos[u], pos[v]) for u, v in lcc_graph.edges()]
    from matplotlib.collections import LineCollection

    lc = LineCollection(edge_segments, colors="#c9d1d9", linewidths=0.45, alpha=0.6, zorder=1)
    ax_net.add_collection(lc)

    degrees = dict(lcc_graph.degree())
    nodes_ordered = sorted(lcc_graph.nodes(), key=lambda n: degrees[n])
    xs = [pos[n][0] for n in nodes_ordered]
    ys = [pos[n][1] for n in nodes_ordered]
    node_colors = [color_map.get(mapping[n], "#999999") for n in nodes_ordered]
    node_sizes = [10 + 4.8 * np.sqrt(degrees[n]) for n in nodes_ordered]

    ax_net.scatter(
        xs,
        ys,
        s=node_sizes,
        c=node_colors,
        edgecolors="white",
        linewidths=0.35,
        alpha=0.92,
        zorder=2,
    )

    # Label bersih di median koordinat setiap komunitas
    for cid in comm_ids:
        c_nodes = [n for n in lcc_graph.nodes() if mapping[n] == cid]
        if not c_nodes:
            continue
        cx = float(np.median([pos[n][0] for n in c_nodes]))
        cy = float(np.median([pos[n][1] for n in c_nodes]))
        ax_net.text(
            cx,
            cy,
            cid,
            fontsize=8.2,
            fontweight="bold",
            color="#111111",
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.22",
                fc="white",
                ec=color_map[cid],
                lw=1.3,
                alpha=0.92,
            ),
            zorder=4,
        )

    ax_net.set_title(
        f"(a) Peta Jaringan {len(comm_ids)} Komunitas LCC ({lcc_graph.number_of_nodes():,} Akun)".replace(",", "."),
        fontsize=10.5,
        fontweight="bold",
        pad=8,
    )
    ax_net.axis("off")

    # Panel (b): Jumlah Akun per Komunitas (sederhana & bersih)
    y_pos = np.arange(len(major_stats))
    bar_colors = [color_map[cid] for cid in major_stats["community_id"]]
    bars = ax_bar.barh(
        y_pos,
        major_stats["n_nodes"],
        color=bar_colors,
        edgecolor="#333333",
        linewidth=0.6,
        height=0.72,
    )
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(major_stats["community_id"], fontsize=9.2, fontweight="bold")
    ax_bar.invert_yaxis()
    max_n = int(major_stats["n_nodes"].max())
    ax_bar.set_xlim(0, max_n * 1.22)
    for bar, n_val in zip(bars, major_stats["n_nodes"]):
        ax_bar.text(
            bar.get_width() + max_n * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{int(n_val)} akun",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#222222",
        )
    ax_bar.set_title("(b) Jumlah Akun per Komunitas Utama", fontsize=10.5, fontweight="bold", pad=8)
    ax_bar.set_xlabel("Jumlah Akun (Simpul)", fontsize=9.5)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Pakai ulang community_hyperparameter_tuning.csv yang sudah ada.",
    )
    args = parser.parse_args()

    graph = nx.read_graphml(config.NETWORK_GRAPH_DIR / "network.graphml")
    undirected = cm.to_undirected_weighted(graph)
    all_nodes = list(undirected.nodes)
    seeds = list(range(config.COMMUNITY_N_SEEDS))
    tuning_seeds = list(range(config.COMMUNITY_TUNING_N_SEEDS))

    lcc_graph = cm.largest_connected_component(undirected)
    lcc_nodes = set(lcc_graph.nodes)
    outside_lcc_nodes = [node for node in all_nodes if node not in lcc_nodes]

    # Jalankan tuning & deteksi komunitas utama pada LCC (100% terhubung)
    target_graph = lcc_graph if config.COMMUNITY_SCOPE == "lcc" else undirected
    target_nodes = list(target_graph.nodes)

    tuning_path = config.COMMUNITY_OUTPUT_DIR / "community_hyperparameter_tuning.csv"
    best_path = config.COMMUNITY_OUTPUT_DIR / "community_hyperparameter_best.csv"
    if args.skip_tuning and tuning_path.exists():
        tuning = pd.read_csv(tuning_path)
        tuning_best = cm.best_tuning_summary(tuning)
        tuning_best.to_csv(best_path, index=False)
        print(f"Memakai ulang hasil full-grid: {tuning_path} ({len(tuning)} kombinasi).", flush=True)
    else:
        print("Menjalankan full-grid hyperparameter tuning (Leiden modularity, Leiden CPM, Louvain)...", flush=True)
        tuning = cm.full_grid_tuning(
            target_graph,
            config.COMMUNITY_LEIDEN_MODULARITY_GRID,
            config.COMMUNITY_LEIDEN_CPM_GRID,
            config.COMMUNITY_LOUVAIN_GRID,
            tuning_seeds,
            config.COMMUNITY_MIN_SIZE,
        )
        tuning_best = cm.best_tuning_summary(tuning)
        tuning.to_csv(tuning_path, index=False)
        tuning_best.to_csv(best_path, index=False)
        print(f"Full-grid selesai: {len(tuning)} kombinasi ({len(tuning) * len(tuning_seeds)} run).", flush=True)

    sweep_path = config.COMMUNITY_OUTPUT_DIR / "community_sweep.csv"
    if args.skip_tuning and sweep_path.exists():
        sweep = pd.read_csv(sweep_path)
    else:
        sweep = cm.sweep(
            target_graph,
            config.COMMUNITY_RESOLUTIONS,
            seeds,
            config.COMMUNITY_MIN_SIZE,
        )
        sweep.to_csv(sweep_path, index=False)

    final_kwargs = (
        {
            "objective_function": config.COMMUNITY_OBJECTIVE,
            "use_weights": config.COMMUNITY_USE_WEIGHTS,
            "beta": config.COMMUNITY_BETA,
            "n_iterations": config.COMMUNITY_N_ITERATIONS,
        }
        if config.COMMUNITY_ALGORITHM == "leiden"
        else {"use_weights": config.COMMUNITY_USE_WEIGHTS}
    )
    runs = cm.run_many(
        target_graph,
        config.COMMUNITY_ALGORITHM,
        config.COMMUNITY_RESOLUTION,
        seeds,
        **final_kwargs,
    )
    final_run_summary = cm.summarize_runs(target_graph, runs, config.COMMUNITY_MIN_SIZE)
    communities = cm.medoid_partition(target_graph, runs)
    mapping = cm.assign_labels(
        communities,
        config.COMMUNITY_MIN_SIZE,
        extra_small_nodes=outside_lcc_nodes if config.COMMUNITY_SCOPE == "lcc" else None,
    )

    deg = dict(undirected.degree())
    core_num = nx.core_number(undirected)
    assignment = pd.DataFrame({
        "author_id": all_nodes,
        "community_id": [mapping[node] for node in all_nodes],
        "in_lcc": [node in lcc_nodes for node in all_nodes],
        "degree": [int(deg[node]) for node in all_nodes],
        "k_core": [int(core_num[node]) for node in all_nodes],
    }).sort_values(["community_id", "in_lcc", "author_id"], ascending=[True, False, True]).reset_index(drop=True)

    raw_comments = pd.read_csv(
        config.RAW_COMMENTS_PATH,
        dtype=str,
        keep_default_na=False,
    )
    edges = cm.edges_by_video(raw_comments)
    stats = cm.community_stats(undirected, mapping, edges, lcc_nodes=lcc_nodes)
    primary = cm.primary_video(edges)
    association = cm.video_association(mapping, primary)

    assignment.to_csv(config.COMMUNITY_OUTPUT_DIR / "community_assignment.csv", index=False)
    stats.to_csv(config.COMMUNITY_OUTPUT_DIR / "community_stats.csv", index=False)

    mod_target = cm.modularity(target_graph, communities)
    n_major = sum(1 for community in communities if len(community) >= config.COMMUNITY_MIN_SIZE)
    nodes_major = sum(len(community) for community in communities if len(community) >= config.COMMUNITY_MIN_SIZE)
    nodes_small_lcc = len(lcc_nodes) - nodes_major if config.COMMUNITY_SCOPE == "lcc" else (
        sum(len(community) for community in communities if len(community) < config.COMMUNITY_MIN_SIZE)
    )

    summary_rows = [
        {"metric": "community_scope", "value": config.COMMUNITY_SCOPE},
        {"metric": "algorithm_final", "value": config.COMMUNITY_ALGORITHM},
        {"metric": "objective_final", "value": config.COMMUNITY_OBJECTIVE},
        {"metric": "use_weights_final", "value": config.COMMUNITY_USE_WEIGHTS},
        {"metric": "resolution_final", "value": config.COMMUNITY_RESOLUTION},
        {"metric": "beta_final", "value": config.COMMUNITY_BETA},
        {"metric": "n_iterations_final", "value": config.COMMUNITY_N_ITERATIONS},
        {"metric": "n_seeds", "value": len(seeds)},
        {"metric": "tuning_n_configs", "value": len(tuning)},
        {"metric": "tuning_n_seeds", "value": len(tuning_seeds)},
        {"metric": "full_nodes", "value": undirected.number_of_nodes()},
        {"metric": "full_edges_undirected", "value": undirected.number_of_edges()},
        {"metric": "lcc_nodes", "value": lcc_graph.number_of_nodes()},
        {"metric": "lcc_edges_undirected", "value": lcc_graph.number_of_edges()},
        {"metric": "modularity_final", "value": mod_target},
        {"metric": "modularity_final_lcc_only", "value": mod_target},
        {"metric": "ari_pairwise_mean_final", "value": final_run_summary["ari_pairwise_mean"]},
        {"metric": "ari_pairwise_min_final", "value": final_run_summary["ari_pairwise_min"]},
        {"metric": "n_communities_final", "value": len(communities)},
        {"metric": "n_communities_min_size", "value": n_major},
        {"metric": "nodes_in_min_size_communities", "value": nodes_major},
        {"metric": "share_lcc_nodes_in_min_size", "value": nodes_major / len(lcc_nodes)},
        {"metric": "nodes_small_in_lcc", "value": nodes_small_lcc},
        {"metric": "nodes_outside_lcc", "value": len(outside_lcc_nodes)},
    ]
    for metric, value in association.items():
        summary_rows.append({"metric": metric, "value": value})

    louvain_runs = cm.run_many(
        target_graph,
        "louvain",
        config.COMMUNITY_RESOLUTION,
        seeds,
        use_weights=config.COMMUNITY_USE_WEIGHTS,
    )
    louvain = cm.medoid_partition(target_graph, louvain_runs)
    louvain_labels = cm.labels_of(louvain, target_nodes)
    leiden_labels = cm.labels_of(communities, target_nodes)
    summary_rows.append({
        "metric": "ari_louvain_vs_leiden",
        "value": adjusted_rand_score(louvain_labels, leiden_labels),
    })

    videos = pd.read_csv(config.RAW_VIDEOS_PATH, dtype=str)
    account_map = pd.read_csv(config.NETWORK_PROCESSED_DIR / "author_map.csv", dtype=str)
    owner_ids = set(
        account_map.loc[
            account_map["channel_id"].isin(set(videos["channel_id"])),
            "author_id",
        ]
    )
    without_owners = target_graph.copy()
    removed_owners = owner_ids & set(without_owners.nodes)
    without_owners.remove_nodes_from(removed_owners)
    without_owner_runs = cm.run_many(
        without_owners,
        config.COMMUNITY_ALGORITHM,
        config.COMMUNITY_RESOLUTION,
        seeds,
        **final_kwargs,
    )
    without_owner_partition = cm.medoid_partition(without_owners, without_owner_runs)
    shared_nodes = [node for node in without_owners.nodes if node in mapping]
    without_owner_labels = cm.labels_of(without_owner_partition, shared_nodes)
    original_labels = cm.labels_of(communities, shared_nodes)
    summary_rows.extend([
        {"metric": "without_owners_n_removed", "value": len(removed_owners)},
        {"metric": "without_owners_modularity", "value": cm.modularity(
            without_owners,
            without_owner_partition,
        )},
        {"metric": "without_owners_ari", "value": adjusted_rand_score(
            original_labels,
            without_owner_labels,
        )},
    ])
    pd.DataFrame(summary_rows).to_csv(
        config.COMMUNITY_OUTPUT_DIR / "community_summary.csv",
        index=False,
    )

    # Simpan grafik resmi langsung dari hasil sweep dan graf LCC asli
    tradeoff_fig = config.COMMUNITY_FIGURES_DIR / "resolution_tradeoff.png"
    network_fig = config.COMMUNITY_FIGURES_DIR / "community_profile_and_network.png"
    save_resolution_tradeoff_plot(sweep, tradeoff_fig)
    save_community_network_plot(lcc_graph, mapping, stats, network_fig)

    # Ekspor graf siap-buka untuk Gephi
    annotated_full = cm.annotate_graph_for_gephi(
        graph, undirected, mapping, lcc_nodes, owner_ids
    )
    annotated_lcc = annotated_full.subgraph(lcc_nodes).copy()
    core2_nodes = set(nx.k_core(lcc_graph, k=2).nodes)
    annotated_core2 = annotated_full.subgraph(core2_nodes).copy()

    nx.write_gexf(annotated_lcc, config.COMMUNITY_GRAPH_DIR / "network_community_lcc.gexf")
    nx.write_graphml(annotated_lcc, config.COMMUNITY_GRAPH_DIR / "network_community_lcc.graphml")
    nx.write_gexf(annotated_core2, config.COMMUNITY_GRAPH_DIR / "network_community_lcc_2core.gexf")
    nx.write_graphml(annotated_core2, config.COMMUNITY_GRAPH_DIR / "network_community_lcc_2core.graphml")
    nx.write_gexf(annotated_full, config.COMMUNITY_GRAPH_DIR / "network_community_full.gexf")

    print(
        f"Graf penuh: {undirected.number_of_nodes()} akun, {undirected.number_of_edges()} hubungan | "
        f"LCC: {lcc_graph.number_of_nodes()} akun, {lcc_graph.number_of_edges()} hubungan"
    )
    print(
        f"Scope: {config.COMMUNITY_SCOPE} | {config.COMMUNITY_ALGORITHM} "
        f"(obj={config.COMMUNITY_OBJECTIVE}, res={config.COMMUNITY_RESOLUTION}, "
        f"weights={config.COMMUNITY_USE_WEIGHTS}, beta={config.COMMUNITY_BETA}, "
        f"n_iter={config.COMMUNITY_N_ITERATIONS}) | "
        f"Modularity: {mod_target:.4f} | ARI 20-seed: {final_run_summary['ari_pairwise_mean']:.4f} "
        f"(min {final_run_summary['ari_pairwise_min']:.4f}) | "
        f"Komunitas: {len(communities)} total, {n_major} utama (>= {config.COMMUNITY_MIN_SIZE})"
    )
    print(
        f"Cakupan LCC di komunitas utama: {nodes_major}/{len(lcc_nodes)} "
        f"({nodes_major / len(lcc_nodes):.1%}), kecil di LCC: {nodes_small_lcc}"
    )
    print(stats.to_string(index=False))
    print(f"\nTersimpan: {config.COMMUNITY_OUTPUT_DIR / 'community_assignment.csv'}")
    print(f"Grafik trade-off   : {tradeoff_fig}")
    print(f"Grafik jaringan LCC: {network_fig}")
    print(f"Graf Gephi (LCC)   : {config.COMMUNITY_GRAPH_DIR / 'network_community_lcc.gexf'} ({annotated_lcc.number_of_nodes()} node, {annotated_lcc.number_of_edges()} edge)")
    print(f"Graf Gephi (2-core): {config.COMMUNITY_GRAPH_DIR / 'network_community_lcc_2core.gexf'} ({annotated_core2.number_of_nodes()} node, {annotated_core2.number_of_edges()} edge)")


if __name__ == "__main__":
    main()
