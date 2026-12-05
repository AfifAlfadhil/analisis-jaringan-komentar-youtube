"""Deteksi komunitas + full-grid hyperparameter tuning pada graf interaksi YouTube.

Fokus pada komponen terhubung terbesar (LCC) agar ratusan komponen kecil terpisah
tidak mencemari jumlah komunitas maupun modularitas, serta mengekspor:
- hasil full-grid hyperparameter tuning semua parameter Leiden & Louvain;
- ringkasan konfigurasi terbaik;
- graf siap-buka untuk Gephi (LCC penuh, inti 2-core LCC, dan graf penuh).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import networkx as nx
import pandas as pd
from sklearn.metrics import adjusted_rand_score

import config
from src.community_detection import community as cm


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
    if not (args.skip_tuning and sweep_path.exists()):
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
    print(f"Graf Gephi (LCC)   : {config.COMMUNITY_GRAPH_DIR / 'network_community_lcc.gexf'} ({annotated_lcc.number_of_nodes()} node, {annotated_lcc.number_of_edges()} edge)")
    print(f"Graf Gephi (2-core): {config.COMMUNITY_GRAPH_DIR / 'network_community_lcc_2core.gexf'} ({annotated_core2.number_of_nodes()} node, {annotated_core2.number_of_edges()} edge)")


if __name__ == "__main__":
    main()
