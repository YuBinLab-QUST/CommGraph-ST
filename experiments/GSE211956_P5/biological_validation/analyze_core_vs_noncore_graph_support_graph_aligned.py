#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Purpose: Core versus non-core communication graph support
# Input: Graph-aligned AnnData, communication pairs and joint graph
# Output: Edge support, density, weight and Mann-Whitney U statistics
# Adapted from the original experimental source.
# Numerical calculations are preserved.

import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu








def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--adata", required=True)
    parser.add_argument("--pairs_csv", required=True)
    parser.add_argument("--edges", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--cluster_key", default="gnn_cluster")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--core_top_n", type=int, default=10)
    parser.add_argument("--min_edges", type=int, default=50)
    parser.add_argument("--weight_eps", type=float, default=1e-12)

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # =====================================================
    # 1. Load data
    # =====================================================

    print("=== Load data ===")

    adata = sc.read_h5ad(args.adata)
    pair_df = pd.read_csv(args.pairs_csv)

    edges = np.load(args.edges)
    weights = np.load(args.weights)

    print("AnnData:", adata.shape)
    print("Edges shape:", edges.shape)
    print("Weights shape:", weights.shape)

    if edges.shape[0] != 2:
        raise ValueError(
            f"Expected edges shape (2, E), got {edges.shape}"
        )

    if edges.shape[1] != len(weights):
        raise ValueError(
            "Number of edges does not match number of weights."
        )

    if edges.max() >= adata.n_obs:
        raise ValueError(
            "Edge node index exceeds number of spots in AnnData."
        )

    raw_edge_count = edges.shape[1]

    valid_edge_mask = weights > args.weight_eps
    edges = edges[:, valid_edge_mask]
    weights = weights[valid_edge_mask]

    print("Raw graph edges:", raw_edge_count)
    print(
        "Edges removed by weight_eps:",
        raw_edge_count - edges.shape[1]
    )
    print("Effective graph edges:", edges.shape[1])

    if args.cluster_key not in adata.obs.columns:
        raise KeyError(
            f"{args.cluster_key} not found in adata.obs"
        )

    clusters = (
        adata.obs[args.cluster_key]
        .astype(str)
        .to_numpy()
    )

    # Cluster sizes
    cluster_sizes = (
        adata.obs[args.cluster_key]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    print("\nCluster sizes:")
    print(cluster_sizes)

    # =====================================================
    # 2. Assign every joint-graph edge to a cluster pair
    # =====================================================

    src = edges[0].astype(int)
    dst = edges[1].astype(int)

    edge_cluster_i = clusters[src]
    edge_cluster_j = clusters[dst]

    edge_df = pd.DataFrame({
        "cluster_i": edge_cluster_i,
        "cluster_j": edge_cluster_j,
        "joint_weight": weights.astype(float)
    })

    graph_summary = (
        edge_df
        .groupby(
            ["cluster_i", "cluster_j"],
            as_index=False
        )
        .agg(
            graph_n_edges=("joint_weight", "size"),
            mean_joint_weight=("joint_weight", "mean"),
            sum_joint_weight=("joint_weight", "sum")
        )
    )

    # =====================================================
    # 3. Prepare communication pair table
    # =====================================================

    pair_df["cluster_i"] = pair_df["cluster_i"].astype(str)
    pair_df["cluster_j"] = pair_df["cluster_j"].astype(str)

    pair_df = pair_df.merge(
        graph_summary,
        on=["cluster_i", "cluster_j"],
        how="left"
    )

    pair_df["graph_n_edges"] = (
        pair_df["graph_n_edges"]
        .fillna(0)
        .astype(int)
    )

    pair_df["mean_joint_weight"] = (
        pair_df["mean_joint_weight"]
        .fillna(0.0)
    )

    pair_df["sum_joint_weight"] = (
        pair_df["sum_joint_weight"]
        .fillna(0.0)
    )

    # =====================================================
    # 4. Calculate edge density
    # =====================================================

    densities = []

    for _, row in pair_df.iterrows():

        ci = str(row["cluster_i"])
        cj = str(row["cluster_j"])

        ni = cluster_sizes[ci]
        nj = cluster_sizes[cj]

        if ci == cj:
            possible_edges = ni * (ni - 1)
        else:
            possible_edges = ni * nj

        if possible_edges > 0:
            density = (
                row["graph_n_edges"]
                / possible_edges
            )
        else:
            density = 0.0

        densities.append(density)

    pair_df["edge_density"] = densities

    # Check whether graph edge counts agree with inference output
    if "n_edges" in pair_df.columns:

        pair_df["edge_count_difference"] = (
            pair_df["graph_n_edges"]
            - pair_df["n_edges"]
        )

        max_difference = (
            pair_df["edge_count_difference"]
            .abs()
            .max()
        )

        print(
            "\nMaximum edge-count difference:",
            max_difference
        )

    # =====================================================
    # 5. Define reliable pairs, then core pairs
    # =====================================================

    if "n_edges" not in pair_df.columns:
        raise KeyError("n_edges not found in communication pair table.")

    pair_df = pair_df[
        pair_df["n_edges"] >= args.min_edges
    ].copy()

    print(
        "\nReliable cluster pairs "
        f"(n_edges >= {args.min_edges}):",
        len(pair_df)
    )

    pair_df = pair_df.sort_values(
        ["mean_score", "n_edges"],
        ascending=[False, False]
    ).reset_index(drop=True)

    pair_df["communication_rank"] = (
        np.arange(len(pair_df)) + 1
    )

    pair_df["group"] = "Non-core pairs"

    pair_df.loc[
        pair_df.index < args.core_top_n,
        "group"
    ] = "Core pairs"

    print("\n=== Core pairs ===")

    print(
        pair_df.loc[
            pair_df["group"] == "Core pairs",
            [
                "communication_rank",
                "cluster_i",
                "cluster_j",
                "mean_score",
                "graph_n_edges",
                "edge_density",
                "mean_joint_weight"
            ]
        ].to_string(index=False)
    )

    # =====================================================
    # 6. Mann-Whitney U tests
    # =====================================================

    metrics = {
        "graph_n_edges": "Graph-supported edges",
        "edge_density": "Edge density",
        "mean_joint_weight": "Mean joint weight"
    }

    stats_rows = []

    for metric, label in metrics.items():

        core = (
            pair_df.loc[
                pair_df["group"] == "Core pairs",
                metric
            ]
            .astype(float)
            .to_numpy()
        )

        noncore = (
            pair_df.loc[
                pair_df["group"] == "Non-core pairs",
                metric
            ]
            .astype(float)
            .to_numpy()
        )

        u_stat, p_value = mannwhitneyu(
            core,
            noncore,
            alternative="two-sided"
        )

        stats_rows.append({
            "metric": metric,
            "metric_label": label,
            "core_n": len(core),
            "noncore_n": len(noncore),
            "core_mean": np.mean(core),
            "core_median": np.median(core),
            "noncore_mean": np.mean(noncore),
            "noncore_median": np.median(noncore),
            "mann_whitney_u": u_stat,
            "p_value": p_value
        })

    stats_df = pd.DataFrame(stats_rows)

    # =====================================================
    # 7. Save tables
    # =====================================================

    pair_out = os.path.join(
        args.outdir,
        "HGSOC_P5_core_vs_noncore_graph_support.csv"
    )

    stats_out = os.path.join(
        args.outdir,
        "HGSOC_P5_core_vs_noncore_statistics.csv"
    )

    pair_df.to_csv(
        pair_out,
        index=False
    )

    stats_df.to_csv(
        stats_out,
        index=False
    )

    print("\n=== Statistics ===")
    print(stats_df.to_string(index=False))

    print("\nSaved:")
    print(pair_out)
    print(stats_out)

    # =====================================================
    # 8. Plot
    # =====================================================



if __name__ == "__main__":
    main()