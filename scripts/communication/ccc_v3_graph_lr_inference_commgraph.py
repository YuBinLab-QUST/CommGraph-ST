# -*- coding: utf-8 -*-
"""
Purpose
================
Implement the study's CommGraph-ST graph-aware LR inference model.
Infer ligand-to-receptor communication strength on each edge (i, j) of the joint graph, whose weights combine spatial and expression information.
Aggregate by cluster_i -> cluster_j to produce a cluster-by-cluster communication matrix and report the top LR pairs for each cluster pair.

Inputs
--------
1) --adata_h5ad: AnnData H5AD containing the expression matrix X and cluster labels
       Example: marker_from_gnn_a0_75_seed1/V1_HLN_raw_with_gnn_cluster.h5ad
2) --lr_csv: LR pair table with ligand and receptor columns, for example lr_pairs_human.csv
3) --edges_path: Joint graph edge file, for example joint_edges_alpha0_75.npy, with shape (2, E)
4) --weights_path: Joint graph edge weights, for example joint_weights_alpha0_75.npy, with shape (E,)
5) --cluster_key: Cluster label column used for aggregation, for example gnn_cluster
6) --outdir: Output directory

Outputs
--------
1) cluster_lr_graph_matrix.csv
   - Graph-aware cluster-to-cluster communication matrix
2) cluster_lr_graph_pairs.csv
   - Long-format table: cluster_i, cluster_j, n_edges, mean_score
3) cluster_lr_graph_top_lr_by_pair.csv
   - Top LR pairs and their contributions for each cluster pair
4) lr_global_contribution_top.csv
   - LR pairs with the largest global contributions for interpretation
5) heatmap_cluster_lr_graph.png
   - Communication matrix heatmap at 300 dpi
"""

import os
import argparse
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc


def load_lr_pairs(lr_csv):
    df = pd.read_csv(lr_csv)

    cols = [c.lower() for c in df.columns]
    if ("ligand" in cols) and ("receptor" in cols):
        ligand_col = df.columns[cols.index("ligand")]
        receptor_col = df.columns[cols.index("receptor")]
    else:
        ligand_col, receptor_col = df.columns[0], df.columns[1]

    lr = df[[ligand_col, receptor_col]].dropna()
    lr.columns = ["ligand", "receptor"]
    lr["ligand"] = lr["ligand"].astype(str)
    lr["receptor"] = lr["receptor"].astype(str)
    return lr


def ensure_dense_float32(X):
    """Convert the expression matrix to a dense float32 array."""
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    return X


def main(args):
    os.makedirs(args.outdir, exist_ok=True)

    print("=== [CommGraph-ST] Load AnnData ===")
    adata = ad.read_h5ad(args.adata_h5ad)
    print(adata)

    if args.cluster_key not in adata.obs.columns:
        raise ValueError(f"Cluster key {args.cluster_key} was not found. Check the column names in adata.obs.")

    clusters = adata.obs[args.cluster_key].astype(str).values
    uniq = sorted(np.unique(clusters), key=lambda x: (len(x), x))
    K = len(uniq)
    print(f"Clusters ({K}): {uniq}")

    cluster_to_idx = {c: i for i, c in enumerate(uniq)}

    if not args.no_normalize_expr:
        print("=== Normalize expression for LR inference (normalize_total + log1p) ===")
        adata = adata.copy()
        sc.pp.normalize_total(adata, target_sum=args.target_sum)
        sc.pp.log1p(adata)
    else:
        print("=== Use raw expression matrix without normalization ===")

    print("=== Load expression matrix X ===")
    X = ensure_dense_float32(adata.X)
    n_cells, n_genes = X.shape
    genes = adata.var_names.astype(str).tolist()

    gene_to_idx = {g: i for i, g in enumerate(genes)}

    print("=== Load LR pairs ===")
    lr_df = load_lr_pairs(args.lr_csv)
    print(f"Total LR pairs in file: {len(lr_df)}")

    valid_lr = []
    for _, row in lr_df.iterrows():
        L, R = row["ligand"], row["receptor"]
        if (L in gene_to_idx) and (R in gene_to_idx):
            valid_lr.append((L, R, gene_to_idx[L], gene_to_idx[R]))

    print(f"LR pairs matched in adata.var_names: {len(valid_lr)}")
    if len(valid_lr) == 0:
        raise ValueError("No LR pairs matched the expression matrix gene names. Check that lr_csv and adata.var_names use the same identifiers.")

    L_idx = np.array([x[2] for x in valid_lr], dtype=np.int32)
    R_idx = np.array([x[3] for x in valid_lr], dtype=np.int32)
    LR_names = [(x[0], x[1]) for x in valid_lr]
    n_lr = len(valid_lr)

    print("=== Load joint graph edges + weights ===")
    edges = np.load(args.edges_path).astype(np.int64)
    weights = np.load(args.weights_path).astype(np.float32)

    if edges.shape[0] != 2:
        raise ValueError(f"Expected edges with shape (2, E), got {edges.shape}")

    E = edges.shape[1]
    if weights.shape[0] != E:
        raise ValueError(f"Expected one weight per edge (E={E}), got shape {weights.shape}")

    print(f"Edges: {E}, weights: {weights.shape}")

    print("=== Compute graph-aware LR inference on edges ===")

    sum_score = np.zeros((K, K), dtype=np.float64)
    edge_count = np.zeros((K, K), dtype=np.int64)
    pair_lr_sum = np.zeros((K, K, n_lr), dtype=np.float64)

    mean_gene = X.mean(axis=0)
    keep = (mean_gene[L_idx] > args.min_gene_mean) & (mean_gene[R_idx] > args.min_gene_mean)

    L_idx2 = L_idx[keep]
    R_idx2 = R_idx[keep]
    idx_map = np.where(keep)[0]
    n_lr2 = len(L_idx2)

    print(f"LR kept after min_gene_mean filter: {n_lr2} (threshold={args.min_gene_mean})")
    if n_lr2 == 0:
        raise ValueError("No LR pairs remain after filtering. Lower --min_gene_mean.")

    for e in range(E):
        i = edges[0, e]
        j = edges[1, e]

        if i >= n_cells or j >= n_cells:
            continue

        ci = clusters[i]
        cj = clusters[j]

        if (ci not in cluster_to_idx) or (cj not in cluster_to_idx):
            continue

        ii = cluster_to_idx[ci]
        jj = cluster_to_idx[cj]

        w = float(weights[e])
        if (not np.isfinite(w)) or (w <= 0):
            continue

        Li = X[i, L_idx2]
        Rj = X[j, R_idx2]

        lr_scores = w * (Li * Rj)
        total_score = float(lr_scores.sum())

        sum_score[ii, jj] += total_score
        edge_count[ii, jj] += 1
        pair_lr_sum[ii, jj, idx_map] += lr_scores.astype(np.float64)

    print("=== Aggregate cluster×cluster matrix ===")
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_matrix = sum_score / np.maximum(edge_count, 1)

    mean_matrix[edge_count == 0] = 0.0

    mat_df = pd.DataFrame(mean_matrix, index=uniq, columns=uniq)
    mat_path = os.path.join(args.outdir, "cluster_lr_graph_matrix.csv")
    mat_df.to_csv(mat_path)
    print("Saved:", mat_path)

    rows = []
    for a, ca in enumerate(uniq):
        for b, cb in enumerate(uniq):
            rows.append([ca, cb, int(edge_count[a, b]), float(mean_matrix[a, b])])

    pair_df = pd.DataFrame(rows, columns=["cluster_i", "cluster_j", "n_edges", "mean_score"])
    pair_path = os.path.join(args.outdir, "cluster_lr_graph_pairs.csv")
    pair_df.to_csv(pair_path, index=False)
    print("Saved:", pair_path)

    print("=== Compute Top LR per cluster-pair ===")
    top_rows = []

    for a, ca in enumerate(uniq):
        for b, cb in enumerate(uniq):
            if edge_count[a, b] < args.min_edges_per_pair:
                continue

            lr_sum_vec = pair_lr_sum[a, b, :]
            if lr_sum_vec.sum() <= 0:
                continue

            top_idx = np.argsort(lr_sum_vec)[::-1][:args.topk_lr_per_pair]

            for rank, lr_i in enumerate(top_idx, start=1):
                L, R = LR_names[lr_i]
                top_rows.append([
                    ca,
                    cb,
                    rank,
                    L,
                    R,
                    float(lr_sum_vec[lr_i]),
                    float(lr_sum_vec[lr_i] / (lr_sum_vec.sum() + 1e-12)),
                    int(edge_count[a, b]),
                ])

    top_lr_df = pd.DataFrame(
        top_rows,
        columns=[
            "cluster_i",
            "cluster_j",
            "rank",
            "ligand",
            "receptor",
            "lr_score_sum",
            "lr_score_frac_in_pair",
            "n_edges",
        ],
    )

    top_lr_path = os.path.join(args.outdir, "cluster_lr_graph_top_lr_by_pair.csv")
    top_lr_df.to_csv(top_lr_path, index=False)
    print("Saved:", top_lr_path)

    print("=== Global LR contribution ===")
    global_lr_sum = pair_lr_sum.sum(axis=(0, 1))
    global_top = np.argsort(global_lr_sum)[::-1][:args.topk_global_lr]

    g_rows = []
    for rank, lr_i in enumerate(global_top, start=1):
        L, R = LR_names[lr_i]
        g_rows.append([rank, L, R, float(global_lr_sum[lr_i])])

    g_df = pd.DataFrame(g_rows, columns=["rank", "ligand", "receptor", "global_score_sum"])
    g_path = os.path.join(args.outdir, "lr_global_contribution_top.csv")
    g_df.to_csv(g_path, index=False)
    print("Saved:", g_path)

    print("=== Plot heatmap ===")
    plt.figure(figsize=(9, 7))
    sns.heatmap(mat_df, cmap="viridis")
    plt.title("CommGraph-ST graph-aware LR communication (cluster×cluster)")
    plt.xlabel("cluster_j")
    plt.ylabel("cluster_i")
    plt.tight_layout()

    fig_path = os.path.join(args.outdir, "heatmap_cluster_lr_graph.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", fig_path)

    print("\n=== CommGraph-ST Done ===")
    print("Outputs saved in:", args.outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--adata_h5ad", type=str, required=True,
                        help="AnnData h5ad (X + obs[cluster_key])")
    parser.add_argument("--lr_csv", type=str, required=True,
                        help="LR pairs csv (ligand,receptor)")
    parser.add_argument("--edges_path", type=str, required=True,
                        help="joint_edges_alpha*.npy (2,E)")
    parser.add_argument("--weights_path", type=str, required=True,
                        help="joint_weights_alpha*.npy (E,)")
    parser.add_argument("--cluster_key", type=str, default="gnn_cluster",
                        help="cluster label in adata.obs (default gnn_cluster)")
    parser.add_argument("--outdir", type=str, required=True,
                        help="output directory")

    parser.add_argument("--no_normalize_expr", action="store_true",
                        help="Use adata.X directly without normalize_total or log1p")
    parser.add_argument("--target_sum", type=float, default=1e4,
                        help="Target sum for normalize_total (default: 1e4)")

    parser.add_argument("--min_gene_mean", type=float, default=0.01,
                        help="Retain genes for LR inference only when their mean expression exceeds this threshold")
    parser.add_argument("--min_edges_per_pair", type=int, default=50,
                        help="Minimum edge count per cluster pair for exporting top LR pairs (default: 50)")
    parser.add_argument("--topk_lr_per_pair", type=int, default=20,
                        help="Number of top LR pairs to export per cluster pair")
    parser.add_argument("--topk_global_lr", type=int, default=50,
                        help="Number of top LR pairs to export globally")

    args = parser.parse_args()
    main(args)
