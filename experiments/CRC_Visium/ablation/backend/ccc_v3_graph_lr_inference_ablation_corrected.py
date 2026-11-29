# -*- coding: utf-8 -*-
"""
Purpose
================
This script implements V3, the graph-aware ligand–receptor (LR) inference model used in the study.
Infer ligand-to-receptor communication strength on each edge (i, j) of the joint graph, whose weights combine spatial and expression information.
Aggregate by cluster_i -> cluster_j to produce a cluster-by-cluster communication matrix and report the top LR pairs for each cluster pair.

Ablation modes
--------
The following ablation modes are available:
    - full (default): Original V3 model
    - no_weight: Set edge weights to 1
    - shuffled_topology: Shuffle graph connections using a fixed random seed

Inputs
python ccc_inference_v1/ccc_v3_graph_lr_inference_ablation.py \
  --adata_h5ad breast_cancer_visium/output/V1_HLN_raw_with_gnn_cluster.h5ad \
  --lr_csv lr_pairs_human.csv \
  --edges_path breast_cancer_visium/graphs_visium_joint/joint_edges_alpha0_1.npy \
  --weights_path breast_cancer_visium/graphs_visium_joint/joint_weights_alpha0_1.npy \
  --cluster_key gnn_cluster \
  --outdir breast_cancer_visium/output/ccc_v3_graph_lr_inference_output_no_weight \
  --min_gene_mean 0.01 \
  --ablation_mode no_weight
Use the same inputs as the original V3 model.

Outputs
--------
Write the same outputs as the original V3 model to an ablation subdirectory.
"""

import os
import argparse
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
# ==========================
# Global figure style
# ==========================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
import seaborn as sns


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
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    return X



def degree_preserving_directed_rewire(
    edge_index,
    valid_idx,
    seed=0,
    n_swap_factor=10,
):
    """
    Directed simple-graph degree-preserving rewiring.

    Perform directed double-edge swaps on valid directed edges.

        a -> b, c -> d
              |
              v
        a -> d, c -> b

    The swaps satisfy the following constraints:
    1) Preserve every node's out-degree.
    2) Preserve every node's in-degree.
    3) Prevent self-loops.
    4) Prevent duplicate directed edges.
    5) Use a fixed seed for reproducibility.
    """
    rng = np.random.default_rng(seed)

    edges_new = edge_index.copy()

    src = edges_new[0, valid_idx].copy()
    dst = edges_new[1, valid_idx].copy()

    edge_set = set(zip(src.tolist(), dst.tolist()))

    n_edges = len(valid_idx)
    target_swaps = int(n_swap_factor * n_edges)
    max_attempts = int(target_swaps * 20)

    success = 0
    attempts = 0

    while success < target_swaps and attempts < max_attempts:
        attempts += 1

        e1 = int(rng.integers(0, n_edges))
        e2 = int(rng.integers(0, n_edges))

        if e1 == e2:
            continue

        a = int(src[e1])
        b = int(dst[e1])
        c = int(src[e2])
        d = int(dst[e2])

        # Skip swaps between edges with the same source or destination.
        if a == c or b == d:
            continue

        # proposed rewiring
        new1 = (a, d)
        new2 = (c, b)

        # Reject self-loops.
        if a == d or c == b:
            continue

        # Reject swaps that produce identical new edges.
        if new1 == new2:
            continue

        old1 = (a, b)
        old2 = (c, d)

        # The input is a simple directed graph.
        # Reject a swap if either proposed edge already exists.
        if new1 in edge_set or new2 in edge_set:
            continue

        # Apply the accepted swap.
        edge_set.remove(old1)
        edge_set.remove(old2)

        edge_set.add(new1)
        edge_set.add(new2)

        dst[e1] = d
        dst[e2] = b

        success += 1

    if success < target_swaps:
        raise RuntimeError(
            f"Topology rewiring incomplete: "
            f"{success}/{target_swaps} successful swaps "
            f"after {attempts} attempts."
        )

    edges_new[0, valid_idx] = src
    edges_new[1, valid_idx] = dst

    stats = {
        "successful_swaps": success,
        "attempts": attempts,
        "n_effective_edges": n_edges,
    }

    return edges_new, stats


def main(args):

    # =========================
    # Use a separate output directory for each ablation.
    # =========================
    mode = args.ablation_mode
    args.outdir = os.path.join(args.outdir, f"ablation_{mode}")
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

    print("=== Load expression matrix X ===")
    X = ensure_dense_float32(adata.X)

    # Match the expression preprocessing used in the formal CommGraph-ST CCC pipeline.
    library_size = X.sum(axis=1)
    X *= (args.target_sum / np.maximum(library_size, 1.0))[:, None]
    np.log1p(X, out=X)
    print(
        f"CCC expression preprocessing: "
        f"normalize_total(target_sum={args.target_sum}) + log1p"
    )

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
    print(f"Edges: {E}, weights: {weights.shape}")

    # --------------------------------------------------------
    # Ablation topology preparation
    # --------------------------------------------------------
    edges_use = edges.copy()

    if mode == "shuffled_topology":
        valid_idx = np.where(weights > args.weight_eps)[0]

        edges_use, shuffle_stats = degree_preserving_directed_rewire(
            edge_index=edges,
            valid_idx=valid_idx,
            seed=args.seed,
            n_swap_factor=args.n_swap_factor,
        )

        src_s = edges_use[0, valid_idx]
        dst_s = edges_use[1, valid_idx]

        n_self = int(np.sum(src_s == dst_s))
        n_unique = len(
            set(zip(src_s.tolist(), dst_s.tolist()))
        )

        print(
            f"Degree-preserving shuffled topology: "
            f"seed={args.seed}, "
            f"effective_edges={len(valid_idx)}, "
            f"successful_swaps={shuffle_stats['successful_swaps']}, "
            f"attempts={shuffle_stats['attempts']}, "
            f"self_loops={n_self}, "
            f"unique_edges={n_unique}"
        )

    print("=== Compute graph-aware LR inference on edges ===")

    sum_score = np.zeros((K, K), dtype=np.float64)
    edge_count = np.zeros((K, K), dtype=np.int64)
    pair_lr_sum = np.zeros((K, K, n_lr), dtype=np.float64)

    mean_gene = X.mean(axis=0)
    keep = (mean_gene[L_idx] > args.min_gene_mean) & (mean_gene[R_idx] > args.min_gene_mean)
    L_idx2 = L_idx[keep]
    R_idx2 = R_idx[keep]
    LR_names2 = [LR_names[i] for i, k in enumerate(keep) if k]
    idx_map = np.where(keep)[0]
    n_lr2 = len(L_idx2)

    print(f"LR kept after min_gene_mean filter: {n_lr2} (threshold={args.min_gene_mean})")
    if n_lr2 == 0:
        raise ValueError("No LR pairs remain after filtering. Lower --min_gene_mean.")

    # =========================
    # Iterate over edges using the V3 inference procedure.
    # =========================
    for e in range(E):
        i = edges_use[0, e]
        j = edges_use[1, e]

        if i >= n_cells or j >= n_cells:
            continue

        # Match the formal Full CCC pipeline.
        # Remove edges with zero or near-zero weights before applying ablations.
        w = float(weights[e])
        if w <= args.weight_eps:
            continue

        ci = clusters[i]
        cj = clusters[j]
        if (ci not in cluster_to_idx) or (cj not in cluster_to_idx):
            continue

        ii = cluster_to_idx[ci]
        jj = cluster_to_idx[cj]

        # Remove edge weights while preserving the Full model's effective topology.
        if mode == "no_weight":
            w = 1.0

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
                    ca, cb, rank, L, R,
                    float(lr_sum_vec[lr_i]),
                    float(lr_sum_vec[lr_i] / (lr_sum_vec.sum() + 1e-12)),
                    int(edge_count[a, b])
                ])

    top_lr_df = pd.DataFrame(
        top_rows,
        columns=["cluster_i", "cluster_j", "rank", "ligand", "receptor",
                 "lr_score_sum", "lr_score_frac_in_pair", "n_edges"]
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
    plt.title("CommGraph-ST graph-aware LR communication")
    plt.xlabel("cluster_j")
    plt.ylabel("cluster_i")
    plt.tight_layout()
    fig_path = os.path.join(args.outdir, "heatmap_cluster_lr_graph.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.savefig(fig_path.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close()
    print("Saved:", fig_path)

    print("\n=== CommGraph-ST Done ===")
    print("Outputs saved in:", args.outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adata_h5ad", type=str, required=True)
    parser.add_argument("--lr_csv", type=str, required=True)
    parser.add_argument("--edges_path", type=str, required=True)
    parser.add_argument("--weights_path", type=str, required=True)
    parser.add_argument("--cluster_key", type=str, default="gnn_cluster")
    parser.add_argument("--outdir", type=str, required=True)

    parser.add_argument("--min_gene_mean", type=float, default=0.01)
    parser.add_argument("--min_edges_per_pair", type=int, default=50)
    parser.add_argument("--topk_lr_per_pair", type=int, default=20)
    parser.add_argument("--topk_global_lr", type=int, default=50)
    parser.add_argument("--target_sum", type=float, default=1e4,
                        help="CCC library-size normalization target sum")
    parser.add_argument("--weight_eps", type=float, default=1e-12,
                        help="Edges with weight <= this value are ignored")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for shuffled topology")
    parser.add_argument("--n_swap_factor", type=int, default=10,
                        help="Successful degree-preserving swaps per effective edge")

    # =========================
    # Ablation arguments
    # =========================
    parser.add_argument("--ablation_mode", type=str, default="full",
                        choices=["full", "no_weight", "shuffled_topology"],
                        help="Ablation mode")

    args = parser.parse_args()
    main(args)