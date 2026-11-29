# -*- coding: utf-8 -*-
"""
Purpose
-------
Perform graph-aware ligand-receptor communication inference
using the CommGraph-ST scoring and aggregation procedure.

Each directed graph edge contributes a ligand-receptor score

    score_ij(L, R) = w_ij * x_i(L) * x_j(R)

Cluster-level communication scores are obtained by averaging
the summed ligand-receptor scores over valid directed edges.

Inputs
------
--adata_h5ad
    Graph-aligned raw expression AnnData with cluster labels.

--graph_adata
    AnnData whose observation order was used to construct
    the input graph.

--lr_csv
    Ligand-receptor database containing ligand and receptor
    gene symbols.

--edges_path
    Directed graph edge indices of shape (2, E).

--weights_path
    Graph edge weights of shape (E,).

--cluster_key
    Column containing cluster labels.

--fov_key
    Optional FOV metadata column. When specified, all input
    edges must connect observations within the same FOV.

--outdir
    Output directory.

Additional options control expression normalization,
gene expression filtering, the minimum supporting edge
count, the edge weight threshold, and LR output rankings.

Outputs
-------
cluster_lr_graph_matrix.csv
    Cluster-level communication matrix.

cluster_lr_graph_pairs.csv
    Directed cluster-pair scores and supporting edge counts.

cluster_lr_graph_all_lr.csv
    All positively scored LR contributions for eligible
    cluster pairs.

cluster_lr_graph_top_lr_by_pair.csv
    Top-ranked LR contributions per cluster pair.

lr_global_contribution_top.csv
    Global LR contribution ranking.

heatmap_cluster_lr_graph.png
    Communication matrix visualization.

Notes
-----
This implementation retains the numerical procedure used
in the formal CosMx NSCLC TMA2 experiment.

The expression matrix must contain raw counts. Expression
is normalized to the target library size and log-transformed
before LR scoring.

Graph node indices must follow the exact observation order
of the supplied graph AnnData.

The optional FOV check validates an already filtered graph.
It does not remove cross-FOV edges or reconstruct the graph.

Supporting edge counts describe the entire cluster pair,
rather than LR-specific edge counts.
"""

import os
import argparse
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False
import seaborn as sns


def load_lr_pairs(lr_csv):
    df = pd.read_csv(lr_csv)
    # Support alternative column names.
    cols = [c.lower() for c in df.columns]
    if ("ligand" in cols) and ("receptor" in cols):
        ligand_col = df.columns[cols.index("ligand")]
        receptor_col = df.columns[cols.index("receptor")]
    else:
        # Use the first two columns by default.
        ligand_col, receptor_col = df.columns[0], df.columns[1]

    lr = df[[ligand_col, receptor_col]].dropna()
    lr.columns = ["ligand", "receptor"]
    lr["ligand"] = lr["ligand"].astype(str)
    lr["receptor"] = lr["receptor"].astype(str)
    return lr


def ensure_dense_float32(X):
    """Convert expression to a dense float32 array. The reference matrix has shape 4035 × 36601."""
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

    if not adata.obs_names.is_unique:
        raise ValueError("Expression observation IDs are not unique.")

    if not adata.var_names.is_unique:
        raise ValueError("Gene names are not unique.")

    if adata.obs[args.cluster_key].isna().any():
        raise ValueError("Cluster labels contain missing values.")

    graph_adata = ad.read_h5ad(
        args.graph_adata,
        backed="r"
    )

    try:
        if not graph_adata.obs_names.is_unique:
            raise ValueError("Graph observation IDs are not unique.")

        if not adata.obs_names.equals(graph_adata.obs_names):
            raise ValueError(
                "Expression rows do not match graph node order."
            )

        if (
            "spatial" in adata.obsm
            and "spatial" in graph_adata.obsm
        ):
            if not np.array_equal(
                np.asarray(adata.obsm["spatial"]),
                np.asarray(graph_adata.obsm["spatial"])
            ):
                raise ValueError("Spatial coordinates do not match.")

    finally:
        graph_adata.file.close()

    print("GRAPH NODE ALIGNMENT: PASS")

    clusters = adata.obs[args.cluster_key].astype(str).values
    uniq = sorted(np.unique(clusters), key=lambda x: (len(x), x))
    K = len(uniq)
    print(f"Clusters ({K}): {uniq}")

    cluster_to_idx = {c: i for i, c in enumerate(uniq)}

    print("=== Load expression matrix X ===")
    X = ensure_dense_float32(adata.X)

    if not np.isfinite(X).all():
        raise ValueError("Expression contains non-finite values.")

    if (X < 0).any():
        raise ValueError("Expression contains negative values.")

    # CCC expression scale: raw counts -> library-size normalization -> log1p.
    library_size = X.sum(axis=1)
    X *= (args.target_sum / np.maximum(library_size, 1.0))[:, None]
    np.log1p(X, out=X)
    print(f"CCC expression preprocessing: normalize_total(target_sum={args.target_sum}) + log1p")

    n_cells, n_genes = X.shape
    genes = adata.var_names.astype(str).tolist()

    gene_to_idx = {g: i for i, g in enumerate(genes)}

    print("=== Load LR pairs ===")
    lr_df = load_lr_pairs(args.lr_csv)
    print(f"Total LR pairs in file: {len(lr_df)}")

    # Match LR pairs to var_names.
    valid_lr = []
    for _, row in lr_df.iterrows():
        L, R = row["ligand"], row["receptor"]
        if (L in gene_to_idx) and (R in gene_to_idx):
            valid_lr.append((L, R, gene_to_idx[L], gene_to_idx[R]))

    print(f"LR pairs matched in adata.var_names: {len(valid_lr)}")
    if len(valid_lr) == 0:
        raise ValueError("No LR pairs matched the expression matrix gene names. Check that lr_csv and adata.var_names use the same identifiers.")

    # LR index
    L_idx = np.array([x[2] for x in valid_lr], dtype=np.int32)
    R_idx = np.array([x[3] for x in valid_lr], dtype=np.int32)
    LR_names = [(x[0], x[1]) for x in valid_lr]
    n_lr = len(valid_lr)

    print("=== Load joint graph edges + weights ===")
    edges = np.load(
        args.edges_path,
        allow_pickle=False
    )

    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("Graph edges must have shape (2, E).")

    if not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("Graph node indices must be integers.")

    edges = edges.astype(np.int64)

    weights = np.load(
        args.weights_path,
        allow_pickle=False
    ).astype(np.float32)

    E = edges.shape[1]

    if weights.ndim != 1 or len(weights) != E:
        raise ValueError("Graph weights must have shape (E,).")

    if E == 0:
        raise ValueError("The input graph is empty.")

    if edges.min() < 0 or edges.max() >= n_cells:
        raise ValueError("Graph node index is out of bounds.")

    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Invalid graph weights.")

    if args.fov_key is not None:

        if args.fov_key not in adata.obs:
            raise KeyError(
                f"Missing FOV metadata: {args.fov_key}"
            )

        if adata.obs[args.fov_key].isna().any():
            raise ValueError("FOV metadata contains missing values.")

        fovs = adata.obs[args.fov_key].astype(str).to_numpy()

        cross_fov = (
            fovs[edges[0]] != fovs[edges[1]]
        )

        if cross_fov.any():
            raise ValueError(
                f"Found {int(cross_fov.sum())} cross-FOV edges."
            )

        print("WITHIN-FOV GRAPH: PASS")

    print(f"Edges: {E}, weights: {weights.shape}")
    print("GRAPH INPUT VALIDATION: PASS")

    # ---------
    # Graph-aware LR score on each edge:
    # score_e(L,R) = w_ij * expr_i(L) * expr_j(R)
    #
    # Aggregate by directed cluster_i -> cluster_j pair.
    # mean_score(cluster_i, cluster_j) = mean_over_edges(sum_over_LR(score_e(L,R)))
    #
    # Track the top LR contributions per cluster pair for reporting.
    # ---------

    print("=== Compute graph-aware LR inference on edges ===")

    sum_score = np.zeros((K, K), dtype=np.float64)
    edge_count = np.zeros((K, K), dtype=np.int64)

    # Accumulate every LR contribution for each cluster pair before selecting the top pairs.
    # Shape: (K, K, n_lr). For K=22 and n_lr≈1000, 484,000 float64 values require about 3.8 MB.
    pair_lr_sum = np.zeros((K, K, n_lr), dtype=np.float64)

    # Optionally filter low-expression LR pairs to reduce runtime and noise.
    # Skip LR pairs whose ligand or receptor has very low mean expression across the dataset.
    mean_gene = X.mean(axis=0)
    keep = (mean_gene[L_idx] > args.min_gene_mean) & (mean_gene[R_idx] > args.min_gene_mean)
    L_idx2 = L_idx[keep]
    R_idx2 = R_idx[keep]
    LR_names2 = [LR_names[i] for i, k in enumerate(keep) if k]
    idx_map = np.where(keep)[0]  # Map retained pairs back to their original LR indices.
    n_lr2 = len(L_idx2)

    print(f"LR kept after min_gene_mean filter: {n_lr2} (threshold={args.min_gene_mean})")
    if n_lr2 == 0:
        raise ValueError("No LR pairs remain after filtering. Lower --min_gene_mean.")

    # Iterate over edges.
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
        if w <= args.weight_eps:
            continue

        # Retrieve ligand expression at node i and receptor expression at node j.
        Li = X[i, L_idx2]  # (n_lr2,)
        Rj = X[j, R_idx2]  # (n_lr2,)

        # Calculate the score of each LR pair on the edge.
        lr_scores = w * (Li * Rj)  # (n_lr2,)

        # Sum all LR scores to obtain the total edge score.
        total_score = float(lr_scores.sum())

        sum_score[ii, jj] += total_score
        edge_count[ii, jj] += 1

        # Accumulate LR contributions at their original LR indices.
        pair_lr_sum[ii, jj, idx_map] += lr_scores.astype(np.float64)

    print("=== Aggregate cluster×cluster matrix ===")
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_matrix = sum_score / np.maximum(edge_count, 1)
    mean_matrix[edge_count == 0] = 0.0

    # ---- Save matrix ----
    mat_df = pd.DataFrame(mean_matrix, index=uniq, columns=uniq)
    mat_path = os.path.join(args.outdir, "cluster_lr_graph_matrix.csv")
    mat_df.to_csv(mat_path)
    print("Saved:", mat_path)

    # ---- Save pairs long table ----
    rows = []
    for a, ca in enumerate(uniq):
        for b, cb in enumerate(uniq):
            rows.append([ca, cb, int(edge_count[a, b]), float(mean_matrix[a, b])])
    pair_df = pd.DataFrame(rows, columns=["cluster_i", "cluster_j", "n_edges", "mean_score"])
    pair_path = os.path.join(args.outdir, "cluster_lr_graph_pairs.csv")
    pair_df.to_csv(pair_path, index=False)
    print("Saved:", pair_path)

    # ---- Save ALL LR per cluster pair ----
    print("=== Save ALL LR per cluster-pair ===")

    all_lr_rows = []

    for a, ca in enumerate(uniq):
        for b, cb in enumerate(uniq):

            if edge_count[a, b] < args.min_edges_per_pair:
                continue

            lr_sum_vec = pair_lr_sum[a, b, :]

            if lr_sum_vec.sum() <= 0:
                continue

            order = np.argsort(
                lr_sum_vec
            )[::-1]

            for rank, lr_i in enumerate(order, start=1):

                if lr_sum_vec[lr_i] <= 0:
                    continue

                L, R = LR_names[lr_i]

                all_lr_rows.append(
                    [
                        ca,
                        cb,
                        rank,
                        L,
                        R,
                        float(lr_sum_vec[lr_i]),
                        float(
                            lr_sum_vec[lr_i] /
                            (lr_sum_vec.sum()+1e-12)
                        ),
                        int(edge_count[a,b])
                    ]
                )


    all_lr_df = pd.DataFrame(
        all_lr_rows,
        columns=[
            "cluster_i",
            "cluster_j",
            "rank",
            "ligand",
            "receptor",
            "lr_score_sum",
            "lr_score_frac_in_pair",
            "n_edges"
        ]
    )


    all_lr_path=os.path.join(
        args.outdir,
        "cluster_lr_graph_all_lr.csv"
    )

    all_lr_df.to_csv(
        all_lr_path,
        index=False
    )

    print("Saved:", all_lr_path)



    # ---- Top LR per cluster pair ----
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

    # ---- Global LR contributions ----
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

    # ---- Heatmap ----
    print("=== Plot heatmap ===")
    plt.figure(figsize=(9, 7))
    sns.heatmap(mat_df, cmap="viridis")
    plt.title("Graph-aware LR communication")
    plt.xlabel("Receiver cluster")
    plt.ylabel("Sender cluster")
    plt.tight_layout()
    fig_path = os.path.join(args.outdir, "heatmap_cluster_lr_graph.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved:", fig_path)

    print("\n=== V3 Done ===")
    print("Outputs saved in:", args.outdir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--graph_adata",
        type=str,
        required=True,
        help="AnnData defining the original graph node order"
    )

    parser.add_argument(
        "--fov_key",
        type=str,
        default=None,
        help="Optional FOV column for within-FOV graph validation"
    )

    parser.add_argument("--adata_h5ad", type=str, required=True,
                        help="AnnData h5ad (X + obs[cluster_key])")
    parser.add_argument("--lr_csv", type=str, required=True,
                        help="LR pairs csv (ligand,receptor)")
    parser.add_argument("--edges_path", type=str, required=True,
                        help="joint_edges_alpha0_75.npy (2,E)")
    parser.add_argument("--weights_path", type=str, required=True,
                        help="joint_weights_alpha0_75.npy (E,)")
    parser.add_argument("--cluster_key", type=str, default="gnn_cluster",
                        help="cluster label in adata.obs (default gnn_cluster)")
    parser.add_argument("--outdir", type=str, required=True,
                        help="output directory")

    # Inference options
    parser.add_argument("--min_gene_mean", type=float, default=0.01,
                        help="Retain genes for LR inference only when their mean expression exceeds this threshold")
    parser.add_argument("--min_edges_per_pair", type=int, default=50,
                        help="Minimum edge count per cluster pair for exporting top LR pairs (default: 50)")
    parser.add_argument("--topk_lr_per_pair", type=int, default=20,
                        help="Number of top LR pairs to export per cluster pair")
    parser.add_argument("--topk_global_lr", type=int, default=50,
                        help="Number of top LR pairs to export globally")
    parser.add_argument("--target_sum", type=float, default=1e4,
                        help="Target sum for library-size normalization within CCC (default: 1e4)")
    parser.add_argument("--weight_eps", type=float, default=1e-12,
                        help="Exclude edges with weights at or below this threshold from CCC (default: 1e-12)")

    args = parser.parse_args()
    main(args)
