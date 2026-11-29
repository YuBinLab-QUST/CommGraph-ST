# -*- coding: utf-8 -*-
"""
Purpose
    Use Squidpy spatial adjacency as a baseline for cluster-level ligand–receptor (LR) communication inference.
    Export the cluster-by-cluster spatial LR communication matrix and top LR pairs per cluster pair for comparison with V3.

Inputs
    1) marker_from_gnn_a0_75_seed1/V1_HLN_raw_with_gnn_cluster.h5ad
       - Requires an expression matrix (adata.X), obs['gnn_cluster'], and obsm['spatial'].
    2) lr_pairs_human.csv
       - LR pairs exported from CellChatDB with ligand and receptor columns. Common column aliases are detected automatically.

Outputs under --outdir
    1) cluster_lr_squidpy_matrix.csv                (n_cluster × n_cluster)
    2) cluster_lr_squidpy_pairs.csv                 (long-format table: sender, receiver, score)
    3) cluster_lr_squidpy_top_lr_by_pair.csv        (top LR pairs for each cluster pair)
    4) lr_global_contribution_top.csv               (top global LR contributions)
    5) heatmap_cluster_lr_squidpy.png               (matrix heatmap)

Example command:
    python run_squidpy_baseline.py \
        --h5ad marker_from_gnn_a0_75_seed1/V1_HLN_raw_with_gnn_cluster.h5ad \
        --lr_pairs lr_pairs_human.csv \
        --cluster_key gnn_cluster \
        --outdir ccc_inference_v1_results/squidpy_baseline \
        --radius None --n_neigh 6 \
        --topk_lr 5 --topk_pairs 200

Notes:
    - This lightweight Squidpy baseline uses spatial adjacency (kNN or radius-based) to determine reachable sender-to-receiver cluster pairs.
      As in V2, each LR score is the product of the cluster mean ligand and receptor expression. Scores accumulate only where a spatial adjacency edge exists.
    - This spatially constrained expression baseline serves as a comparator for graph-aware V3.
"""

import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc

def _detect_lr_columns(df: pd.DataFrame):
    """Detect ligand and receptor column names in the LR table."""
    cols = [c.lower() for c in df.columns]
    # Common column names
    candidates = [
        ("ligand", "receptor"),
        ("ligand_gene_symbol", "receptor_gene_symbol"),
        ("ligand_symbol", "receptor_symbol"),
        ("source", "target"),
        ("gene_a", "gene_b"),
    ]
    for lcol, rcol in candidates:
        if lcol in cols and rcol in cols:
            ltrue = df.columns[cols.index(lcol)]
            rtrue = df.columns[cols.index(rcol)]
            return ltrue, rtrue
    # Fall back to the first two columns.
    return df.columns[0], df.columns[1]

def build_spatial_neighbors(adata, n_neigh=6, radius=None, coord_type="generic"):
    """
    Build a spatial adjacency graph using Squidpy:
    - Use radius-based adjacency when radius is supplied.
    - Otherwise use kNN adjacency.
    Support the n_neigh, n_neighs, and n_neighbors argument names used by different Squidpy versions.
    """
    try:
        import squidpy as sq
    except Exception as e:
        raise RuntimeError("Squidpy is unavailable. Verify that Squidpy is installed in geneformer_env.") from e

    # Support argument names used by different versions of squidpy.gr.spatial_neighbors.
    import inspect
    sig = inspect.signature(sq.gr.spatial_neighbors)
    params = sig.parameters

    kwargs = {"coord_type": coord_type}

    if radius is not None:
        # Radius-based adjacency
        kwargs["radius"] = radius
        # Some versions require kNN=None explicitly.
        if "n_neighs" in params:
            kwargs["n_neighs"] = None
        elif "n_neigh" in params:
            kwargs["n_neigh"] = None
        elif "n_neighbors" in params:
            kwargs["n_neighbors"] = None
    else:
        # kNN adjacency
        if "n_neighs" in params:
            kwargs["n_neighs"] = n_neigh
        elif "n_neigh" in params:
            kwargs["n_neigh"] = n_neigh
        elif "n_neighbors" in params:
            kwargs["n_neighbors"] = n_neigh
        else:
            # Pass the argument positionally for the oldest supported versions.
            sq.gr.spatial_neighbors(adata, n_neigh, coord_type=coord_type)
            if "spatial_connectivities" not in adata.obsp:
                raise RuntimeError("spatial_connectivities was not generated. Check that Squidpy built the adjacency graph successfully.")
            return

    sq.gr.spatial_neighbors(adata, **kwargs)

    if "spatial_connectivities" not in adata.obsp:
        raise RuntimeError("spatial_connectivities was not generated. Check that Squidpy built the adjacency graph successfully.")


def compute_cluster_means(adata, cluster_key):
    """
    Calculate the mean expression per gene for each cluster.
    Return a DataFrame indexed by cluster with genes as columns.
    """
    # Compute cluster-wise means directly from X using Scanpy group labels.
    clusters = adata.obs[cluster_key].astype(str).values
    uniq = np.unique(clusters)

    X = adata.X
    if not isinstance(X, np.ndarray):
        X = X.toarray()

    gene_names = adata.var_names.to_list()

    mean_mat = []
    for c in uniq:
        idx = np.where(clusters == c)[0]
        mean_mat.append(X[idx].mean(axis=0))
    mean_mat = np.vstack(mean_mat)

    df = pd.DataFrame(mean_mat, index=uniq, columns=gene_names)
    return df

def aggregate_cluster_pair_adjacency(adata, cluster_key):
    """
    Aggregate spot-level spatial adjacency into a cluster-by-cluster matrix.
    Return cluster_pair_counts as a DataFrame of edge counts.
    """
    clusters = adata.obs[cluster_key].astype(str).values
    uniq = np.unique(clusters)
    idx_map = {c:i for i,c in enumerate(uniq)}

    A = adata.obsp["spatial_connectivities"]
    # Convert to COO for edge iteration.
    A = A.tocoo()
    counts = np.zeros((len(uniq), len(uniq)), dtype=np.float64)

    for i, j, v in zip(A.row, A.col, A.data):
        ci = clusters[i]
        cj = clusters[j]
        counts[idx_map[ci], idx_map[cj]] += 1.0

    df_counts = pd.DataFrame(counts, index=uniq, columns=uniq)
    return df_counts

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True, help="Input H5AD with raw expression and gnn_cluster")
    parser.add_argument("--lr_pairs", required=True, help="LR pairs csv (ligand,receptor)")
    parser.add_argument("--cluster_key", default="gnn_cluster", help="cluster label key in adata.obs")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--n_neigh", type=int, default=6, help="Number of nearest neighbors for kNN adjacency (default: 6)")
    parser.add_argument("--radius", default=None, help="Spatial adjacency radius (e.g., 80 or 120). If omitted, use kNN adjacency.")
    parser.add_argument("--topk_lr", type=int, default=5, help="Number of top LR pairs to export per cluster pair")
    parser.add_argument("--topk_pairs", type=int, default=200, help="Number of top cluster pairs to export for the manuscript")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Parse the radius argument.
    radius = None
    if args.radius is not None and str(args.radius).lower() != "none":
        radius = float(args.radius)

    print(f"[1/6] Loading adata: {args.h5ad}")
    adata = sc.read_h5ad(args.h5ad)

    if args.cluster_key not in adata.obs:
        raise KeyError(f"{args.cluster_key} not in adata.obs")

    if "spatial" not in adata.obsm:
        raise KeyError("obsm['spatial'] not found")

    print(f"[2/6] Build spatial neighbors (n_neigh={args.n_neigh}, radius={radius})")
    build_spatial_neighbors(adata, n_neigh=args.n_neigh, radius=radius)

    print("[3/6] Aggregate spot adjacency to cluster adjacency counts")
    cluster_adj_counts = aggregate_cluster_pair_adjacency(adata, args.cluster_key)
    # Retain spatially reachable cluster pairs (counts > 0).
    reachable_mask = (cluster_adj_counts.values > 0).astype(np.float64)

    print(f"[4/6] Load LR pairs: {args.lr_pairs}")
    lr_df = pd.read_csv(args.lr_pairs)
    lcol, rcol = _detect_lr_columns(lr_df)
    lr_df = lr_df[[lcol, rcol]].dropna()
    lr_df.columns = ["ligand", "receptor"]
    lr_df["ligand"] = lr_df["ligand"].astype(str)
    lr_df["receptor"] = lr_df["receptor"].astype(str)

    # Retain genes present in adata.var_names.
    geneset = set(adata.var_names)
    lr_df = lr_df[(lr_df["ligand"].isin(geneset)) & (lr_df["receptor"].isin(geneset))].copy()
    lr_df = lr_df.drop_duplicates()
    print(f"  Matched LR pairs in dataset: {len(lr_df)}")

    print("[5/6] Compute cluster mean expression")
    cluster_mean = compute_cluster_means(adata, args.cluster_key)  # index=cluster, columns=genes
    clusters = cluster_mean.index.to_list()
    nC = len(clusters)

    # Calculate cluster-by-cluster scores only for spatially reachable pairs.
    print("[6/6] Compute squidpy baseline cluster×cluster LR matrix")
    mat = np.zeros((nC, nC), dtype=np.float64)

    pair_records = []
    top_lr_records = []
    lr_contrib = {}

    # Retrieve ligand and receptor expression vectors by cluster.
    for _, row in lr_df.iterrows():
        lig = row["ligand"]
        rec = row["receptor"]

        lig_vec = cluster_mean[lig].values.reshape(-1, 1)  # (nC,1)
        rec_vec = cluster_mean[rec].values.reshape(1, -1)  # (1,nC)
        score_mat = (lig_vec @ rec_vec) * reachable_mask  # Keep contributions for spatially reachable pairs only.

        mat += score_mat

        # LR global contribution
        lr_key = f"{lig}--{rec}"
        lr_contrib[lr_key] = float(score_mat.sum())

    # Long-format cluster pair scores
    for i, ci in enumerate(clusters):
        for j, cj in enumerate(clusters):
            if reachable_mask[i, j] > 0:
                pair_records.append((ci, cj, mat[i, j], cluster_adj_counts.values[i, j]))

    pair_df = pd.DataFrame(pair_records, columns=["sender", "receiver", "score", "spatial_edge_count"])
    pair_df = pair_df.sort_values("score", ascending=False)

    # Decompose scores into LR contributions for the top cluster pairs to limit runtime.
    top_pairs = pair_df.head(args.topk_pairs)[["sender", "receiver"]].values.tolist()
    cluster_to_idx = {c:i for i,c in enumerate(clusters)}

    for sender, receiver in top_pairs:
        i = cluster_to_idx[sender]
        j = cluster_to_idx[receiver]
        if reachable_mask[i, j] == 0:
            continue

        lr_scores = []
        for _, row in lr_df.iterrows():
            lig = row["ligand"]
            rec = row["receptor"]
            s = float(cluster_mean.loc[sender, lig] * cluster_mean.loc[receiver, rec])
            lr_scores.append((sender, receiver, f"{lig}--{rec}", s))

        lr_scores = sorted(lr_scores, key=lambda x: x[3], reverse=True)[:args.topk_lr]
        top_lr_records.extend(lr_scores)

    top_lr_df = pd.DataFrame(top_lr_records, columns=["sender", "receiver", "lr_pair", "lr_score"])

    lr_contrib_df = pd.DataFrame(
        [(k, v) for k, v in lr_contrib.items()],
        columns=["lr_pair", "global_contribution"]
    ).sort_values("global_contribution", ascending=False)

    # Output files
    out_matrix = os.path.join(args.outdir, "cluster_lr_squidpy_matrix.csv")
    out_pairs = os.path.join(args.outdir, "cluster_lr_squidpy_pairs.csv")
    out_toplr = os.path.join(args.outdir, "cluster_lr_squidpy_top_lr_by_pair.csv")
    out_lrcontrib = os.path.join(args.outdir, "lr_global_contribution_top.csv")

    pd.DataFrame(mat, index=clusters, columns=clusters).to_csv(out_matrix)
    pair_df.to_csv(out_pairs, index=False)
    top_lr_df.to_csv(out_toplr, index=False)
    lr_contrib_df.to_csv(out_lrcontrib, index=False)

    # Heatmap
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 7))
    plt.imshow(np.log1p(mat), aspect="auto")
    plt.colorbar()
    plt.title("Squidpy baseline LR matrix (log1p)")
    plt.xlabel("Receiver cluster")
    plt.ylabel("Sender cluster")
    plt.xticks(range(nC), clusters, rotation=90)
    plt.yticks(range(nC), clusters)
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "heatmap_cluster_lr_squidpy.png"), dpi=200)
    plt.close()

    print("✅ Squidpy baseline finished.")
    print(f"  matrix: {out_matrix}")
    print(f"  pairs : {out_pairs}")
    print(f"  toplr : {out_toplr}")
    print(f"  contrib: {out_lrcontrib}")

if __name__ == "__main__":
    main()
