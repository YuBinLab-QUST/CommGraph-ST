# -*- coding: utf-8 -*-
"""
Purpose
    Read the spot-by-spot communication matrix for each LR pair from the COMMOT output H5AD.
    Aggregate these matrices by gnn_cluster for comparison with V3, Squidpy, and CellChat.

Workflow
    1) Read commot_result.h5ad.
    2) Iterate over all COMMOT spot-by-spot LR matrices in adata.obsp.
    3) Aggregate by sender and receiver clusters.
    4) Export:
       - Overall cluster-by-cluster communication matrix
       - Long-format cluster pair table
       - Top LR pairs for each cluster pair

Inputs
    --commot_h5ad:
        H5AD saved after the COMMOT run, containing:
        adata.obs[cluster_key]
        Spot-by-spot LR matrices in adata.obsp['commot-...']

    --outdir:
        Output directory

    --cluster_key:
        Cluster label column name, defaulting to gnn_cluster

    --topk_lr:
        Number of top LR pairs to export per cluster pair, defaulting to 5

Outputs
    1) cluster_commot_matrix.csv
       Overall cluster-by-cluster communication matrix

    2) cluster_commot_pairs.csv
       Long-format cluster pair communication table
       Columns include:
       cluster_i, cluster_j, mean_score

    3) cluster_commot_top_lr_by_pair.csv
       Top-k LR pairs by contribution for each cluster pair
       Columns include:
       cluster_i, cluster_j, lr_pair, score, rank

    4) heatmap_cluster_commot.png
       Heatmap of the cluster-by-cluster communication matrix
"""

import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
import matplotlib.pyplot as plt


def parse_lr_name(obsp_key: str) -> str:
    """
    Extract the LR name from a COMMOT obsp key.
    Examples:
        commot-CellChat-ADGRE5-CD55 -> ADGRE5-CD55
    """
    parts = obsp_key.split("-")
    if len(parts) >= 3:
        return "-".join(parts[2:])
    return obsp_key


def aggregate_sparse_by_cluster(mat, cluster_codes, n_clusters):
    """
    Aggregate a sparse spot-by-spot matrix into a cluster-by-cluster matrix by sender and receiver cluster.
    Sum the weights of all spot-to-spot edges belonging to the same (cluster_i, cluster_j) pair.

    Parameters:
        mat: scipy sparse matrix or numpy array, shape (n_spots, n_spots)
        cluster_codes: NumPy array of integer cluster codes for each spot
        n_clusters: Number of clusters

    Returns:
        agg: numpy array, shape (n_clusters, n_clusters)
    """
    agg = np.zeros((n_clusters, n_clusters), dtype=float)

    if sparse.issparse(mat):
        coo = mat.tocoo()
        rows = coo.row
        cols = coo.col
        data = coo.data
    else:
        arr = np.asarray(mat, dtype=float)
        rows, cols = np.nonzero(arr)
        data = arr[rows, cols]

    # Sanitize invalid values.
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

    for r, c, v in zip(rows, cols, data):
        if v == 0:
            continue
        ci = cluster_codes[r]
        cj = cluster_codes[c]
        agg[ci, cj] += v

    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--commot_h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--cluster_key", default="gnn_cluster")
    parser.add_argument("--topk_lr", type=int, default=5)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=== Load COMMOT h5ad ===")
    adata = sc.read_h5ad(args.commot_h5ad)

    if args.cluster_key not in adata.obs.columns:
        raise ValueError(f"{args.cluster_key} not found in adata.obs")

    clusters = adata.obs[args.cluster_key].astype(str)
    cluster_names = sorted(clusters.unique().tolist())
    cluster_to_idx = {c: i for i, c in enumerate(cluster_names)}
    cluster_codes = clusters.map(cluster_to_idx).values
    n_clusters = len(cluster_names)

    print(f"Clusters ({n_clusters}): {cluster_names}")

    print("=== Aggregate COMMOT sender/receiver signals ===")


    sender_key = "commot-CellChat-sum-sender"
    receiver_key = "commot-CellChat-sum-receiver"


    if sender_key not in adata.obsm:
        raise ValueError(
            f"{sender_key} not found in adata.obsm"
        )


    if receiver_key not in adata.obsm:
        raise ValueError(
            f"{receiver_key} not found in adata.obsm"
        )


    sender = np.asarray(
        adata.obsm[sender_key],
        dtype=float
    )

    receiver = np.asarray(
        adata.obsm[receiver_key],
        dtype=float
    )


    sender = np.nan_to_num(
        sender,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    receiver = np.nan_to_num(
        receiver,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )


    print(
        "sender shape:",
        sender.shape
    )

    print(
        "receiver shape:",
        receiver.shape
    )


    clusters = adata.obs[
        args.cluster_key
    ].astype(str)


    cluster_names = sorted(
        clusters.unique()
    )


    # spot×LR
    sender_df = pd.DataFrame(
        sender,
        index=adata.obs_names
    )

    receiver_df = pd.DataFrame(
        receiver,
        index=adata.obs_names
    )


    # cluster×LR
    sender_cluster = (
        sender_df
        .groupby(clusters)
        .mean()
    )


    receiver_cluster = (
        receiver_df
        .groupby(clusters)
        .mean()
    )


    # cluster×cluster
    total_mat = (
        sender_cluster.values
        @
        receiver_cluster.values.T
    )


    total_mat = pd.DataFrame(
        total_mat,
        index=cluster_names,
        columns=cluster_names
    )



    if np.count_nonzero(total_mat.values) == 0:
        raise ValueError(
            "Aggregated COMMOT cluster matrix is all zeros."
        )

    print("=== Save cluster×cluster matrix ===")
    mat_df = total_mat
    mat_path = os.path.join(args.outdir, "cluster_commot_matrix.csv")
    mat_df.to_csv(mat_path)
    print("Saved:", mat_path)

    print("=== Save long-format cluster pairs ===")
    rows = []
    for i, ci in enumerate(cluster_names):
        for j, cj in enumerate(cluster_names):
            rows.append({
                "cluster_i": ci,
                "cluster_j": cj,
                "mean_score": total_mat.iloc[i, j]
            })
    pairs_df = pd.DataFrame(rows).sort_values("mean_score", ascending=False)
    pairs_path = os.path.join(args.outdir, "cluster_commot_pairs.csv")
    pairs_df.to_csv(pairs_path, index=False)
    print("Saved:", pairs_path)




    print("=== Plot heatmap ===")
    plt.figure(figsize=(6, 5))
    plt.imshow(total_mat, aspect="auto")
    plt.xticks(range(n_clusters), cluster_names, rotation=90)
    plt.yticks(range(n_clusters), cluster_names)
    plt.title("COMMOT cluster-level communication")
    plt.tight_layout()
    fig_path = os.path.join(args.outdir, "heatmap_cluster_commot.png")
    plt.savefig(fig_path, dpi=200)
    plt.close()
    print("Saved:", fig_path)

    print("✅ COMMOT cluster matrix export finished.")


if __name__ == "__main__":
    main()