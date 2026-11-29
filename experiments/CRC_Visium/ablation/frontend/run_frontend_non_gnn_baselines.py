"""
File: run_frontend_non_gnn_baselines.py

Purpose
-------
Run two non-GNN front-end baselines on spatial transcriptomics data and report the same clustering quality and spatial consistency metrics for both.
The outputs provide controls for the CommGraph-ST front-end comparison.

The two baselines are:
1) PCA + Leiden
   - Apply PCA to the raw or preprocessed expression matrix, then build a neighbor graph and run Leiden clustering.
2) Geneformer + Leiden
   - Apply PCA to Geneformer embeddings, then build a neighbor graph and run Leiden clustering.

Outputs include:
- Number of clusters
- Silhouette coefficient in PCA space
- Calinski–Harabasz index in PCA space
- Davies–Bouldin index in PCA space
- Mean Moran's I across one-vs-rest cluster indicators
- UMAP cluster plot
- Spatial cluster plot
- H5AD file with cluster labels
- Per-method metrics text file
- Summary CSV

Inputs
------
1) --raw_h5ad
   AnnData for the expression matrix, preferably a raw or HVG H5AD containing spatial coordinates.
   Input for the PCA + Leiden baseline.
   Examples:
   data/crc_visium/crc_visium_hvg4000.h5ad

2) --geneformer_h5ad
   AnnData containing Geneformer embeddings.
   Input for the Geneformer + Leiden baseline.
   Examples:
   data/crc_visium/crc_visium_geneformer_layer12.h5ad

Outputs
-------
Files written under --outdir:
1) pca_leiden/
   - metrics_pca_leiden.txt
   - umap_pca_leiden.png
   - spatial_pca_leiden.png
   - pca_leiden.h5ad

2) geneformer_leiden/
   - metrics_geneformer_leiden.txt
   - umap_geneformer_leiden.png
   - spatial_geneformer_leiden.png
   - geneformer_leiden.h5ad

3) Summary files
   - non_gnn_baselines_summary.csv

How to Run
----------
python run_frontend_non_gnn_baselines.py \
  --raw_h5ad data/crc_visium/crc_visium_hvg4000.h5ad \
  --geneformer_h5ad data/crc_visium/crc_visium_geneformer_layer12.h5ad \
  --outdir crc_visium/frontend_compare/non_gnn_baselines \
  --dataset_name CRC \
  --seed 0
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import matplotlib.pyplot as plt
import umap

from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.neighbors import NearestNeighbors


# ============================================================
# Random seed
# ============================================================
def set_seed(seed: int):
    print(f"Setting global seed = {seed}")
    random.seed(seed)
    np.random.seed(seed)


# ============================================================
# Moran's I for spatial coherence
# ============================================================
def build_spatial_binary_adj(coords, n_neighbors=8):
    """
    Construct a symmetric binary spatial adjacency matrix W from the spatial coordinates.
    coords: (n_spots, 2)
    Returns a SciPy CSR sparse matrix.
    """
    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    nbrs.fit(coords)
    _, idx = nbrs.kneighbors(coords)

    rows = []
    cols = []
    vals = []

    for i in range(coords.shape[0]):
        for j in idx[i, 1:]:  # Exclude the query point itself.
            rows.append(i)
            cols.append(j)
            vals.append(1.0)

    W = sp.coo_matrix((vals, (rows, cols)), shape=(coords.shape[0], coords.shape[0]))
    W = W.maximum(W.T)  # Symmetrize the adjacency matrix.
    return W.tocsr()


def moran_i_single_binary(x, W):
    """
    Compute Moran's I for a binary vector x indicating membership in one cluster.
    x: shape (n_spots,)
    W: sparse adjacency matrix
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]

    x_mean = x.mean()
    z = x - x_mean

    W_sum = W.sum()
    if W_sum == 0:
        return np.nan

    den = np.sum(z ** 2)
    if den == 0:
        return np.nan

    num = z @ (W @ z)
    I = (n / W_sum) * (num / den)
    return float(I)


def mean_cluster_moran(labels, coords, n_neighbors=8):
    """
    Compute Moran's I for each one-vs-rest cluster indicator and average the results.
    Returns:
        moran_i_mean, moran_i_each_dict
    """
    labels = np.asarray(labels)
    coords = np.asarray(coords, dtype=np.float64)

    W = build_spatial_binary_adj(coords, n_neighbors=n_neighbors)
    uniq = np.unique(labels)

    moran_dict = {}
    valid_values = []

    for c in uniq:
        x = (labels == c).astype(np.float64)
        I = moran_i_single_binary(x, W)
        moran_dict[int(c)] = I
        if not np.isnan(I):
            valid_values.append(I)

    if len(valid_values) == 0:
        return np.nan, moran_dict

    return float(np.mean(valid_values)), moran_dict
def spatial_neighbor_purity(labels, coords, n_neighbors=8):
    """
    For each spot, compute the fraction of its spatial kNN neighbors assigned to the same cluster, then average over spots.
    Returns:
        mean_purity, per_spot_purity
    """
    from sklearn.neighbors import NearestNeighbors

    labels = np.asarray(labels)
    coords = np.asarray(coords, dtype=np.float64)

    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    nbrs.fit(coords)
    _, idx = nbrs.kneighbors(coords)

    purities = []
    for i in range(coords.shape[0]):
        neigh = idx[i, 1:]
        same = np.mean(labels[neigh] == labels[i])
        purities.append(float(same))

    purities = np.asarray(purities, dtype=np.float64)
    return float(np.mean(purities)), purities


def mean_lcc_ratio(labels, coords, n_neighbors=8):
    """
    For each cluster, use the fixed spatial kNN graph to compute:
        Size of the largest connected component / total number of spots in the cluster
    Average the ratios across clusters.
    """
    import scipy.sparse.csgraph as csgraph

    labels = np.asarray(labels)
    coords = np.asarray(coords, dtype=np.float64)

    W = build_spatial_binary_adj(coords, n_neighbors=n_neighbors)
    uniq = np.unique(labels)

    ratio_dict = {}
    valid_values = []

    for c in uniq:
        idx_c = np.where(labels == c)[0]
        if len(idx_c) == 0:
            ratio_dict[int(c)] = np.nan
            continue

        if len(idx_c) == 1:
            ratio_dict[int(c)] = 1.0
            valid_values.append(1.0)
            continue

        subW = W[idx_c][:, idx_c]
        n_components, comp_labels = csgraph.connected_components(subW, directed=False)

        comp_sizes = np.bincount(comp_labels)
        largest = comp_sizes.max()
        ratio = float(largest / len(idx_c))

        ratio_dict[int(c)] = ratio
        valid_values.append(ratio)

    if len(valid_values) == 0:
        return np.nan, ratio_dict

    return float(np.mean(valid_values)), ratio_dict

# ============================================================
# Utility functions
# ============================================================
def ensure_dense(X):
    """Safely convert a sparse matrix to a dense NumPy array."""
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype=np.float32)


def save_metrics_txt(metrics: dict, out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k} = {v}\n")


def run_leiden_pipeline(
    adata_input: sc.AnnData,
    method_name: str,
    outdir: str,
    seed: int,
    use_existing_rep: bool = False,
    rep_key: str = None,
):
    """
    Run the common clustering and evaluation workflow for the baselines.

    Parameters
    ----------
    adata_input : AnnData
        Input data object
    method_name : str
        Method name used in output filenames
    outdir : str
        Output directory
    seed : int
        Random seed
    use_existing_rep : bool
        Whether to use an existing representation, such as Geneformer embeddings, as input
    rep_key : str
        When use_existing_rep=True, a representation key can be specified. The script uses adata.X by default.
    """
    os.makedirs(outdir, exist_ok=True)

    adata = adata_input.copy()

    # --------------------------------------------------------
    # Prepare the input representation.
    # --------------------------------------------------------
    if use_existing_rep:
        X_base = ensure_dense(adata.X)
        adata_work = sc.AnnData(X=X_base, obs=adata.obs.copy(), obsm={})
        if "spatial" in adata.obsm:
            adata_work.obsm["spatial"] = np.asarray(adata.obsm["spatial"][:, :2], dtype=float)
    else:
        # PCA + Leiden: Normalize the expression matrix, apply log1p, and run PCA.
        X_base = adata.X
        adata_work = adata.copy()

        # Apply the common preprocessing to the expression matrix here.
        # Normalize the expression matrix and apply log1p.
        if "log1p" not in adata_work.uns:
            sc.pp.normalize_total(adata_work, target_sum=1e4)
            sc.pp.log1p(adata_work)
        else:
            print("Input appears already log1p-transformed, skip normalize/log1p.")

        X_base = ensure_dense(adata_work.X)

    # --------------------------------------------------------
    # PCA
    # --------------------------------------------------------
    n_obs, n_feat = X_base.shape
    n_comps = min(50, n_feat, n_obs - 1)

    adata_eval = sc.AnnData(X=X_base, obs=adata_work.obs.copy(), obsm={})
    if "spatial" in adata_work.obsm:
        adata_eval.obsm["spatial"] = np.asarray(adata_work.obsm["spatial"][:, :2], dtype=float)

    sc.pp.pca(adata_eval, n_comps=n_comps)
    n_pcs_use = min(30, n_comps)

    sc.pp.neighbors(
        adata_eval,
        use_rep="X_pca",
        n_neighbors=15,
        n_pcs=n_pcs_use,
        random_state=seed,
        method="umap",
    )
    sc.tl.leiden(
        adata_eval,
        resolution=0.5,
        random_state=seed,
        flavor="igraph",
        directed=False,
        n_iterations=2,
    )

    labels = adata_eval.obs["leiden"].astype(int).values
    n_clusters = len(np.unique(labels))
    print(f"\n=== {method_name} ===")
    print(f"Leiden clusters = {n_clusters}")

    sil = None
    ch = None
    db = None
    moran_i_mean = None
    moran_i_each = None
    neighbor_purity_mean = None
    neighbor_purity_each = None
    lcc_ratio_mean = None
    lcc_ratio_each = None

    eval_X = adata_eval.obsm["X_pca"][:, :n_pcs_use]

    if n_clusters >= 2:
        sil = float(silhouette_score(eval_X, labels))
        ch = float(calinski_harabasz_score(eval_X, labels))
        db = float(davies_bouldin_score(eval_X, labels))

        if "spatial" in adata_eval.obsm:
            coords = adata_eval.obsm["spatial"][:, :2]
            moran_i_mean, moran_i_each = mean_cluster_moran(
                labels=labels,
                coords=coords,
                n_neighbors=8,
            )
            neighbor_purity_mean, neighbor_purity_each = spatial_neighbor_purity(
                labels=labels,
                coords=coords,
                n_neighbors=8,
            )

            lcc_ratio_mean, lcc_ratio_each = mean_lcc_ratio(
                labels=labels,
                coords=coords,
                n_neighbors=8,
            )

        print(f"Silhouette(PCA) = {sil}")
        print(f"CH(PCA) = {ch}")
        print(f"DB(PCA) = {db}")
        print(f"Moran's I mean = {moran_i_mean}")
        print(f"Spatial neighbor purity = {neighbor_purity_mean}")
        print(f"LCC ratio mean = {lcc_ratio_mean}")

        # UMAP plot
        reducer = umap.UMAP(random_state=seed)
        emb2d = reducer.fit_transform(eval_X)

        plt.figure(figsize=(8, 6))
        plt.scatter(emb2d[:, 0], emb2d[:, 1], c=labels, s=5, cmap="tab20")
        plt.title(f"UMAP Leiden ({method_name})")
        plt.savefig(os.path.join(outdir, f"umap_{method_name}.png"), dpi=150, bbox_inches="tight")
        plt.close()

        # Spatial plot
        if "spatial" in adata_eval.obsm:
            coords_plot = adata_eval.obsm["spatial"][:, :2]
            plt.figure(figsize=(6, 8))
            plt.scatter(coords_plot[:, 0], coords_plot[:, 1], c=labels, s=8, cmap="tab20")
            plt.gca().invert_yaxis()
            plt.title(f"Spatial Plot ({method_name})")
            plt.savefig(os.path.join(outdir, f"spatial_{method_name}.png"), dpi=150, bbox_inches="tight")
            plt.close()

    # Save the H5AD file.
    adata_eval.write(os.path.join(outdir, f"{method_name}.h5ad"))

    metrics = {
        "method": method_name,
        "clusters": n_clusters,
        "silhouette_pca": sil,
        "calinski_harabasz_pca": ch,
        "davies_bouldin_pca": db,
        "moran_i_mean": moran_i_mean,
        "spatial_neighbor_purity": neighbor_purity_mean,
        "lcc_ratio_mean": lcc_ratio_mean,
    }
    save_metrics_txt(metrics, os.path.join(outdir, f"metrics_{method_name}.txt"))

    return metrics


# ============================================================
# Main
# ============================================================
def main(args):
    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    all_results = []

    # --------------------------------------------------------
    # 1) PCA + Leiden
    # --------------------------------------------------------
    print("\nLoading raw expression AnnData for PCA + Leiden ...")
    adata_raw = sc.read_h5ad(args.raw_h5ad)

    if "spatial" not in adata_raw.obsm:
        raise ValueError("raw_h5ad is missing obsm['spatial'], which is required for spatial plots and Moran's I.")

    pca_outdir = os.path.join(args.outdir, "pca_leiden")
    metrics_pca = run_leiden_pipeline(
        adata_input=adata_raw,
        method_name="pca_leiden",
        outdir=pca_outdir,
        seed=args.seed,
        use_existing_rep=False,
    )
    metrics_pca["dataset"] = args.dataset_name
    all_results.append(metrics_pca)

    # --------------------------------------------------------
    # 2) Geneformer + Leiden
    # --------------------------------------------------------
    print("\nLoading Geneformer AnnData for Geneformer + Leiden ...")
    adata_geneformer = sc.read_h5ad(args.geneformer_h5ad)

    if "spatial" not in adata_geneformer.obsm:
        raise ValueError("geneformer_h5ad is missing obsm['spatial'], which is required for spatial plots and Moran's I.")

    geneformer_outdir = os.path.join(args.outdir, "geneformer_leiden")
    metrics_geneformer = run_leiden_pipeline(
        adata_input=adata_geneformer,
        method_name="geneformer_leiden",
        outdir=geneformer_outdir,
        seed=args.seed,
        use_existing_rep=True,
    )
    metrics_geneformer["dataset"] = args.dataset_name
    all_results.append(metrics_geneformer)

    # --------------------------------------------------------
    # 3) Save the summary.
    # --------------------------------------------------------
    df = pd.DataFrame(all_results)
    summary_csv = os.path.join(args.outdir, "non_gnn_baselines_summary.csv")
    df.to_csv(summary_csv, index=False)
    print(f"\nSaved summary: {summary_csv}")
    print("\n=== Done ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--raw_h5ad", type=str, required=True,
                        help="Raw/HVG AnnData for PCA + Leiden baseline")
    parser.add_argument("--geneformer_h5ad", type=str, required=True,
                        help="Geneformer embedding AnnData for Geneformer + Leiden baseline")
    parser.add_argument("--outdir", type=str, required=True,
                        help="Output directory")
    parser.add_argument("--dataset_name", type=str, default="dataset",
                        help="Dataset name for summary table")
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    main(args)