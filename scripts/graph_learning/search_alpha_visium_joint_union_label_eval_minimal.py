# -*- coding: utf-8 -*-
"""
Filename:
    search_alpha_visium_joint_union_label_eval_minimal.py

Purpose
================
Purpose
1) Support spatial and expression graphs whose edge sets differ.
2) Use the original alpha weighting definition below
       w_joint = alpha * w_spatial + (1 - alpha) * w_expr
   to construct the joint graph.
3) Run the following steps automatically for each alpha:
   - Construct the joint graph.
   - Train SEST-GNN (DGI).
   - Run Leiden clustering.
   - Generate UMAP and spatial plots.
   - Evaluate clustering metrics.
4) Summarize the results across alpha values and select the best alpha.
5) Optionally use existing manual labels to report supervised diagnostics such as ARI, NMI, AMI, FMI, and V-measure. Alpha selection remains unsupervised.

Notes
----
- Alpha denotes the weight of the spatial graph.
- Combine weights over the union of edges, matching edges by their node pairs.
- Use the existing training, clustering, plotting, H5AD export, and unsupervised alpha selection workflow.
- Use manual labels only for diagnostics and leave adata_g.obs and best_alpha unchanged.

Inputs
----
1) --adata
   AnnData containing Geneformer embeddings and spatial coordinates
   Examples:
   data/crc_visium/crc_visium_geneformer_layer12.h5ad

2) --spatial_edges
   Spatial graph edge file with shape (2, E1)

3) --spatial_weights
   Spatial graph weight file with shape (E1,)

4) --expr_edges
   Expression graph edge file with shape (2, E2)

5) --expr_weights
   Expression graph weight file with shape (E2,)

6) --alphas
   One or more alpha values, for example:
   0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0

Outputs
----
Files written under --outdir:
1) graphs/
   - joint_edges_alpha*.npy
   - joint_weights_alpha*.npy
   - joint_graph_stats_alpha*.txt

2) alpha_*/ subdirectories
   - joint_alpha*.embedding.npy
   - umap_leiden_alpha*.png
   - spatial_alpha*.png
   - metrics_alpha*.txt
   - <prefix>_joint_alpha*.h5ad

3) Summary files
   - alpha_metrics_summary.csv
   - best_alpha.txt
   - supervised_alpha_metrics_summary.csv (generated only with --label_key)

Example command
--------
python search_alpha_visium_joint_union.py \
  --adata data/crc_visium/crc_visium_geneformer_layer12.h5ad \
  --spatial_edges crc_visium/graphs_visium/spatial_k8_edges.npy \
  --spatial_weights crc_visium/graphs_visium/spatial_k8_weights.npy \
  --expr_edges crc_visium/graphs_visium/expr_k8_edges.npy \
  --expr_weights crc_visium/graphs_visium/expr_k8_weights.npy \
  --alphas 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 \
  --outdir crc_visium/sestgnn_alpha_search \
  --prefix crc_visium \
  --epochs 300 \
  --hidden_dim 256 \
  --lr 1e-3 \
  --seed 0
"""

import os
import argparse
import random
import numpy as np
import pandas as pd
import scanpy as sc
import torch
import copy
from torch import nn
from torch_geometric.nn import GCNConv
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    fowlkes_mallows_score,
    homogeneity_completeness_v_measure,
)
import umap
import matplotlib.pyplot as plt
import scipy.sparse as sp


# ============================================================
# Random seed
# ============================================================
def set_seed(seed: int):
    print(f"Setting global seed = {seed}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Additional configuration
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Optionally restrict CUDA device visibility.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


# ============================================================
# Load and normalize graphs.
# ============================================================
def load_graph(edges_path, weights_path):
    edge_index = np.load(edges_path)
    edge_weight = np.load(weights_path)

    if edge_index.shape[0] != 2:
        raise ValueError(f"Expected edge_index with shape (2, E), got {edge_index.shape}")

    if edge_index.shape[1] != edge_weight.shape[0]:
        raise ValueError(
            f"Edge/weight size mismatch: edge_index={edge_index.shape}, edge_weight={edge_weight.shape}"
        )

    return edge_index, edge_weight


def normalize_weights(w):
    w = w.astype(np.float64)
    w_min = w.min()
    w_max = w.max()
    if np.isclose(w_max, w_min):
        return np.zeros_like(w, dtype=np.float32)
    w = (w - w_min) / (w_max - w_min + 1e-12)
    return w.astype(np.float32)


def build_edge_dict(edge_index, edge_weight):
    """
    key = (src, dst), value = weight
    For duplicate edges, retain the maximum weight.
    """
    edge_dict = {}
    for k in range(edge_index.shape[1]):
        src = int(edge_index[0, k])
        dst = int(edge_index[1, k])
        w = float(edge_weight[k])
        key = (src, dst)

        if key in edge_dict:
            if w > edge_dict[key]:
                edge_dict[key] = w
        else:
            edge_dict[key] = w
    return edge_dict


def build_joint_union_graph(edge_s, w_s, edge_e, w_e, alpha):
    """
    Construct the joint graph over the union of edges:
        w_joint = alpha * w_spatial + (1 - alpha) * w_expr

    Alpha is the weight of the spatial graph.
    """
    spatial_dict = build_edge_dict(edge_s, w_s)
    expr_dict = build_edge_dict(edge_e, w_e)

    spatial_keys = set(spatial_dict.keys())
    expr_keys = set(expr_dict.keys())

    union_keys = spatial_keys | expr_keys
    shared_keys = spatial_keys & expr_keys
    spatial_only = spatial_keys - expr_keys
    expr_only = expr_keys - spatial_keys

    union_keys = sorted(union_keys)

    src_list = []
    dst_list = []
    joint_w_list = []

    for key in union_keys:
        ws = spatial_dict.get(key, 0.0)
        we = expr_dict.get(key, 0.0)
        wj = alpha * ws + (1.0 - alpha) * we

        src_list.append(key[0])
        dst_list.append(key[1])
        joint_w_list.append(wj)

    joint_edge_index = np.vstack([src_list, dst_list]).astype(np.int64)
    joint_weight = np.array(joint_w_list, dtype=np.float32)

    stats = {
        "n_spatial_edges_raw": int(edge_s.shape[1]),
        "n_expr_edges_raw": int(edge_e.shape[1]),
        "n_spatial_unique": len(spatial_keys),
        "n_expr_unique": len(expr_keys),
        "n_shared": len(shared_keys),
        "n_spatial_only": len(spatial_only),
        "n_expr_only": len(expr_only),
        "n_union": len(union_keys),
    }

    return joint_edge_index, joint_weight, stats


def write_stats(stats, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for k, v in stats.items():
            f.write(f"{k}\t{v}\n")

# ============================================================
# Moran's I for spatial coherence
# ============================================================
def build_spatial_binary_adj(coords, n_neighbors=8):
    """
    Construct a symmetric binary spatial adjacency matrix W from the spatial coordinates.
    coords: (n_spots, 2)
    Returns a SciPy CSR sparse matrix.
    """
    from sklearn.neighbors import NearestNeighbors

    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean")
    nbrs.fit(coords)
    _, idx = nbrs.kneighbors(coords)

    rows = []
    cols = []
    vals = []

    for i in range(coords.shape[0]):
        for j in idx[i, 1:]:   # Exclude the query point itself.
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
        neigh = idx[i, 1:]   # Exclude the query point itself.
        same = np.mean(labels[neigh] == labels[i])
        purities.append(float(same))

    purities = np.asarray(purities, dtype=np.float64)
    return float(np.mean(purities)), purities


def mean_lcc_ratio(labels, coords, n_neighbors=8):
    """
    For each cluster, use the fixed spatial kNN graph to compute:
        Size of the largest connected component / total number of spots in the cluster
    Average the ratios across clusters.

    Returns:
        lcc_ratio_mean, lcc_ratio_each_dict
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
# Optional diagnostics against manual labels
# ============================================================
def check_label_key(adata, label_key):
    """
    Verify that the manual label column exists and leave adata.obs intact.

    Skip supervised diagnostics when label_key is None.
    """
    if label_key is None:
        return

    if label_key not in adata.obs.columns:
        raise KeyError(
            f"Specified --label_key={label_key} was not found in adata.obs.\n"
            f"Available obs columns: {list(adata.obs.columns)}"
        )

    s = adata.obs[label_key]
    valid = s.notna()
    s_str = s.astype(str)
    invalid_like = s_str.str.lower().isin(["", "nan", "none", "na", "unknown", "unassigned"])
    valid = valid & (~invalid_like)

    print(
        f"\nUsing reference label from adata.obs['{label_key}'] "
        f"for diagnostics only, valid count = {int(valid.sum())}/{adata.n_obs}"
    )
    print("Reference label counts:")
    print(s_str[valid].value_counts())


def compute_supervised_diagnostics(labels, adata, label_key):
    """
    Compute supervised diagnostics from an existing manual label column.

    Notes:
    1) Keep the reference labels outside adata_g.obs.
    2) Select best_alpha using unsupervised metrics.
    3) Report these additional diagnostics for manually annotated datasets such as DLPFC.
    """
    if label_key is None:
        return None, None

    ref = adata.obs[label_key]
    ref_str = ref.astype(str)

    valid = ref.notna()
    invalid_like = ref_str.str.lower().isin(["", "nan", "none", "na", "unknown", "unassigned"])
    valid = valid & (~invalid_like)

    valid_mask = valid.to_numpy()
    n_valid = int(valid_mask.sum())

    result = {
        "label_key": label_key,
        "n_label_valid": n_valid,
        "n_label_total": int(adata.n_obs),
        "n_reference_classes": np.nan,
        "ari": np.nan,
        "nmi": np.nan,
        "ami": np.nan,
        "fmi": np.nan,
        "homogeneity": np.nan,
        "completeness": np.nan,
        "v_measure": np.nan,
    }

    if n_valid == 0:
        return result, None

    y_true = ref_str.to_numpy()[valid_mask]
    y_pred = np.asarray(labels).astype(str)[valid_mask]

    result["n_reference_classes"] = int(len(np.unique(y_true)))

    # These scikit-learn metrics accept string labels.
    result["ari"] = float(adjusted_rand_score(y_true, y_pred))
    result["nmi"] = float(normalized_mutual_info_score(y_true, y_pred))
    result["ami"] = float(adjusted_mutual_info_score(y_true, y_pred))
    result["fmi"] = float(fowlkes_mallows_score(y_true, y_pred))

    h, c, v = homogeneity_completeness_v_measure(y_true, y_pred)
    result["homogeneity"] = float(h)
    result["completeness"] = float(c)
    result["v_measure"] = float(v)

    contingency = pd.crosstab(
        pd.Series(y_true, name=label_key),
        pd.Series(y_pred, name="leiden"),
    )

    return result, contingency


def write_supervised_diagnostics(metrics, contingency, alpha_outdir, alpha):
    """
    Save supervised diagnostics separately for each alpha.
    """
    if metrics is None:
        return

    alpha_str = str(alpha).replace(".", "_")

    metrics_path = os.path.join(alpha_outdir, f"supervised_metrics_alpha{alpha_str}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        for k, v in metrics.items():
            f.write(f"{k} = {v}\n")

    if contingency is not None:
        contingency_path = os.path.join(
            alpha_outdir,
            f"contingency_reference_vs_leiden_alpha{alpha_str}.csv"
        )
        contingency.to_csv(contingency_path)

    print("Supervised label diagnostics:")
    for k in ["ari", "nmi", "ami", "fmi", "homogeneity", "completeness", "v_measure"]:
        print(f"  {k} = {metrics.get(k)}")


# ============================================================
# GNN Encoder + DGI
# ============================================================
class GNNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

    def forward(self, x, edge_index, edge_weight=None):
        x = torch.relu(self.conv1(x, edge_index, edge_weight=edge_weight))
        x = self.conv2(x, edge_index, edge_weight=edge_weight)
        return x


class DeepGraphInfomax(nn.Module):
    def __init__(self, hidden_dim, encoder):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.encoder = encoder
        self.weight = nn.Linear(hidden_dim, hidden_dim)

    def corruption(self, x):
        idx = torch.randperm(x.size(0), device=x.device)
        return x[idx]

    def forward(self, x, edge_index, edge_weight=None):
        h = self.encoder(x, edge_index, edge_weight=edge_weight)
        h_corrupt = self.encoder(self.corruption(x), edge_index, edge_weight=edge_weight)

        summary = torch.sigmoid(h.mean(dim=0))

        pos = torch.sum(h * self.weight(summary), dim=1)
        neg = torch.sum(h_corrupt * self.weight(summary), dim=1)

        loss = -torch.mean(
            torch.log(torch.sigmoid(pos) + 1e-12) +
            torch.log(1 - torch.sigmoid(neg) + 1e-12)
        )
        return loss, h


# ============================================================
# Train and evaluate the model.
# ============================================================
def train_one_alpha(
    adata,
    X_np,
    joint_edge_index_np,
    joint_weight_np,
    alpha,
    args,
    device,
    alpha_outdir,
):
    os.makedirs(alpha_outdir, exist_ok=True)

    X = torch.tensor(X_np, dtype=torch.float32).to(device)
    edge_index = torch.tensor(joint_edge_index_np, dtype=torch.long).to(device)
    edge_weight = torch.tensor(joint_weight_np, dtype=torch.float32).to(device)

    feat_dim = X_np.shape[1]
    encoder = GNNEncoder(feat_dim, args.hidden_dim).to(device)
    dgi = DeepGraphInfomax(args.hidden_dim, encoder).to(device)
    optimizer = torch.optim.Adam(dgi.parameters(), lr=args.lr)

    print(f"\n=== Training joint GNN (alpha={alpha}) ===")

    best_loss = float("inf")
    best_epoch = -1
    best_state = None

    for epoch in range(1, args.epochs + 1):
        dgi.train()
        optimizer.zero_grad()

        loss, h = dgi(X, edge_index, edge_weight=edge_weight)
        loss.backward()
        optimizer.step()

        loss_value = float(loss.item())
        if loss_value < best_loss:
            best_loss = loss_value
            best_epoch = epoch
            best_state = copy.deepcopy(dgi.state_dict())

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:5d}, DGI loss = {loss_value:.4f}")

    print(f"Best epoch = {best_epoch}, best loss = {best_loss:.6f}")

    # Restore the best model parameters.
    dgi.load_state_dict(best_state)
    dgi.eval()

    with torch.no_grad():
        emb = dgi.encoder(X, edge_index, edge_weight=edge_weight).detach().cpu().numpy()

    emb_path = os.path.join(alpha_outdir, f"joint_alpha{alpha}_embedding.npy")
    np.save(emb_path, emb)

    # ---------------------------
    # Evaluate by running PCA, neighbor graph construction, and Leiden clustering.
    # Compute metrics in PCA space.
    # ---------------------------
    adata_g = sc.AnnData(X=emb, obs=adata.obs.copy())
    adata_g.obsm["X_sestgnn"] = emb

    n_comps = min(50, emb.shape[1], emb.shape[0] - 1)
    sc.pp.pca(adata_g, n_comps=n_comps)

    n_pcs_use = min(30, n_comps)
    sc.pp.neighbors(
        adata_g,
        use_rep="X_pca",
        n_neighbors=15,
        n_pcs=n_pcs_use,
        random_state=args.seed,
        method="umap"
    )
    sc.tl.leiden(
        adata_g,
        resolution=0.5,
        random_state=args.seed,
        flavor="igraph",
        directed=False,
        n_iterations=2
    )

    labels = adata_g.obs["leiden"].astype(int).values
    n_clusters = len(np.unique(labels))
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
    supervised_metrics = None
    contingency = None

    # Compute metrics in PCA space.
    eval_X = adata_g.obsm["X_pca"][:, :n_pcs_use]

    if n_clusters >= 2:
        sil = float(silhouette_score(eval_X, labels))
        ch = float(calinski_harabasz_score(eval_X, labels))
        db = float(davies_bouldin_score(eval_X, labels))
        coords = adata.obsm["spatial"][:, :2]
        moran_i_mean, moran_i_each = mean_cluster_moran(
            labels=labels,
            coords=coords,
            n_neighbors=8
        )
        neighbor_purity_mean, neighbor_purity_each = spatial_neighbor_purity(
            labels=labels,
            coords=coords,
            n_neighbors=8
        )

        lcc_ratio_mean, lcc_ratio_each = mean_lcc_ratio(
            labels=labels,
            coords=coords,
            n_neighbors=8
        )

        print(f"Silhouette(PCA) = {sil}")
        print(f"CH(PCA) = {ch}")
        print(f"DB(PCA) = {db}")
        print(f"Moran's I mean = {moran_i_mean}")
        print(f"Spatial neighbor purity = {neighbor_purity_mean}")
        print(f"LCC ratio mean = {lcc_ratio_mean}")

        supervised_metrics, contingency = compute_supervised_diagnostics(
            labels=labels,
            adata=adata,
            label_key=args.label_key,
        )
        write_supervised_diagnostics(
            metrics=supervised_metrics,
            contingency=contingency,
            alpha_outdir=alpha_outdir,
            alpha=alpha,
        )

        # Use UMAP for visualization only.
        reducer = umap.UMAP(random_state=args.seed)
        emb2d = reducer.fit_transform(eval_X)

        plt.figure(figsize=(8, 6))
        plt.scatter(emb2d[:, 0], emb2d[:, 1], c=labels, s=5, cmap="tab20")
        plt.title(f"UMAP Leiden (alpha={alpha})")
        plt.savefig(os.path.join(alpha_outdir, f"umap_leiden_alpha{alpha}.png"), dpi=150)
        plt.close()

        coords_plot = adata.obsm["spatial"][:, :2]
        plt.figure(figsize=(6, 8))
        plt.scatter(coords_plot[:, 0], coords_plot[:, 1], c=labels, s=8, cmap="tab20")
        plt.gca().invert_yaxis()
        plt.title(f"Spatial Plot (alpha={alpha})")
        plt.savefig(os.path.join(alpha_outdir, f"spatial_alpha{alpha}.png"), dpi=150)
        plt.close()

    # Save the H5AD file.
    adata_g.write(os.path.join(alpha_outdir, f"{args.prefix}_joint_alpha{alpha}.h5ad"))

    # Save evaluation metrics.
    metrics_path = os.path.join(alpha_outdir, f"metrics_alpha{alpha}.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"alpha = {alpha}\n")
        f.write(f"best_epoch = {best_epoch}\n")
        f.write(f"best_loss = {best_loss}\n")
        f.write(f"clusters = {n_clusters}\n")
        f.write(f"silhouette_pca = {sil}\n")
        f.write(f"calinski_harabasz_pca = {ch}\n")
        f.write(f"davies_bouldin_pca = {db}\n")
        f.write(f"moran_i_mean = {moran_i_mean}\n")
        f.write(f"spatial_neighbor_purity = {neighbor_purity_mean}\n")
        f.write(f"lcc_ratio_mean = {lcc_ratio_mean}\n") 
        if supervised_metrics is not None:
            f.write("\n[supervised_label_diagnostics]\n")
            for k, v in supervised_metrics.items():
                f.write(f"{k} = {v}\n")

    result_dict = {
        "alpha": alpha,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "clusters": n_clusters,
        "silhouette": sil,
        "calinski_harabasz": ch,
        "davies_bouldin": db,
        "moran_i_mean": moran_i_mean,
        "spatial_neighbor_purity": neighbor_purity_mean,
        "lcc_ratio_mean": lcc_ratio_mean,
        "embedding_path": emb_path,
        "alpha_outdir": alpha_outdir,
    }

    if supervised_metrics is not None:
        for k, v in supervised_metrics.items():
            result_dict[f"label_{k}"] = v

    return result_dict


def pick_best_alpha(df):
    """
    Select the best alpha using a combined rank score:
    - Higher silhouette scores are better.
    - Higher Calinski–Harabasz scores are better.
    - Lower Davies–Bouldin scores are better.

    Prefer a smaller total_rank.
    """
    valid = df.dropna(subset=["silhouette", "calinski_harabasz", "davies_bouldin"]).copy()
    if len(valid) == 0:
        return None, None

    valid["rank_sil"] = valid["silhouette"].rank(ascending=False, method="min")
    valid["rank_ch"] = valid["calinski_harabasz"].rank(ascending=False, method="min")
    valid["rank_db"] = valid["davies_bouldin"].rank(ascending=True, method="min")
    valid["total_rank"] = valid["rank_sil"] + valid["rank_ch"] + valid["rank_db"]

    best_row = valid.sort_values(
        by=["total_rank", "rank_sil", "rank_ch", "rank_db", "alpha"],
        ascending=[True, True, True, True, True]
    ).iloc[0]

    return best_row["alpha"], valid


# ============================================================
# Main
# ============================================================
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}, seed: {args.seed}")
    set_seed(args.seed)

    os.makedirs(args.outdir, exist_ok=True)
    graph_outdir = os.path.join(args.outdir, "graphs")
    os.makedirs(graph_outdir, exist_ok=True)

    print("\n=== Loading AnnData ===")
    adata = sc.read_h5ad(args.adata)
    print(adata)
    check_label_key(adata, args.label_key)
    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=np.float32)
    print(f"Num spots = {X.shape[0]}, feature dim = {X.shape[1]}")

    print("\n=== Loading spatial / expr graphs ===")
    edge_s, w_s = load_graph(args.spatial_edges, args.spatial_weights)
    edge_e, w_e = load_graph(args.expr_edges, args.expr_weights)
    w_s = normalize_weights(w_s)
    w_e = normalize_weights(w_e)

    all_results = []

    for alpha in args.alphas:
        set_seed(args.seed)
        print(f"\n##############################")
        print(f"### Alpha = {alpha}")
        print(f"##############################")

        joint_edge_index, joint_weight, stats = build_joint_union_graph(
            edge_s, w_s, edge_e, w_e, alpha
        )

        alpha_str = str(alpha).replace(".", "_")
        edge_path = os.path.join(graph_outdir, f"joint_edges_alpha{alpha_str}.npy")
        weight_path = os.path.join(graph_outdir, f"joint_weights_alpha{alpha_str}.npy")
        stats_path = os.path.join(graph_outdir, f"joint_graph_stats_alpha{alpha_str}.txt")

        np.save(edge_path, joint_edge_index)
        np.save(weight_path, joint_weight)
        write_stats(stats, stats_path)

        print(f"Saved edges:   {edge_path} shape={joint_edge_index.shape}")
        print(f"Saved weights: {weight_path} shape={joint_weight.shape}")
        print(f"Saved stats:   {stats_path}")

        alpha_outdir = os.path.join(args.outdir, f"alpha_{alpha_str}")

        result = train_one_alpha(
            adata=adata,
            X_np=X,
            joint_edge_index_np=joint_edge_index,
            joint_weight_np=joint_weight,
            alpha=alpha,
            args=args,
            device=device,
            alpha_outdir=alpha_outdir,
        )
        all_results.append(result)

    # Summarize results.
    df = pd.DataFrame(all_results)
    summary_csv = os.path.join(args.outdir, "alpha_metrics_summary.csv")
    df.to_csv(summary_csv, index=False)
    print(f"\nSaved summary: {summary_csv}")

    best_alpha, ranked_df = pick_best_alpha(df)

    if ranked_df is not None:
        ranked_csv = os.path.join(args.outdir, "alpha_metrics_ranked.csv")
        ranked_df.to_csv(ranked_csv, index=False)
        print(f"Saved ranked summary: {ranked_csv}")

    if args.label_key is not None:
        label_cols = [c for c in df.columns if c.startswith("label_")]
        if len(label_cols) > 0:
            supervised_cols = ["alpha", "clusters"] + label_cols
            supervised_df = df[supervised_cols].copy()
            supervised_csv = os.path.join(args.outdir, "supervised_alpha_metrics_summary.csv")
            supervised_df.to_csv(supervised_csv, index=False)
            print(f"Saved supervised diagnostic summary: {supervised_csv}")

            valid_label_df = supervised_df.dropna(subset=["label_ari", "label_nmi"], how="all").copy()
            if len(valid_label_df) > 0:
                best_by_ari = valid_label_df.sort_values(
                    by=["label_ari", "label_nmi", "alpha"],
                    ascending=[False, False, True]
                ).iloc[0]

                diagnostic_txt = os.path.join(args.outdir, "label_diagnostic_best_alpha.txt")
                with open(diagnostic_txt, "w", encoding="utf-8") as f:
                    f.write("This alpha is selected only by label diagnostics.\n")
                    f.write("It is NOT used to replace the unsupervised best_alpha.txt.\n")
                    f.write(f"best_alpha_by_ari\t{best_by_ari['alpha']}\n")
                    f.write(f"ari\t{best_by_ari.get('label_ari')}\n")
                    f.write(f"nmi\t{best_by_ari.get('label_nmi')}\n")
                    f.write(f"ami\t{best_by_ari.get('label_ami')}\n")
                    f.write(f"v_measure\t{best_by_ari.get('label_v_measure')}\n")
                print(f"Saved label diagnostic best alpha: {diagnostic_txt}")

    best_txt = os.path.join(args.outdir, "best_alpha.txt")
    with open(best_txt, "w", encoding="utf-8") as f:
        if best_alpha is None:
            f.write("No valid alpha found (all metrics invalid).\n")
            print("No valid alpha found.")
        else:
            f.write(f"best_alpha\t{best_alpha}\n")
            print(f"\n✅ Best alpha = {best_alpha}")

    print(f"Saved best alpha: {best_txt}")
    print("\n=== Done ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--adata", type=str, required=True,
                        help="Geneformer embedding + spatial AnnData (.h5ad)")
    parser.add_argument("--spatial_edges", required=True,
                        help="Path to spatial_k*_edges.npy")
    parser.add_argument("--spatial_weights", required=True,
                        help="Path to spatial_k*_weights.npy")
    parser.add_argument("--expr_edges", required=True,
                        help="Path to expr_k*_edges.npy")
    parser.add_argument("--expr_weights", required=True,
                        help="Path to expr_k*_weights.npy")

    parser.add_argument("--alphas", nargs="+", type=float, required=True,
                        help="alpha list, alpha = spatial weight")

    parser.add_argument("--outdir", type=str, required=True,
                        help="Output directory")
    parser.add_argument("--prefix", type=str, default="visium",
                        help="Prefix for output h5ad filename")

    parser.add_argument("--label_key", type=str, default=None,
                        help="Optional reference label column in adata.obs. "
                             "Only used for supervised diagnostics, not for alpha selection.")

    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    main(args)