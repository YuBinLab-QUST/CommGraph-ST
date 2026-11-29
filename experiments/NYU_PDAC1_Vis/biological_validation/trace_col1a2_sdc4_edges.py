#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Purpose: PDAC1 COL1A2-SDC4 spatial edge tracing
# Input: Graph-aligned counts, Geneformer AnnData and joint/spatial graphs
# Output: Directed LR edge scores and physical graph support
# Adapted from the original experimental source.
# Numerical calculations are preserved.

import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--base", required=True)
_parser.add_argument("--outdir", required=True)
_args = _parser.parse_args()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse




# ============================================================
# 1. Paths
# ============================================================

BASE = Path(_args.base)

RAW = BASE / (
    "08_markers_graph_aligned/"
    "Visium_Human_Breast_Cancer_raw_with_gnn_cluster.h5ad"
)

BACKEND = BASE / (
    "05_backend_input/"
    "NYU_PDAC1_Vis_geneformer_v2_316m_secondlast.h5ad"
)

JOINT = BASE / "07_joint_gnn/graphs/joint_edges_alpha0_3.npy"
WEIGHTS = BASE / "07_joint_gnn/graphs/joint_weights_alpha0_3.npy"
SPATIAL = BASE / "06_graphs/spatial_k8_edges.npy"

OUTDIR = Path(_args.outdir)
OUTDIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Parameters
# ============================================================

LIGAND = "COL1A2"
RECEPTOR = "SDC4"

SENDER = "4"
RECEIVER = "0"

TARGET_SUM = 10000.0
TOP_FRACTION = 0.40
WEIGHT_EPS = 1e-12


# ============================================================
# 3. Plot style
# ============================================================



# ============================================================
# 4. Helper functions
# ============================================================

def edge_keys(edges, n):
    """Build undirected keys for spatial-neighbor membership."""
    lo = np.minimum(edges[0], edges[1]).astype(np.int64)
    hi = np.maximum(edges[0], edges[1]).astype(np.int64)
    return lo * np.int64(n) + hi


def normalized_expression(adata, genes):
    """Raw counts -> normalize_total(1e4) -> log1p."""

    indices = adata.var_names.get_indexer(genes)

    if np.any(indices < 0):
        raise ValueError(f"Missing genes: {genes}")

    raw = adata.X[:, indices]

    if sparse.issparse(raw):
        raw = raw.toarray()

    raw = np.asarray(raw, dtype=np.float64)

    library = np.asarray(
        adata.X.sum(axis=1)
    ).reshape(-1).astype(np.float64)

    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Invalid raw expression matrix.")

    expr = np.log1p(
        raw * (TARGET_SUM / np.maximum(library, 1.0))[:, None]
    )

    return expr[:, 0], expr[:, 1]






# ============================================================
# 5. Main
# ============================================================

def main():

    # --------------------------------------------------------
    # Load and validate
    # --------------------------------------------------------

    for f in [RAW, BACKEND, JOINT, WEIGHTS, SPATIAL]:
        if not f.exists():
            raise FileNotFoundError(f)

    adata = sc.read_h5ad(RAW)
    backend = sc.read_h5ad(BACKEND, backed="r")

    try:
        aligned = adata.obs_names.equals(backend.obs_names)
    finally:
        backend.file.close()

    if not aligned:
        raise ValueError("AnnData node order does not match graph.")

    coords = np.asarray(
        adata.obsm["spatial"], dtype=float
    )[:, :2]

    labels = (
        adata.obs["gnn_cluster"]
        .astype(str)
        .to_numpy()
    )

    n = adata.n_obs

    ligand_expr, receptor_expr = normalized_expression(
        adata, [LIGAND, RECEPTOR]
    )

    joint = np.load(JOINT).astype(np.int64)
    weights = np.load(WEIGHTS).astype(np.float64)
    spatial = np.load(SPATIAL).astype(np.int64)

    if joint.shape[0] != 2 or spatial.shape[0] != 2:
        raise ValueError("Unexpected graph edge shape.")

    if joint.shape[1] != len(weights):
        raise ValueError("Edge-weight length mismatch.")

    if joint.min() < 0 or joint.max() >= n:
        raise ValueError("Invalid joint graph indices.")

    if spatial.min() < 0 or spatial.max() >= n:
        raise ValueError("Invalid spatial graph indices.")

    # --------------------------------------------------------
    # Identify directed LR edges
    # --------------------------------------------------------

    i, j = joint[0], joint[1]

    spatial_keys = np.unique(edge_keys(spatial, n))
    joint_keys = edge_keys(joint, n)

    is_spatial = np.isin(joint_keys, spatial_keys)

    directed = (
        (labels[i] == SENDER)
        & (labels[j] == RECEIVER)
    )

    valid_weight = (
        np.isfinite(weights)
        & (weights > WEIGHT_EPS)
    )

    pair_mask = directed & valid_weight
    spatial_mask = pair_mask & is_spatial

    # Graph-aware LR score
    scores = (
        weights
        * ligand_expr[i]
        * receptor_expr[j]
    )

    eligible = (
        spatial_mask
        & np.isfinite(scores)
        & (scores > 0)
    )

    eligible_idx = np.flatnonzero(eligible)

    if len(eligible_idx) == 0:
        raise ValueError("No positive spatial-supported LR edges.")

    # --------------------------------------------------------
    # Select top 20% high-scoring edges
    # --------------------------------------------------------

    n_show = max(
        1,
        int(np.ceil(TOP_FRACTION * len(eligible_idx)))
    )

    order = np.argsort(
        scores[eligible_idx]
    )[::-1]

    show_idx = eligible_idx[order[:n_show]]

    # --------------------------------------------------------
    # Export detailed edge table
    # --------------------------------------------------------

    idx = np.flatnonzero(pair_mask)

    detail = pd.DataFrame({
        "sender_spot": adata.obs_names[i[idx]].to_numpy(),
        "receiver_spot": adata.obs_names[j[idx]].to_numpy(),
        "sender_cluster": labels[i[idx]],
        "receiver_cluster": labels[j[idx]],
        "sender_x": coords[i[idx], 0],
        "sender_y": coords[i[idx], 1],
        "receiver_x": coords[j[idx], 0],
        "receiver_y": coords[j[idx], 1],
        "joint_weight": weights[idx],
        "ligand_expression": ligand_expr[i[idx]],
        "receptor_expression": receptor_expr[j[idx]],
        "weighted_lr_score": scores[idx],
        "spatial_knn_supported": is_spatial[idx],
        "displayed": np.isin(idx, show_idx)
    })

    detail = detail.sort_values(
        "weighted_lr_score",
        ascending=False
    )

    detail.to_csv(
        OUTDIR / "COL1A2_SDC4_cluster4_to_0_edges_v2.csv",
        index=False
    )

    # ========================================================
    # 6. Figure
    # ========================================================



if __name__ == "__main__":
    main()

