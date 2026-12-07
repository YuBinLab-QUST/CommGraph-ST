# -*- coding: utf-8 -*-
"""
Purpose
-------
Reproduce the within-FOV joint graph filtering procedure
used in the CosMx NSCLC TMA2 experiment on 2026-11-25.

Inputs
------
--adata
    Corrected 970-feature raw expression AnnData with GNN cluster labels.
--gnn
    GNN AnnData corresponding to alpha = 0.7.
--edges_path
    Original joint graph edge indices.
--weights_path
    Original joint graph edge weights.
--outdir
    Output directory.

Outputs
-------
joint_edges_alpha0_7_fov.npy
joint_weights_alpha0_7_fov.npy
fov_filter_statistics.json

The original node indices, edge order and edge weights
are preserved without weight renormalization.

Provenance
----------
Adapted from the original inline Python command executed
on 2026-11-25. The input shape guard targets the formal 970-feature counts.
"""

from pathlib import Path
import argparse
import json
import numpy as np
import scanpy as sc

parser = argparse.ArgumentParser()

parser.add_argument("--adata", type=Path, required=True)
parser.add_argument("--gnn", type=Path, required=True)
parser.add_argument("--edges_path", type=Path, required=True)
parser.add_argument("--weights_path", type=Path, required=True)
parser.add_argument("--outdir", type=Path, required=True)

args = parser.parse_args()

adata_path = args.adata
gnn_path = args.gnn
edge_path = args.edges_path
weight_path = args.weights_path
outdir = args.outdir

if outdir.exists():
    raise FileExistsError(outdir)

print("========== 1. Loading inputs ==========")

adata = sc.read_h5ad(adata_path, backed="r")
gnn = sc.read_h5ad(gnn_path, backed="r")

edges = np.load(edge_path)
weights = np.load(weight_path)

print("AnnData shape:", adata.shape)
print("GNN shape:", gnn.shape)
print("Original edges:", edges.shape)
print("Original weights:", weights.shape)

print("\n========== 2. Input validation ==========")

assert adata.obs_names.is_unique
assert gnn.obs_names.is_unique
assert adata.obs_names.equals(gnn.obs_names)

if adata.shape != (39092, 970):
    raise ValueError("Use the corrected formal CosMx expression input (39092 cells × 970 features).")

assert np.array_equal(
    adata.obs["gnn_cluster"].astype(str).values,
    gnn.obs["leiden"].astype(str).values
)

assert "fov" in adata.obs
assert not adata.obs["fov"].isna().any()

assert edges.ndim == 2
assert edges.shape[0] == 2
assert weights.ndim == 1
assert edges.shape[1] == len(weights)
assert np.issubdtype(edges.dtype, np.integer)

assert edges.min() >= 0
assert edges.max() < adata.n_obs
assert np.isfinite(weights).all()
assert (weights >= 0).all()

print("Cell alignment: PASS")
print("Cluster alignment: PASS")
print("Graph indices: PASS")
print("Graph weights: PASS")

print("\n========== 3. FOV statistics ==========")

fov = adata.obs["fov"].astype(str).values
print("Number of FOVs:", len(np.unique(fov)))

src = edges[0]
dst = edges[1]

same_fov = fov[src] == fov[dst]
cross_fov = ~same_fov

n_total = len(weights)
n_same = int(same_fov.sum())
n_cross = int(cross_fov.sum())

assert n_same > 0
assert n_same + n_cross == n_total

total_weight = float(
    weights.sum(dtype=np.float64)
)

cross_weight = float(
    weights[cross_fov].sum(dtype=np.float64)
)

assert total_weight > 0

print("Total edges:", n_total)
print("Same-FOV edges:", n_same)
print("Cross-FOV edges:", n_cross)

print(
    "Cross-FOV edge percentage:",
    f"{100 * n_cross / n_total:.4f}%"
)

print(
    "Cross-FOV weight percentage:",
    f"{100 * cross_weight / total_weight:.4f}%"
)

print("\n========== 4. Filtering graph ==========")

edges_fov = edges[:, same_fov]
weights_fov = weights[same_fov]

assert edges_fov.shape == (2, len(weights_fov))

assert np.all(
    fov[edges_fov[0]] == fov[edges_fov[1]]
)

assert len(weights_fov) == n_same
assert np.isfinite(weights_fov).all()

print("Filtered edges shape:", edges_fov.shape)
print("Filtered weights shape:", weights_fov.shape)

print(
    "Positive weight edges:",
    int((weights_fov > 0).sum())
)

print(
    "Zero weight edges:",
    int((weights_fov == 0).sum())
)

print("Remaining cross-FOV edges: 0")

print("\n========== 5. Saving outputs ==========")

outdir.mkdir(parents=True, exist_ok=False)

np.save(
    outdir / "joint_edges_alpha0_7_fov.npy",
    edges_fov
)

np.save(
    outdir / "joint_weights_alpha0_7_fov.npy",
    weights_fov
)

stats = {
    "alpha": 0.7,
    "n_cells": int(adata.n_obs),
    "n_clusters": int(
        adata.obs["gnn_cluster"].nunique()
    ),
    "n_fov": int(len(np.unique(fov))),
    "total_edges": n_total,
    "same_fov_edges": n_same,
    "cross_fov_edges": n_cross,
    "cross_fov_edge_fraction": n_cross / n_total,
    "cross_fov_weight_fraction": (
        cross_weight / total_weight
    ),
    "retained_edges": int(len(weights_fov)),
    "retained_positive_weight_edges": int(
        (weights_fov > 0).sum()
    ),
    "retained_zero_weight_edges": int(
        (weights_fov == 0).sum()
    ),
    "remaining_cross_fov_edges": 0,
    "weights_renormalized": False
}

with open(
    outdir / "fov_filter_statistics.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(stats, f, indent=4)

print("Saved directory:", outdir)

print(json.dumps(stats, indent=4))

adata.file.close()
gnn.file.close()

print("\nFOV GRAPH VALIDATION: PASS")
