#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Purpose: CCL21-CCR7 graph edge tracing
# Input: Raw expression, joint graph, graph views and state annotations
# Output: Edge scores, provenance, enrichment and spot activity
# Adapted from the original experimental source.
# Numerical calculations are preserved.

import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--base", required=True)
_parser.add_argument("--outdir", required=True)
_parser.add_argument("--state-dir", required=True)
_args = _parser.parse_args()

import os
import math
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import fisher_exact


# ============================================================
# Configuration
# ============================================================
BASE = _args.base

ADATA_PATH = os.path.join(
    BASE,
    "08_markers_graph_aligned",
    "V1_HLN_raw_with_gnn_cluster.h5ad"
)

JOINT_EDGE_PATH = os.path.join(
    BASE,
    "07_joint_gnn",
    "graphs",
    "joint_edges_alpha0_7.npy"
)

JOINT_WEIGHT_PATH = os.path.join(
    BASE,
    "07_joint_gnn",
    "graphs",
    "joint_weights_alpha0_7.npy"
)

SPATIAL_EDGE_PATH = os.path.join(
    BASE,
    "06_graphs",
    "spatial_k8_edges.npy"
)

EXPR_EDGE_PATH = os.path.join(
    BASE,
    "06_graphs",
    "expr_k8_edges.npy"
)

ANNOTATION_PATH = os.path.join(_args.state_dir, "cluster_coarse_annotation.csv")

CORE_PATH = os.path.join(_args.state_dir, "core_communication_top10_annotated.csv")

OUTDIR = _args.outdir

os.makedirs(OUTDIR, exist_ok=True)

LIGAND = "CCL21"
RECEPTOR = "CCR7"

TARGET_SUM = 1e4
WEIGHT_EPS = 1e-12

TOP_EDGE_EXPORT = 1000



# ============================================================
# Helpers
# ============================================================
def to_1d(x):
    if sparse.issparse(x):
        return np.asarray(x.toarray()).ravel()
    return np.asarray(x).ravel()


def directed_edge_set(path):
    e = np.load(path).astype(np.int64)

    if e.shape[0] != 2:
        raise ValueError(f"Invalid edge shape for {path}: {e.shape}")

    return set(
        zip(
            e[0].astype(int).tolist(),
            e[1].astype(int).tolist()
        )
    )


# ============================================================
# 1. Load graph-aligned raw AnnData
# ============================================================
adata = sc.read_h5ad(ADATA_PATH)

print("AnnData shape:", adata.shape)

if "gnn_cluster" not in adata.obs:
    raise ValueError("obs['gnn_cluster'] not found.")

if "spatial" not in adata.obsm:
    raise ValueError("obsm['spatial'] not found.")

genes = adata.var_names.astype(str).tolist()
gene_to_idx = {g: i for i, g in enumerate(genes)}

for g in [LIGAND, RECEPTOR]:
    if g not in gene_to_idx:
        raise ValueError(f"{g} not found in adata.var_names.")

clusters = adata.obs["gnn_cluster"].astype(str).values
coords = np.asarray(adata.obsm["spatial"])[:, :2].astype(float)

n_spots = adata.n_obs


# ============================================================
# 2. Load coarse-state annotation
# ============================================================
annotation = pd.read_csv(ANNOTATION_PATH)
annotation["gnn_cluster"] = annotation["gnn_cluster"].astype(str)

cluster_to_state = dict(
    zip(
        annotation["gnn_cluster"],
        annotation["coarse_state"]
    )
)

states = np.array(
    [cluster_to_state.get(c, "Unmapped") for c in clusters],
    dtype=object
)


# ============================================================
# 3. Exact CCC expression preprocessing for CCL21 and CCR7
#
# Instead of densifying all 36k genes:
# raw gene count -> library-size normalization -> log1p
# This is mathematically identical for these two genes.
# ============================================================
X = adata.X

if sparse.issparse(X):
    library_size = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
else:
    library_size = np.asarray(X).sum(axis=1).astype(np.float64)

library_size = np.maximum(library_size, 1.0)
scale = TARGET_SUM / library_size

lig_raw = to_1d(X[:, gene_to_idx[LIGAND]]).astype(np.float64)
rec_raw = to_1d(X[:, gene_to_idx[RECEPTOR]]).astype(np.float64)

lig_expr = np.log1p(lig_raw * scale)
rec_expr = np.log1p(rec_raw * scale)

print(
    f"{LIGAND}: positive spots = "
    f"{int((lig_expr > 0).sum())}/{n_spots}"
)

print(
    f"{RECEPTOR}: positive spots = "
    f"{int((rec_expr > 0).sum())}/{n_spots}"
)


# ============================================================
# 4. Load effective joint graph
# ============================================================
joint_edges = np.load(JOINT_EDGE_PATH).astype(np.int64)
joint_weights = np.load(JOINT_WEIGHT_PATH).astype(np.float64)

if joint_edges.shape[0] != 2:
    raise ValueError(
        f"Invalid joint edge shape: {joint_edges.shape}"
    )

if joint_edges.shape[1] != len(joint_weights):
    raise ValueError("Joint edge/weight mismatch.")

original_edges = joint_edges.shape[1]

keep = joint_weights > WEIGHT_EPS

joint_edges = joint_edges[:, keep]
joint_weights = joint_weights[keep]

src = joint_edges[0]
dst = joint_edges[1]

print("Original joint edges:", original_edges)
print("Effective joint edges:", joint_edges.shape[1])

if src.max() >= n_spots or dst.max() >= n_spots:
    raise ValueError(
        "Joint graph node index exceeds AnnData n_obs."
    )


# ============================================================
# 5. Determine edge provenance
# ============================================================
spatial_set = directed_edge_set(SPATIAL_EDGE_PATH)
expr_set = directed_edge_set(EXPR_EDGE_PATH)

provenance = []

for i, j in zip(src, dst):
    key = (int(i), int(j))

    in_s = key in spatial_set
    in_e = key in expr_set

    if in_s and in_e:
        provenance.append("shared")
    elif in_s:
        provenance.append("spatial_only")
    elif in_e:
        provenance.append("expr_only")
    else:
        provenance.append("unknown")

provenance = np.asarray(provenance, dtype=object)

print("\nEdge provenance counts:")
print(pd.Series(provenance).value_counts().to_string())


# ============================================================
# 6. Compute exact edge-level CCL21 -> CCR7 score
#
# score_e = w_ij * expr_i(CCL21) * expr_j(CCR7)
# ============================================================
edge_score = (
    joint_weights *
    lig_expr[src] *
    rec_expr[dst]
)

spatial_distance = np.sqrt(
    np.sum(
        (coords[src] - coords[dst]) ** 2,
        axis=1
    )
)

edge_df = pd.DataFrame({
    "src_node": src.astype(int),
    "dst_node": dst.astype(int),

    "src_spot": adata.obs_names[src].astype(str),
    "dst_spot": adata.obs_names[dst].astype(str),

    "cluster_i": clusters[src],
    "cluster_j": clusters[dst],

    "sender_state": states[src],
    "receiver_state": states[dst],

    "edge_provenance": provenance,

    "joint_weight": joint_weights,

    "ligand_expr": lig_expr[src],
    "receptor_expr": rec_expr[dst],

    "lr_score": edge_score,

    "spatial_distance": spatial_distance,

    "src_x": coords[src, 0],
    "src_y": coords[src, 1],
    "dst_x": coords[dst, 0],
    "dst_y": coords[dst, 1],
})

edge_df["positive_lr_edge"] = edge_df["lr_score"] > 0

positive = (
    edge_df[edge_df["positive_lr_edge"]]
    .copy()
    .sort_values("lr_score", ascending=False)
    .reset_index(drop=True)
)

positive["lr_edge_rank"] = np.arange(
    1,
    len(positive) + 1
)

print("\nPositive CCL21-CCR7 edges:", len(positive))
print(
    "Positive edge fraction:",
    len(positive) / len(edge_df)
)

print(
    "Total CCL21-CCR7 edge score:",
    positive["lr_score"].sum()
)


# ============================================================
# 7. Save positive edges + top edges
# ============================================================
positive.to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_positive_edges.csv"
    ),
    index=False
)

positive.head(TOP_EDGE_EXPORT).to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_top1000_edges.csv"
    ),
    index=False
)


# ============================================================
# 8. Cluster-pair level CCL21-CCR7 contribution
# ============================================================
pair_all = (
    edge_df.groupby(["cluster_i", "cluster_j"])
    .agg(
        n_graph_edges=("lr_score", "size"),
        n_positive_lr_edges=("positive_lr_edge", "sum"),
        lr_score_sum=("lr_score", "sum"),
        lr_score_mean_all_edges=("lr_score", "mean"),
        lr_score_max=("lr_score", "max"),
        mean_spatial_distance=("spatial_distance", "mean"),
    )
    .reset_index()
)

pair_pos = (
    positive.groupby(["cluster_i", "cluster_j"])
    .agg(
        lr_score_mean_positive=("lr_score", "mean"),
        median_positive_score=("lr_score", "median"),
    )
    .reset_index()
)

pair_summary = pair_all.merge(
    pair_pos,
    on=["cluster_i", "cluster_j"],
    how="left"
)

pair_summary["positive_edge_fraction"] = (
    pair_summary["n_positive_lr_edges"] /
    pair_summary["n_graph_edges"]
)

pair_summary["sender_state"] = (
    pair_summary["cluster_i"].map(cluster_to_state)
)

pair_summary["receiver_state"] = (
    pair_summary["cluster_j"].map(cluster_to_state)
)

pair_summary = pair_summary.sort_values(
    ["lr_score_sum", "lr_score_mean_all_edges"],
    ascending=[False, False]
)

pair_summary.to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_cluster_pair_summary.csv"
    ),
    index=False
)


# ============================================================
# 9. State-pair level CCL21-CCR7 contribution
# ============================================================
state_summary = (
    edge_df.groupby(
        ["sender_state", "receiver_state"]
    )
    .agg(
        n_graph_edges=("lr_score", "size"),
        n_positive_lr_edges=("positive_lr_edge", "sum"),
        lr_score_sum=("lr_score", "sum"),
        lr_score_mean=("lr_score", "mean"),
        lr_score_max=("lr_score", "max"),
    )
    .reset_index()
)

state_summary["positive_edge_fraction"] = (
    state_summary["n_positive_lr_edges"] /
    state_summary["n_graph_edges"]
)

state_summary = state_summary.sort_values(
    "lr_score_sum",
    ascending=False
)

state_summary.to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_state_pair_summary.csv"
    ),
    index=False
)


# ============================================================
# 10. Edge provenance summary
# ============================================================
prov_all = (
    edge_df.groupby("edge_provenance")
    .agg(
        n_edges=("lr_score", "size"),
        n_positive_edges=("positive_lr_edge", "sum"),
        lr_score_sum=("lr_score", "sum"),
        lr_score_mean_all=("lr_score", "mean"),
        median_spatial_distance=("spatial_distance", "median"),
    )
    .reset_index()
)

prov_pos = (
    positive.groupby("edge_provenance")
    .agg(
        mean_positive_score=("lr_score", "mean"),
        median_positive_score=("lr_score", "median"),
        median_positive_distance=("spatial_distance", "median"),
    )
    .reset_index()
)

prov_summary = prov_all.merge(
    prov_pos,
    on="edge_provenance",
    how="left"
)

prov_summary["positive_edge_fraction"] = (
    prov_summary["n_positive_edges"] /
    prov_summary["n_edges"]
)

total_score = edge_df["lr_score"].sum()

prov_summary["fraction_total_lr_score"] = (
    prov_summary["lr_score_sum"] /
    max(total_score, 1e-12)
)

prov_summary = prov_summary.sort_values(
    "lr_score_sum",
    ascending=False
)

prov_summary.to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_edge_provenance_summary.csv"
    ),
    index=False
)


# ============================================================
# 11. Are high-scoring LR edges enriched for a graph source?
# ============================================================
enrichment_rows = []

if len(positive) > 0:
    all_sources = [
        "shared",
        "spatial_only",
        "expr_only"
    ]

    for frac in [0.01, 0.05, 0.10]:
        n_top = max(
            1,
            int(math.ceil(len(positive) * frac))
        )

        top = positive.head(n_top)
        rest = positive.iloc[n_top:]

        for source in all_sources:
            a = int(
                (top["edge_provenance"] == source).sum()
            )
            b = int(len(top) - a)

            c = int(
                (rest["edge_provenance"] == source).sum()
            )
            d = int(len(rest) - c)

            if (a + b > 0) and (c + d > 0):
                odds_ratio, fisher_p = fisher_exact(
                    [[a, b], [c, d]],
                    alternative="two-sided"
                )
            else:
                odds_ratio = np.nan
                fisher_p = np.nan

            top_fraction = (
                a / len(top)
                if len(top) > 0
                else np.nan
            )

            background_fraction = (
                c / len(rest)
                if len(rest) > 0
                else np.nan
            )

            enrichment_rows.append({
                "top_fraction_threshold": frac,
                "n_top_edges": n_top,
                "edge_provenance": source,
                "top_count": a,
                "rest_count": c,
                "top_fraction": top_fraction,
                "rest_fraction": background_fraction,
                "fold_enrichment": (
                    top_fraction /
                    background_fraction
                    if background_fraction > 0
                    else np.nan
                ),
                "fisher_odds_ratio": odds_ratio,
                "fisher_p": fisher_p,
            })

enrichment_df = pd.DataFrame(enrichment_rows)

enrichment_df.to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_top_edge_provenance_enrichment.csv"
    ),
    index=False
)


# ============================================================
# 12. Core-pair versus non-core contribution
# ============================================================
core = pd.read_csv(CORE_PATH)

core["cluster_i"] = core["cluster_i"].astype(str)
core["cluster_j"] = core["cluster_j"].astype(str)

core_keys = set(
    zip(
        core["cluster_i"],
        core["cluster_j"]
    )
)

edge_df["is_core_pair"] = [
    (str(i), str(j)) in core_keys
    for i, j in zip(
        edge_df["cluster_i"],
        edge_df["cluster_j"]
    )
]

core_summary = (
    edge_df.groupby("is_core_pair")
    .agg(
        n_edges=("lr_score", "size"),
        n_positive_lr_edges=("positive_lr_edge", "sum"),
        lr_score_sum=("lr_score", "sum"),
        lr_score_mean=("lr_score", "mean"),
        lr_score_max=("lr_score", "max"),
    )
    .reset_index()
)

core_summary["fraction_total_lr_score"] = (
    core_summary["lr_score_sum"] /
    max(total_score, 1e-12)
)

core_summary.to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_core_vs_noncore_summary.csv"
    ),
    index=False
)


# ============================================================
# 13. Spot-level outgoing / incoming CCL21-CCR7 activity
# ============================================================
outgoing_sum = np.zeros(n_spots, dtype=np.float64)
incoming_sum = np.zeros(n_spots, dtype=np.float64)

outgoing_n = np.zeros(n_spots, dtype=np.int64)
incoming_n = np.zeros(n_spots, dtype=np.int64)

np.add.at(
    outgoing_sum,
    src,
    edge_score
)

np.add.at(
    incoming_sum,
    dst,
    edge_score
)

positive_mask = edge_score > 0

np.add.at(
    outgoing_n,
    src[positive_mask],
    1
)

np.add.at(
    incoming_n,
    dst[positive_mask],
    1
)

spot_activity = pd.DataFrame({
    "spot": adata.obs_names.astype(str),
    "gnn_cluster": clusters,
    "coarse_state": states,
    "x": coords[:, 0],
    "y": coords[:, 1],

    "CCL21_expr": lig_expr,
    "CCR7_expr": rec_expr,

    "outgoing_CCL21_CCR7_score": outgoing_sum,
    "incoming_CCL21_CCR7_score": incoming_sum,

    "outgoing_positive_edges": outgoing_n,
    "incoming_positive_edges": incoming_n,
})

spot_activity.to_csv(
    os.path.join(
        OUTDIR,
        "ccl21_ccr7_spot_activity.csv"
    ),
    index=False
)


# ============================================================
# 14. Exploratory spatial figures
# ============================================================

# ---- ligand expression ----
