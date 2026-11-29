#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Purpose: State annotation and graph neighborhood enrichment
# Input: Graph-aligned AnnData, joint graph and CCC tables
# Output: Coarse states, permutation statistics and core CCC results
# Adapted from the original experimental source.
# Numerical calculations are preserved.

import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--base", required=True)
_parser.add_argument("--outdir", required=True)
_args = _parser.parse_args()

import os
import numpy as np
import pandas as pd
import scanpy as sc

BASE = _args.base

ADATA_PATH = os.path.join(
    BASE,
    "08_markers_graph_aligned",
    "V1_HLN_raw_with_gnn_cluster.h5ad"
)

EDGE_PATH = os.path.join(
    BASE,
    "07_joint_gnn",
    "graphs",
    "joint_edges_alpha0_7.npy"
)

WEIGHT_PATH = os.path.join(
    BASE,
    "07_joint_gnn",
    "graphs",
    "joint_weights_alpha0_7.npy"
)

PAIR_PATH = os.path.join(
    BASE,
    "09_ccc_graph_aligned",
    "cluster_lr_graph_pairs.csv"
)

TOPLR_PATH = os.path.join(
    BASE,
    "09_ccc_graph_aligned",
    "cluster_lr_graph_top_lr_by_pair.csv"
)

OUTDIR = _args.outdir

os.makedirs(OUTDIR, exist_ok=True)

MIN_EDGES = 50
CORE_TOP_N = 10
N_PERM = 1000
SEED = 0
WEIGHT_EPS = 1e-12


# ============================================================
# 1. Conservative coarse annotation
# ============================================================
cluster_to_state = {
    "0": "Endothelial_stromal_like",
    "1": "B_cell_enriched",
    "2": "Plasma_stromal_mixed",
    "3": "Plasma_cell_enriched",
    "4": "T_cell_enriched",
    "5": "B_cell_enriched",
    "6": "FDC_follicular_stromal_like",
    "7": "Cycling_like",
    "8": "Mesenchymal_stromal_like",
    "9": "Unresolved_metabolic",
    "10": "Myeloid_like",
    "11": "IFN_responsive",
}

adata = sc.read_h5ad(ADATA_PATH)

if "gnn_cluster" not in adata.obs:
    raise ValueError("obs['gnn_cluster'] not found.")

clusters = adata.obs["gnn_cluster"].astype(str).values

missing_clusters = sorted(
    set(clusters) - set(cluster_to_state.keys()),
    key=lambda x: int(x)
)
if missing_clusters:
    raise ValueError(
        f"Missing coarse annotation for clusters: {missing_clusters}"
    )

states = np.array(
    [cluster_to_state[x] for x in clusters],
    dtype=object
)

adata.obs["coarse_state"] = pd.Categorical(states)

coords = np.asarray(adata.obsm["spatial"])[:, :2]

spot_df = pd.DataFrame({
    "spot": adata.obs_names.astype(str),
    "gnn_cluster": clusters,
    "coarse_state": states,
    "x": coords[:, 0],
    "y": coords[:, 1],
})

spot_df.to_csv(
    os.path.join(OUTDIR, "spot_coarse_annotation.csv"),
    index=False
)

annotation_df = pd.DataFrame([
    {"gnn_cluster": k, "coarse_state": v}
    for k, v in cluster_to_state.items()
]).sort_values(
    "gnn_cluster",
    key=lambda s: s.astype(int)
)

annotation_df.to_csv(
    os.path.join(OUTDIR, "cluster_coarse_annotation.csv"),
    index=False
)


# ============================================================
# 2. Load effective joint graph
# ============================================================
edges = np.load(EDGE_PATH).astype(np.int64)
weights = np.load(WEIGHT_PATH).astype(np.float64)

if edges.shape[0] != 2:
    raise ValueError(f"Invalid edges shape: {edges.shape}")

if edges.shape[1] != len(weights):
    raise ValueError("Edge/weight length mismatch.")

keep = weights > WEIGHT_EPS
edges = edges[:, keep]
weights = weights[keep]

src = edges[0]
dst = edges[1]

if src.max() >= adata.n_obs or dst.max() >= adata.n_obs:
    raise ValueError("Graph node index exceeds AnnData n_obs.")

print("Effective graph edges:", edges.shape[1])


# ============================================================
# 3. State-level graph neighborhood counts
# ============================================================
state_names = sorted(np.unique(states))
state_to_idx = {x: i for i, x in enumerate(state_names)}

S = len(state_names)

observed_count = np.zeros((S, S), dtype=np.int64)
observed_weight = np.zeros((S, S), dtype=np.float64)

for e in range(edges.shape[1]):
    a = state_to_idx[states[src[e]]]
    b = state_to_idx[states[dst[e]]]

    observed_count[a, b] += 1
    observed_weight[a, b] += weights[e]

count_df = pd.DataFrame(
    observed_count,
    index=state_names,
    columns=state_names,
)

weight_df = pd.DataFrame(
    observed_weight,
    index=state_names,
    columns=state_names,
)

count_df.to_csv(
    os.path.join(OUTDIR, "state_edge_count_observed.csv")
)

weight_df.to_csv(
    os.path.join(OUTDIR, "state_edge_weight_observed.csv")
)


# ============================================================
# 4. Permutation enrichment
#    Keep graph fixed, shuffle coarse state labels over spots.
# ============================================================
rng = np.random.default_rng(SEED)

perm_sum = np.zeros((S, S), dtype=np.float64)
perm_sq_sum = np.zeros((S, S), dtype=np.float64)
perm_ge = np.zeros((S, S), dtype=np.int64)

for p in range(N_PERM):
    shuffled = rng.permutation(states)

    mat = np.zeros((S, S), dtype=np.int64)

    for e in range(edges.shape[1]):
        a = state_to_idx[shuffled[src[e]]]
        b = state_to_idx[shuffled[dst[e]]]
        mat[a, b] += 1

    perm_sum += mat
    perm_sq_sum += mat.astype(np.float64) ** 2
    perm_ge += (mat >= observed_count)

    if (p + 1) % 100 == 0:
        print(f"Permutation {p + 1}/{N_PERM}")


perm_mean = perm_sum / N_PERM

perm_var = (
    perm_sq_sum / N_PERM
    - perm_mean ** 2
)

perm_var = np.maximum(perm_var, 0.0)
perm_sd = np.sqrt(perm_var)

with np.errstate(divide="ignore", invalid="ignore"):
    z = (observed_count - perm_mean) / perm_sd

z[~np.isfinite(z)] = 0.0

empirical_p = (perm_ge + 1.0) / (N_PERM + 1.0)

z_df = pd.DataFrame(
    z,
    index=state_names,
    columns=state_names,
)

p_df = pd.DataFrame(
    empirical_p,
    index=state_names,
    columns=state_names,
)

z_df.to_csv(
    os.path.join(OUTDIR, "state_edge_enrichment_zscore.csv")
)

p_df.to_csv(
    os.path.join(OUTDIR, "state_edge_enrichment_empirical_p.csv")
)


# long-format enrichment table
rows = []

for i, si in enumerate(state_names):
    for j, sj in enumerate(state_names):
        rows.append({
            "state_i": si,
            "state_j": sj,
            "observed_edges": int(observed_count[i, j]),
            "expected_edges": float(perm_mean[i, j]),
            "enrichment_ratio": float(
                observed_count[i, j] /
                max(perm_mean[i, j], 1e-12)
            ),
            "z_score": float(z[i, j]),
            "empirical_p": float(empirical_p[i, j]),
        })

enrich_df = pd.DataFrame(rows)

enrich_df = enrich_df.sort_values(
    ["z_score", "observed_edges"],
    ascending=[False, False]
)

enrich_df.to_csv(
    os.path.join(OUTDIR, "state_neighborhood_enrichment_long.csv"),
    index=False
)


# ============================================================
# 5. Core communication skeleton
# ============================================================
pairs = pd.read_csv(PAIR_PATH)

pairs["cluster_i"] = pairs["cluster_i"].astype(str)
pairs["cluster_j"] = pairs["cluster_j"].astype(str)

reliable = (
    pairs[pairs["n_edges"] >= MIN_EDGES]
    .copy()
    .sort_values(
        ["mean_score", "n_edges"],
        ascending=[False, False]
    )
    .reset_index(drop=True)
)

core = reliable.head(CORE_TOP_N).copy()
core["core_rank"] = np.arange(1, len(core) + 1)

core["sender_state"] = core["cluster_i"].map(cluster_to_state)
core["receiver_state"] = core["cluster_j"].map(cluster_to_state)

core.to_csv(
    os.path.join(OUTDIR, "core_communication_top10_annotated.csv"),
    index=False
)


# ============================================================
# 6. Attach Top1 / Top3 LR to each core pair
# ============================================================
toplr = pd.read_csv(TOPLR_PATH)
toplr["cluster_i"] = toplr["cluster_i"].astype(str)
toplr["cluster_j"] = toplr["cluster_j"].astype(str)

core_lr_rows = []

for _, row in core.iterrows():
    ci = row["cluster_i"]
    cj = row["cluster_j"]

    sub = toplr[
        (toplr["cluster_i"] == ci) &
        (toplr["cluster_j"] == cj)
    ].sort_values("rank")

    for _, lr in sub.head(3).iterrows():
        core_lr_rows.append({
            "core_rank": int(row["core_rank"]),
            "cluster_i": ci,
            "cluster_j": cj,
            "sender_state": row["sender_state"],
            "receiver_state": row["receiver_state"],
            "n_edges": int(row["n_edges"]),
            "mean_score": float(row["mean_score"]),
            "lr_rank": int(lr["rank"]),
            "ligand": lr["ligand"],
            "receptor": lr["receptor"],
            "lr_score_sum": float(lr["lr_score_sum"]),
            "lr_score_frac_in_pair": float(
                lr["lr_score_frac_in_pair"]
            ),
        })

core_lr_df = pd.DataFrame(core_lr_rows)

core_lr_df.to_csv(
    os.path.join(OUTDIR, "core_communication_top3_lr.csv"),
    index=False
)


# ============================================================
# 7. State-level core skeleton summary
# ============================================================
state_core = (
    core.groupby(["sender_state", "receiver_state"])
    .agg(
        n_core_pairs=("core_rank", "count"),
        total_edges=("n_edges", "sum"),
        mean_score=("mean_score", "mean"),
        max_score=("mean_score", "max"),
    )
    .reset_index()
    .sort_values(
        ["n_core_pairs", "mean_score"],
        ascending=[False, False]
    )
)

state_core.to_csv(
    os.path.join(OUTDIR, "core_state_to_state_summary.csv"),
    index=False
)


# ============================================================
# Terminal summary
# ============================================================
print("\n==============================================")
print("State annotation")
print("==============================================")
print(annotation_df.to_string(index=False))

print("\n==============================================")
print("Top enriched state-state graph neighborhoods")
print("==============================================")
print(
    enrich_df[
        [
            "state_i",
            "state_j",
            "observed_edges",
            "expected_edges",
            "enrichment_ratio",
            "z_score",
            "empirical_p",
        ]
    ].head(20).to_string(index=False)
)

print("\n==============================================")
print("Core communication skeleton")
print("==============================================")
print(
    core[
        [
            "core_rank",
            "cluster_i",
            "cluster_j",
            "sender_state",
            "receiver_state",
            "n_edges",
            "mean_score",
        ]
    ].to_string(index=False)
)

print("\n==============================================")
print("Top 3 LR for each core communication")
print("==============================================")
print(
    core_lr_df[
        [
            "core_rank",
            "cluster_i",
            "cluster_j",
            "lr_rank",
            "ligand",
            "receptor",
            "lr_score_frac_in_pair",
        ]
    ].to_string(index=False)
)

print("\nSaved to:")
print(OUTDIR)
