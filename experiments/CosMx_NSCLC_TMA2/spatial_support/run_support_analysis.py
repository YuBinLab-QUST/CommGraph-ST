#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ============================================================
# Purpose
# Analyze joint graph support, physical adjacency support,
# and the contributions of core LR pairs for the corrected CosMx NSCLC TMA2 dataset.
#
# Inputs
# 1. Corrected Geneformer AnnData
# 2. Raw expression and GNN cluster labels aligned to graph nodes
# 3. Within-FOV joint graph at alpha=0.7
# 4. Physical spatial graph with k=8
# 5. Formal CommGraph-ST communication results
# 6. Cell-to-FOV mapping and validation reports for stages 15 and 16
#
# Outputs
# 1. Joint graph support statistics and correlation coefficients
# 2. Physical adjacency support statistics and correlation coefficients
# 3. Top-10 and top-20 communication directions
# 4. Core communication LR contributions for Table S4
# 5. Full quality validation report
#
# Manuscript reference:
# Fig. 10d、Supplementary Fig. S5b、Table S4
#
# Use existing model and CCC inference outputs.
# Read upstream experimental data without modifying it.
# ============================================================

from pathlib import Path
import hashlib
import json

import anndata as ad
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr


# ============================================================
# 1. Configure paths.
# ============================================================

import argparse

_cli_parser = argparse.ArgumentParser()
_cli_parser.add_argument("--root", required=True)
_cli_parser.add_argument("--base", required=True)
_cli_parser.add_argument("--outdir", required=True)
_cli_args = _cli_parser.parse_args()

ROOT = Path(_cli_args.root).resolve()

BASE = Path(_cli_args.base).resolve()

OUT = Path(_cli_args.outdir).resolve()

OUT.mkdir(parents=True, exist_ok=True)

COMM = BASE / "09_commgraphst_ccc_fov_970"

GRAPH_ADATA = (
    BASE / "05_geneformer_anndata"
    / "CosMx_NSCLC_TMA2_geneformer_corrected.h5ad"
)

RAW_ADATA = (
    BASE / "08_marker_analysis_970"
    / "CosMx_NSCLC_TMA2_graph_aligned_raw_with_gnn_cluster.h5ad"
)

FOV_FILE = (
    BASE / "10_spatalk/native_probe"
    / "cell_fov.csv"
)

SPATIAL_EDGE_FILE = (
    BASE / "06_graphs_k8"
    / "spatial_k8_edges.npy"
)

PAIR_FILE = COMM / "cluster_lr_graph_pairs.csv"

LR_FILE = COMM / "cluster_lr_graph_all_lr.csv"

N_CELLS = 39092

N_CLUSTERS = 8

WEIGHT_EPS = 1e-12


# Locate the formal FOV joint graph automatically to avoid using an obsolete graph.

def find_unique(filename):

    paths = sorted(BASE.rglob(filename))

    assert len(paths) == 1, (
        f"Expected one file: {filename}; "
        f"found {paths}"
    )

    return paths[0]


JOINT_EDGE_FILE = find_unique(
    "joint_edges_alpha0_7_fov.npy"
)

JOINT_WEIGHT_FILE = find_unique(
    "joint_weights_alpha0_7_fov.npy"
)

assert (
    JOINT_EDGE_FILE.parent
    == JOINT_WEIGHT_FILE.parent
)

print("Joint edges:", JOINT_EDGE_FILE)

print("Joint weights:", JOINT_WEIGHT_FILE)


# Check that the preceding two stages completed.

for file in [
    BASE / "15_ccc_comparison_fov/comparison_qc.json",
    BASE / "16_lr_comparison_fov/lr_comparison_qc.json"
]:

    assert json.loads(
        file.read_text()
    )["PASS"], file


# ============================================================
# 2. Independently verify alignment between graph nodes and the expression matrix.
# ============================================================

graph_adata = ad.read_h5ad(
    GRAPH_ADATA,
    backed="r"
)

raw_adata = ad.read_h5ad(
    RAW_ADATA,
    backed="r"
)

assert graph_adata.n_obs == N_CELLS

assert raw_adata.shape == (N_CELLS, 970)

assert graph_adata.obs_names.is_unique

assert raw_adata.obs_names.is_unique

assert graph_adata.obs_names.equals(
    raw_adata.obs_names
), "Graph node order does not match expression rows"

cell_ids = raw_adata.obs_names.astype(str)

clusters = (
    raw_adata.obs["gnn_cluster"]
    .astype(str)
    .astype(int)
    .to_numpy()
)

assert set(clusters) == set(range(N_CLUSTERS))

assert np.array_equal(
    np.asarray(graph_adata.obsm["spatial"]),
    np.asarray(raw_adata.obsm["spatial"])
), "Spatial coordinates do not match"

graph_adata.file.close()

raw_adata.file.close()


# Verify the FOV mapping.

meta = pd.read_csv(
    FOV_FILE,
    dtype=str
)

assert len(meta) == N_CELLS

assert not meta["cell"].duplicated().any()

assert set(meta["cell"]) == set(cell_ids)

meta = (
    meta.set_index("cell")
    .loc[cell_ids]
)

assert meta["fov"].notna().all()

fovs = meta["fov"].to_numpy()

assert len(np.unique(fovs)) == 38

assert np.array_equal(
    meta["cluster"].astype(int).to_numpy(),
    clusters
)

print("\nNODE ALIGNMENT: PASS")

print("Cells:", len(cell_ids))

print("FOVs:", len(np.unique(fovs)))

print("Clusters:", len(np.unique(clusters)))


# ============================================================
# 3. Load and validate the graph edges.
# ============================================================

def load_edges(path):

    edges = np.load(path)

    assert edges.ndim == 2

    assert edges.shape[0] == 2

    assert np.issubdtype(
        edges.dtype,
        np.integer
    )

    edges = edges.astype(np.int64)

    assert edges.min() >= 0

    assert edges.max() < N_CELLS

    return edges


def count_cluster_edges(edges):

    codes = (
        clusters[edges[0]] * N_CLUSTERS
        + clusters[edges[1]]
    )

    return np.bincount(
        codes,
        minlength=N_CLUSTERS ** 2
    ).reshape(
        N_CLUSTERS,
        N_CLUSTERS
    )


joint_edges = load_edges(
    JOINT_EDGE_FILE
)

joint_weights = np.load(
    JOINT_WEIGHT_FILE
).astype(np.float32)

assert joint_weights.ndim == 1

assert (
    joint_edges.shape[1]
    == len(joint_weights)
)

assert np.isfinite(joint_weights).all()

assert (joint_weights >= 0).all()

assert (
    fovs[joint_edges[0]]
    == fovs[joint_edges[1]]
).all(), "Joint graph contains cross-FOV edges"

# Apply the edge weight filter from the formal CommGraph-ST run.

joint_valid = joint_edges[
    :,
    joint_weights > WEIGHT_EPS
]

joint_counts = count_cluster_edges(
    joint_valid
)

assert joint_edges.shape[1] == 468417

assert joint_valid.shape[1] == 468415

print("\nJOINT GRAPH VALIDATION: PASS")

print(
    "Joint edges:",
    joint_edges.shape[1]
)

print(
    "Valid joint edges:",
    joint_valid.shape[1]
)


# ============================================================
# 4. Independently count physical adjacency support.
#
# Use within-FOV adjacency edges from the existing k=8 spatial graph.
# Count only existing physical adjacency edges.
# Count each directed spatial edge once.
# ============================================================

spatial_edges = load_edges(
    SPATIAL_EDGE_FILE
)

same_fov = (
    fovs[spatial_edges[0]]
    == fovs[spatial_edges[1]]
)

not_self_cell = (
    spatial_edges[0]
    != spatial_edges[1]
)

spatial_within = spatial_edges[
    :,
    same_fov & not_self_cell
]

spatial_codes = (
    spatial_within[0] * N_CELLS
    + spatial_within[1]
)

spatial_unique = np.unique(
    spatial_codes
)

physical_edges = np.vstack([
    spatial_unique // N_CELLS,
    spatial_unique % N_CELLS
])

physical_counts = count_cluster_edges(
    physical_edges
)

print("\nPHYSICAL GRAPH VALIDATION: PASS")

print(
    "Original spatial edges:",
    spatial_edges.shape[1]
)

print(
    "Cross-FOV spatial edges:",
    int((~same_fov).sum())
)

print(
    "Within-FOV spatial edge records:",
    spatial_within.shape[1]
)

print(
    "Unique directed physical edges:",
    physical_edges.shape[1]
)


# ============================================================
# 5. Verify CommGraph-ST communication scores and supporting edges.
# ============================================================

pairs = pd.read_csv(
    PAIR_FILE
).rename(columns={
    "cluster_i": "sender_cluster",
    "cluster_j": "receiver_cluster"
})

PAIR_KEY = [
    "sender_cluster",
    "receiver_cluster"
]

assert len(pairs) == 64

assert not pairs.duplicated(
    PAIR_KEY
).any()

assert np.isfinite(
    pairs["mean_score"]
).all()

assert (
    pairs["mean_score"] >= 0
).all()

expected_pairs = {
    (i, j)
    for i in range(N_CLUSTERS)
    for j in range(N_CLUSTERS)
}

assert set(
    pairs[PAIR_KEY].itertuples(
        index=False,
        name=None
    )
) == expected_pairs

i = pairs["sender_cluster"].to_numpy(
    dtype=int
)

j = pairs["receiver_cluster"].to_numpy(
    dtype=int
)

pairs["recomputed_joint_edges"] = (
    joint_counts[i, j]
)

assert np.array_equal(
    pairs["n_edges"].to_numpy(),
    pairs["recomputed_joint_edges"].to_numpy()
), "Independent joint edge counts do not match CCC"

assert pairs["n_edges"].sum() == 468415

pairs["n_physical_edges"] = (
    physical_counts[i, j]
)

print("\nCCC EDGE COUNT CONSISTENCY: PASS")

print(
    "Total verified CCC edges:",
    pairs["n_edges"].sum()
)


# ============================================================
# 6. Save the full support table, including self-communication.
# ============================================================

full = pairs.copy()

full["edge_fraction"] = (
    full["n_edges"]
    / full["n_edges"].sum()
)

full.to_csv(
    OUT / "communication_support_all64.csv",
    index=False
)


# ============================================================
# 7. Restrict the formal analysis to the 56 non-self directions.
# ============================================================

support = pairs.loc[
    pairs["sender_cluster"]
    != pairs["receiver_cluster"]
].copy()

assert len(support) == 56

assert (support["n_edges"] > 0).all()

support["edge_fraction"] = (
    support["n_edges"]
    / support["n_edges"].sum()
)

support["physical_edge_fraction"] = (
    support["n_physical_edges"]
    / support["n_physical_edges"].sum()
)

support = support.sort_values(
    [
        "mean_score",
        "n_edges",
        "sender_cluster",
        "receiver_cluster"
    ],
    ascending=[
        False,
        False,
        True,
        True
    ]
).reset_index(drop=True)

support.insert(
    0,
    "rank",
    np.arange(1, 57)
)

support.to_csv(
    OUT / "communication_support_summary.csv",
    index=False
)

support.head(20).to_csv(
    OUT / "top20_supported_communication_pairs.csv",
    index=False
)

support.head(10).to_csv(
    OUT / "top10_supported_communication_pairs.csv",
    index=False
)


# ============================================================
# 8. Correlate joint graph support with physical adjacency support.
#
# Calculate Pearson and Spearman correlations from the raw edge counts,
# following the original experimental procedure.
# ============================================================

def calculate_corr(df, edge_col, metric, scope):

    x = df[edge_col].to_numpy(
        dtype=float
    )

    y = df["mean_score"].to_numpy(
        dtype=float
    )

    assert len(x) == len(y)

    assert np.unique(x).size > 1

    assert np.unique(y).size > 1

    r = float(
        pearsonr(x, y)[0]
    )

    rho = float(
        spearmanr(x, y)[0]
    )

    assert np.isfinite(r)

    assert np.isfinite(rho)

    return {
        "metric": metric,
        "scope": scope,
        "n_pairs": len(df),
        "pearson": r,
        "spearman": rho
    }


joint_corr = calculate_corr(
    support,
    "n_edges",
    "score_vs_n_edges",
    "nonself"
)

physical_corr = calculate_corr(
    support,
    "n_physical_edges",
    "score_vs_physical_edges",
    "nonself"
)

all_corr = [
    joint_corr,
    physical_corr,
    calculate_corr(
        full,
        "n_edges",
        "score_vs_n_edges",
        "all64"
    ),
    calculate_corr(
        full,
        "n_physical_edges",
        "score_vs_physical_edges",
        "all64"
    )
]

pd.DataFrame(
    [joint_corr]
).to_csv(
    OUT / "score_edge_correlation.csv",
    index=False
)

pd.DataFrame(
    [physical_corr]
).to_csv(
    OUT / "score_physical_edge_correlation.csv",
    index=False
)

corr_df = pd.DataFrame(
    all_corr
)

corr_df.to_csv(
    OUT / "all_support_correlations.csv",
    index=False
)


# ============================================================
# 9. Verify all LR contribution records.
# ============================================================

lr = pd.read_csv(
    LR_FILE
).rename(columns={
    "cluster_i": "sender_cluster",
    "cluster_j": "receiver_cluster"
})

LR_KEY = PAIR_KEY + [
    "ligand",
    "receptor"
]

assert not lr.duplicated(
    LR_KEY
).any()

assert np.isfinite(
    lr["lr_score_sum"]
).all()

assert np.isfinite(
    lr["lr_score_frac_in_pair"]
).all()

assert (
    lr["lr_score_sum"] > 0
).all()

lr_grouped = (
    lr.groupby(
        PAIR_KEY,
        as_index=False
    ).agg(
        lr_total=("lr_score_sum", "sum"),
        fraction_total=(
            "lr_score_frac_in_pair",
            "sum"
        )
    )
)

check = pairs.merge(
    lr_grouped,
    on=PAIR_KEY,
    validate="one_to_one"
)

assert len(check) == 64

assert np.allclose(
    check["fraction_total"],
    1.0,
    rtol=1e-6,
    atol=1e-6
)

reconstructed_score = (
    check["lr_total"]
    / check["n_edges"]
)

assert np.allclose(
    reconstructed_score,
    check["mean_score"],
    rtol=1e-5,
    atol=1e-7
), "LR contributions do not reconstruct CCC scores"

print("\nLR CONTRIBUTION CONSISTENCY: PASS")


# ============================================================
# 10. Extract Table S4.
#
# Rank directions by mean CommGraph-ST communication score and select
# the top three non-self directions and the five highest-ranked LR pairs per direction.
# ============================================================

core_pairs = support.head(3)

selected = list(
    core_pairs[PAIR_KEY].itertuples(
        index=False,
        name=None
    )
)

assert selected == [
    (4, 7),
    (4, 6),
    (6, 4)
]

# Verify all three directions are in the top 10 for each method.

common = pd.read_csv(
    BASE / "15_ccc_comparison_fov"
    / "statistics/three_method_common_top10.csv"
)

common_set = set(
    common[PAIR_KEY].itertuples(
        index=False,
        name=None
    )
)

assert set(selected).issubset(
    common_set
)

table_rows = []

for row in core_pairs.itertuples(
    index=False
):

    s = row.sender_cluster

    r = row.receiver_cluster

    sub = lr.loc[
        (lr["sender_cluster"] == s)
        & (lr["receiver_cluster"] == r)
    ].copy()

    assert len(sub) >= 5

    assert (
        sub["n_edges"] == row.n_edges
    ).all()

    sub = sub.sort_values(
        [
            "lr_score_sum",
            "ligand",
            "receptor"
        ],
        ascending=[
            False,
            True,
            True
        ]
    ).head(5).copy()

    sub["rank"] = np.arange(1, 6)

    table_rows.append(sub)

table_s4 = pd.concat(
    table_rows,
    ignore_index=True
)

table_s4 = table_s4[
    [
        "sender_cluster",
        "receiver_cluster",
        "rank",
        "ligand",
        "receptor",
        "lr_score_sum",
        "lr_score_frac_in_pair",
        "n_edges"
    ]
]

assert len(table_s4) == 15

# Save full-precision results.

table_s4.to_csv(
    OUT / "Table_S4_core_LR.csv",
    index=False
)

# Also save the manuscript version rounded to three decimal places.

table_display = table_s4.rename(columns={
    "sender_cluster": "Sender cluster",
    "receiver_cluster": "Receiver cluster",
    "rank": "Rank",
    "ligand": "Ligand",
    "receptor": "Receptor",
    "lr_score_sum": "LR score (sum)",
    "lr_score_frac_in_pair": "Fraction within pair",
    "n_edges": "Supporting edges"
})

table_display.to_csv(
    OUT / "Table_S4_manuscript.csv",
    index=False,
    float_format="%.3f"
)


# ============================================================
# 11. Save quality validation results and input file provenance.
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


input_files = {
    "graph_adata": GRAPH_ADATA,
    "raw_adata": RAW_ADATA,
    "fov_metadata": FOV_FILE,
    "joint_edges": JOINT_EDGE_FILE,
    "joint_weights": JOINT_WEIGHT_FILE,
    "spatial_edges": SPATIAL_EDGE_FILE,
    "communication_pairs": PAIR_FILE,
    "all_lr": LR_FILE
}

qc = {
    "PASS": True,
    "cells": N_CELLS,
    "clusters": N_CLUSTERS,
    "fovs": 38,
    "all_pairs": 64,
    "formal_nonself_pairs": 56,
    "node_alignment_verified": True,
    "valid_joint_edges": int(
        joint_valid.shape[1]
    ),
    "cross_fov_joint_edges": 0,
    "joint_edge_count_consistency": True,
    "physical_edge_definition": (
        "Unique directed same-FOV edges "
        "from original spatial k8 graph"
    ),
    "physical_edges": int(
        physical_edges.shape[1]
    ),
    "lr_contribution_consistency": True,
    "table_s4_rows": len(table_s4),
    "table_s4_pairs": [
        [int(s), int(r)]
        for s, r in selected
    ],
    "inputs": {
        name: {
            "path": str(path),
            "sha256": sha256_file(path)
        }
        for name, path in input_files.items()
    }
}

(OUT / "support_analysis_qc.json").write_text(
    json.dumps(qc, indent=4),
    encoding="utf-8"
)


# ============================================================
# 12. Export formal statistics.
# ============================================================

print("\n========== Support correlations ==========")

print(
    corr_df.round(6).to_string(
        index=False
    )
)

print("\n========== Top 10 communication pairs ==========")

print(
    support[
        [
            "rank",
            "sender_cluster",
            "receiver_cluster",
            "mean_score",
            "n_edges",
            "n_physical_edges"
        ]
    ].head(10).to_string(
        index=False
    )
)

print("\n========== Table S4 ==========")

print(
    table_display.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nOutput directory:", OUT)

print("\nSUPPORT ANALYSIS: PASS")
