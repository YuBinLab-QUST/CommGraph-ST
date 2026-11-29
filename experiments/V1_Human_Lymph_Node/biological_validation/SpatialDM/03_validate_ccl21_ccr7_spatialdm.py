# -*- coding: utf-8 -*-
"""
Purpose
-------
Reproduce the targeted SpatialDM validation of
CCL21-CCR7 in the human lymph node dataset.

Inputs
------
--adata
    Graph-aligned raw expression AnnData.
--annotation
    Original cluster-level coarse-state annotations.
--activity
    Original CommGraph-ST spot-level communication activity.
--outdir
    Output directory.

Outputs
-------
Global and local SpatialDM statistics, permutation
results, cluster/state summaries, cross-method spatial
concordance, activity comparisons and spatial figures.

Only input/output paths and documentation are adapted.
All original computational procedures are preserved.
"""

import os
import random
import numpy as np
import pandas as pd
import scanpy as sc
import spatialdm as sdm
import matplotlib.pyplot as plt

from scipy import sparse
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.neighbors import NearestNeighbors


# ============================================================
# Configuration
# ============================================================
import argparse

parser = argparse.ArgumentParser(
    description="Targeted SpatialDM validation of CCL21-CCR7."
)

parser.add_argument("--adata", required=True)
parser.add_argument("--annotation", required=True)
parser.add_argument("--activity", required=True)
parser.add_argument("--outdir", required=True)

args = parser.parse_args()

ADATA_PATH = args.adata
ANNOTATION_PATH = args.annotation
COMMGRAPH_ACTIVITY_PATH = args.activity
OUTDIR = args.outdir

os.makedirs(OUTDIR, exist_ok=True)

PAIR_ID = "CCL21_CCR7"
LIGAND = "CCL21"
RECEPTOR = "CCR7"

TARGET_SUM = 1e4
GLOBAL_N_PERM = 1000
LOCAL_FDR_THRESHOLD = 0.05
SEED = 0

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.serif"] = ["Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11
plt.rcParams["savefig.bbox"] = "tight"


# ============================================================
# Reproducibility
# ============================================================
np.random.seed(SEED)
random.seed(SEED)


# ============================================================
# 1. Load graph-aligned raw data
# ============================================================
adata_full = sc.read_h5ad(ADATA_PATH)

print("==============================================")
print("SpatialDM targeted validation: CCL21–CCR7")
print("==============================================")
print("SpatialDM version:",
      getattr(sdm, "__version__", "unknown"))
print("Full AnnData:", adata_full)

for gene in [LIGAND, RECEPTOR]:
    if gene not in adata_full.var_names:
        raise ValueError(f"{gene} not found in var_names.")

if "gnn_cluster" not in adata_full.obs:
    raise ValueError("obs['gnn_cluster'] not found.")

if "spatial" not in adata_full.obsm:
    raise ValueError("obsm['spatial'] not found.")


# ============================================================
# 2. Coarse-state annotation
# ============================================================
annotation = pd.read_csv(ANNOTATION_PATH)
annotation["gnn_cluster"] = annotation["gnn_cluster"].astype(str)

cluster_to_state = dict(
    zip(
        annotation["gnn_cluster"],
        annotation["coarse_state"]
    )
)

clusters = adata_full.obs["gnn_cluster"].astype(str).values

states = np.array(
    [cluster_to_state.get(x, "Unmapped") for x in clusters],
    dtype=object
)

adata_full.obs["coarse_state"] = states


# ============================================================
# 3. Build two-gene AnnData
#
# Global SpatialDM:
#   normalized/log expression based on FULL library size
#
# Local SpatialDM:
#   adata.raw contains RAW CCL21 / CCR7 counts
#
# This avoids SpatialDM local preprocessing all 36,601 genes.
# ============================================================
X_full = adata_full.X

if sparse.issparse(X_full):
    library_size = np.asarray(
        X_full.sum(axis=1)
    ).ravel().astype(np.float64)
else:
    library_size = np.asarray(
        X_full
    ).sum(axis=1).astype(np.float64)

library_size = np.maximum(library_size, 1.0)
scale = TARGET_SUM / library_size

adata = adata_full[:, [LIGAND, RECEPTOR]].copy()

# Preserve raw counts specifically for SpatialDM local analysis
adata.raw = adata.copy()

if sparse.issparse(adata.X):
    X2 = adata.X.tocsr().astype(np.float64)

    X_norm = X2.multiply(
        scale[:, None]
    ).tocsr()

    X_norm.data = np.log1p(X_norm.data)

    adata.X = X_norm.astype(np.float32)

else:
    X2 = np.asarray(
        adata.X,
        dtype=np.float64
    )

    X_norm = X2 * scale[:, None]
    X_norm = np.log1p(X_norm)

    adata.X = X_norm.astype(np.float32)

print("\nTwo-gene SpatialDM AnnData:")
print(adata)

print(
    "CCL21 positive spots:",
    int(np.asarray(
        (adata[:, LIGAND].X > 0).sum()
    ).ravel()[0])
)

print(
    "CCR7 positive spots:",
    int(np.asarray(
        (adata[:, RECEPTOR].X > 0).sum()
    ).ravel()[0])
)


# ============================================================
# 4. Data-adaptive SpatialDM distance scale
# ============================================================
coords = np.asarray(
    adata.obsm["spatial"]
)[:, :2].astype(float)

nn = NearestNeighbors(
    n_neighbors=2,
    metric="euclidean"
).fit(coords)

dist, _ = nn.kneighbors(coords)

nearest_dist = dist[:, 1]

median_nn = float(
    np.median(nearest_dist)
)

mean_nn = float(
    np.mean(nearest_dist)
)

# Equivalent to normalizing typical spot spacing to 1
# then using the common SpatialDM l = 1.2 scale.
l_value = 1.2 * median_nn

print("\n=== Spatial scale ===")
print("Median nearest-neighbor distance:", median_nn)
print("Mean nearest-neighbor distance:", mean_nn)
print("SpatialDM l:", l_value)


# ============================================================
# 5. SpatialDM weight matrices
# ============================================================
sdm.weight_matrix(
    adata,
    l=l_value,
    cutoff=0.2,
    n_nearest_neighbors=6,
    single_cell=False
)

print("\n=== SpatialDM weight matrices ===")

for key in [
    "weight",
    "nearest_neighbors"
]:
    x = adata.obsp[key]

    print(
        key,
        "shape =", x.shape,
        "nnz =", getattr(x, "nnz", "NA")
    )


# ============================================================
# 6. Manually construct ONE official-format LR pair
#
# We deliberately bypass extract_lr because its remote
# CellChatDB host is unavailable.
#
# CCL21–CCR7 is treated as Secreted Signaling.
# ============================================================
adata.uns["mean"] = "algebra"

adata.uns["ligand"] = pd.DataFrame(
    {
        "Ligand0": [LIGAND]
    },
    index=[PAIR_ID]
)

adata.uns["receptor"] = pd.DataFrame(
    {
        "Receptor0": [RECEPTOR]
    },
    index=[PAIR_ID]
)

adata.uns["geneInter"] = pd.DataFrame(
    {
        "annotation": ["Secreted Signaling"]
    },
    index=[PAIR_ID]
)

adata.uns["num_pairs"] = 1


# ============================================================
# 7. GLOBAL SpatialDM
#
# Run BOTH:
#   analytical z-score
#   permutation test
# ============================================================
print("\n==============================================")
print("Run global SpatialDM")
print("==============================================")

np.random.seed(SEED)
random.seed(SEED)

sdm.spatialdm_global(
    adata,
    n_perm=GLOBAL_N_PERM,
    specified_ind=[PAIR_ID],
    method="both",
    nproc=1
)

global_res = adata.uns["global_res"].copy()

global_I = float(
    np.asarray(
        adata.uns["global_I"]
    ).ravel()[0]
)

global_perm = np.asarray(
    adata.uns[
        "global_stat"
    ]["perm"]["global_perm"]
)[0].astype(float)

# SpatialDM's own permutation p-value
spatialdm_perm_p = float(
    global_res.loc[
        PAIR_ID,
        "perm_pval"
    ]
)

# Conservative +1 correction
n_extreme = int(
    np.sum(
        global_perm >= global_I
    )
)

perm_p_plus1 = (
    n_extreme + 1
) / (
    GLOBAL_N_PERM + 1
)

global_res["global_I"] = global_I
global_res["perm_extreme_count"] = n_extreme
global_res["perm_p_plus1"] = perm_p_plus1
global_res["n_perm"] = GLOBAL_N_PERM
global_res["test_scope"] = "targeted_single_LR_pair"

global_res.to_csv(
    os.path.join(
        OUTDIR,
        "spatialdm_global_ccl21_ccr7.csv"
    )
)

pd.DataFrame({
    "permuted_global_I": global_perm
}).to_csv(
    os.path.join(
        OUTDIR,
        "spatialdm_global_permutations.csv"
    ),
    index=False
)


# ============================================================
# 8. LOCAL SpatialDM
#
# Use analytical z-score for 4035 spots.
# Multiple testing correction is performed across spots.
# ============================================================
print("\n==============================================")
print("Run local SpatialDM")
print("==============================================")

np.random.seed(SEED)
random.seed(SEED)

sdm.spatialdm_local(
    adata,
    n_perm=1000,
    method="z-score",
    specified_ind=[PAIR_ID],
    nproc=1,
    scale_X=True
)

# Keep raw local p-values BEFORE sig_spots overwrites them
local_p_raw = (
    adata.uns["local_z_p"]
    .copy()
    .loc[PAIR_ID]
    .astype(float)
)

local_z = np.asarray(
    adata.uns["local_z"],
    dtype=float
)[0]

local_I = np.asarray(
    adata.uns[
        "local_stat"
    ]["local_I"]
)[:, 0]

local_I_R = np.asarray(
    adata.uns[
        "local_stat"
    ]["local_I_R"]
)[:, 0]


# FDR correction across spots
sdm.sig_spots(
    adata,
    method="z-score",
    fdr=True,
    threshold=LOCAL_FDR_THRESHOLD
)

selected = (
    adata.uns[
        "selected_spots"
    ]
    .loc[PAIR_ID]
    .astype(bool)
    .values
)

local_fdr = (
    adata.uns[
        "local_stat"
    ]["local_fdr"]
    .loc[PAIR_ID]
    .astype(float)
    .values
)


# ============================================================
# 9. Spot-level SpatialDM result
# ============================================================
local_df = pd.DataFrame({
    "spot": adata.obs_names.astype(str),
    "gnn_cluster": clusters,
    "coarse_state": states,

    "x": coords[:, 0],
    "y": coords[:, 1],

    "spatialdm_local_I": local_I,
    "spatialdm_local_I_reverse": local_I_R,
    "spatialdm_local_z": local_z,

    "spatialdm_local_p": local_p_raw.values,
    "spatialdm_local_fdr": local_fdr,

    "spatialdm_selected": selected,
})


# ============================================================
# 10. Merge independent CommGraph-ST edge-level activity
# ============================================================
activity = pd.read_csv(
    COMMGRAPH_ACTIVITY_PATH
)

activity_keep = [
    "spot",
    "CCL21_expr",
    "CCR7_expr",
    "outgoing_CCL21_CCR7_score",
    "incoming_CCL21_CCR7_score",
    "outgoing_positive_edges",
    "incoming_positive_edges",
]

activity = activity[
    activity_keep
].copy()

local_df = local_df.merge(
    activity,
    on="spot",
    how="left",
    validate="one_to_one"
)

local_df[
    "total_CommGraph_CCL21_CCR7_activity"
] = (
    local_df[
        "outgoing_CCL21_CCR7_score"
    ].fillna(0)
    +
    local_df[
        "incoming_CCL21_CCR7_score"
    ].fillna(0)
)

local_df.to_csv(
    os.path.join(
        OUTDIR,
        "spatialdm_ccl21_ccr7_local_spots.csv"
    ),
    index=False
)


# ============================================================
# 11. Cluster/state distribution of significant spots
# ============================================================
cluster_summary = (
    local_df
    .groupby(
        "gnn_cluster"
    )
    .agg(
        n_spots=("spot", "size"),
        n_selected=("spatialdm_selected", "sum"),
        mean_local_z=("spatialdm_local_z", "mean"),
        median_local_z=("spatialdm_local_z", "median"),
        mean_commgraph_activity=(
            "total_CommGraph_CCL21_CCR7_activity",
            "mean"
        ),
    )
    .reset_index()
)

cluster_summary["selected_fraction"] = (
    cluster_summary["n_selected"]
    /
    cluster_summary["n_spots"]
)

cluster_summary = cluster_summary.sort_values(
    [
        "n_selected",
        "selected_fraction"
    ],
    ascending=[False, False]
)

cluster_summary.to_csv(
    os.path.join(
        OUTDIR,
        "spatialdm_local_cluster_summary.csv"
    ),
    index=False
)


state_summary = (
    local_df
    .groupby(
        "coarse_state"
    )
    .agg(
        n_spots=("spot", "size"),
        n_selected=("spatialdm_selected", "sum"),
        mean_local_z=("spatialdm_local_z", "mean"),
        median_local_z=("spatialdm_local_z", "median"),
        mean_commgraph_activity=(
            "total_CommGraph_CCL21_CCR7_activity",
            "mean"
        ),
    )
    .reset_index()
)

state_summary["selected_fraction"] = (
    state_summary["n_selected"]
    /
    state_summary["n_spots"]
)

state_summary = state_summary.sort_values(
    [
        "n_selected",
        "selected_fraction"
    ],
    ascending=[False, False]
)

state_summary.to_csv(
    os.path.join(
        OUTDIR,
        "spatialdm_local_state_summary.csv"
    ),
    index=False
)


# ============================================================
# 12. Cross-method spatial concordance
# ============================================================
outgoing = local_df[
    "outgoing_CCL21_CCR7_score"
].fillna(0).values

incoming = local_df[
    "incoming_CCL21_CCR7_score"
].fillna(0).values

total_activity = local_df[
    "total_CommGraph_CCL21_CCR7_activity"
].fillna(0).values


rho_out, p_out = spearmanr(
    local_z,
    outgoing
)

rho_in, p_in = spearmanr(
    local_z,
    incoming
)

rho_total, p_total = spearmanr(
    local_z,
    total_activity
)


selected_activity = total_activity[selected]
nonselected_activity = total_activity[~selected]

if (
    len(selected_activity) > 0
    and len(nonselected_activity) > 0
):
    mw = mannwhitneyu(
        selected_activity,
        nonselected_activity,
        alternative="greater"
    )

    mw_u = float(mw.statistic)
    mw_p = float(mw.pvalue)

else:
    mw_u = np.nan
    mw_p = np.nan


concordance = pd.DataFrame([
    {
        "comparison":
            "SpatialDM local z vs CommGraph outgoing",
        "spearman_rho": rho_out,
        "p_value": p_out,
    },
    {
        "comparison":
            "SpatialDM local z vs CommGraph incoming",
        "spearman_rho": rho_in,
        "p_value": p_in,
    },
    {
        "comparison":
            "SpatialDM local z vs CommGraph total activity",
        "spearman_rho": rho_total,
        "p_value": p_total,
    },
])

concordance.to_csv(
    os.path.join(
        OUTDIR,
        "spatialdm_commgraph_concordance.csv"
    ),
    index=False
)


activity_comparison = pd.DataFrame([
    {
        "selected_spots":
            int(selected.sum()),

        "nonselected_spots":
            int((~selected).sum()),

        "median_activity_selected":
            float(
                np.median(
                    selected_activity
                )
            )
            if len(selected_activity)
            else np.nan,

        "median_activity_nonselected":
            float(
                np.median(
                    nonselected_activity
                )
            )
            if len(nonselected_activity)
            else np.nan,

        "mannwhitney_U":
            mw_u,

        "mannwhitney_greater_p":
            mw_p,
    }
])

activity_comparison.to_csv(
    os.path.join(
        OUTDIR,
        "spatialdm_selected_vs_nonselected_activity.csv"
    ),
    index=False
)


# ============================================================
# 13. Figures
# ============================================================

# SpatialDM-selected spots
fig, ax = plt.subplots(
    figsize=(5.0, 5.2)
)

scat = ax.scatter(
    coords[:, 0],
    coords[:, 1],
    c=selected.astype(int),
    s=8,
    linewidths=0,
    cmap="viridis"
)

ax.invert_yaxis()
ax.set_title(
    "SpatialDM local CCL21–CCR7 sites"
)
ax.set_xlabel("Spatial x")
ax.set_ylabel("Spatial y")

fig.colorbar(
    scat,
    ax=ax,
    label="Selected"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTDIR,
        "spatialdm_ccl21_ccr7_selected_spots.png"
    ),
    dpi=300
)

plt.close(fig)


# Local z-score
fig, ax = plt.subplots(
    figsize=(5.0, 5.2)
)

scat = ax.scatter(
    coords[:, 0],
    coords[:, 1],
    c=local_z,
    s=8,
    linewidths=0,
    cmap="viridis"
)

ax.invert_yaxis()
ax.set_title(
    "SpatialDM local CCL21–CCR7 statistic"
)
ax.set_xlabel("Spatial x")
ax.set_ylabel("Spatial y")

fig.colorbar(
    scat,
    ax=ax,
    label="Local z-score"
)

fig.tight_layout()

fig.savefig(
    os.path.join(
        OUTDIR,
        "spatialdm_ccl21_ccr7_local_z.png"
    ),
    dpi=300
)

plt.close(fig)


# ============================================================
# 14. Run information
# ============================================================
with open(
    os.path.join(
        OUTDIR,
        "spatialdm_run_info.txt"
    ),
    "w",
    encoding="utf-8"
) as f:

    f.write(
        f"spatialdm_version="
        f"{getattr(sdm, '__version__', 'unknown')}\n"
    )

    f.write(
        f"pair={PAIR_ID}\n"
    )

    f.write(
        "interaction_annotation="
        "Secreted Signaling\n"
    )

    f.write(
        "test_scope="
        "targeted_single_LR_pair\n"
    )

    f.write(
        f"target_sum={TARGET_SUM}\n"
    )

    f.write(
        f"median_nearest_neighbor_distance="
        f"{median_nn}\n"
    )

    f.write(
        f"mean_nearest_neighbor_distance="
        f"{mean_nn}\n"
    )

    f.write(
        f"spatialdm_l="
        f"{l_value}\n"
    )

    f.write(
        "weight_cutoff=0.2\n"
    )

    f.write(
        f"global_n_perm="
        f"{GLOBAL_N_PERM}\n"
    )

    f.write(
        "global_method=both\n"
    )

    f.write(
        "local_method=z-score\n"
    )

    f.write(
        f"local_fdr_threshold="
        f"{LOCAL_FDR_THRESHOLD}\n"
    )

    f.write(
        f"seed={SEED}\n"
    )


# ============================================================
# 15. Terminal summary
# ============================================================
print("\n==============================================")
print("Global SpatialDM result")
print("==============================================")

print(
    global_res.to_string()
)

print(
    "\nSpatialDM global I:",
    global_I
)

print(
    "SpatialDM z:",
    float(
        global_res.loc[
            PAIR_ID,
            "z"
        ]
    )
)

print(
    "SpatialDM z p-value:",
    float(
        global_res.loc[
            PAIR_ID,
            "z_pval"
        ]
    )
)

print(
    "SpatialDM permutation p-value:",
    spatialdm_perm_p
)

print(
    "Permutation p-value (+1 correction):",
    perm_p_plus1
)


print("\n==============================================")
print("Local SpatialDM result")
print("==============================================")

print(
    "Selected spots:",
    int(selected.sum()),
    "/",
    adata.n_obs
)

print(
    "Selected fraction:",
    float(
        selected.mean()
    )
)


print("\n==============================================")
print("Selected spots by cluster")
print("==============================================")

print(
    cluster_summary.to_string(
        index=False
    )
)


print("\n==============================================")
print("Selected spots by coarse state")
print("==============================================")

print(
    state_summary.to_string(
        index=False
    )
)


print("\n==============================================")
print("SpatialDM / CommGraph-ST concordance")
print("==============================================")

print(
    concordance.to_string(
        index=False
    )
)

print("\nSelected versus non-selected activity:")

print(
    activity_comparison.to_string(
        index=False
    )
)


print("\nSaved to:")
print(OUTDIR)
