#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ============================================================
# Purpose
# Compare ligand–receptor inference results from three methods on CosMx NSCLC TMA2.
#
# Inputs
# 1. All valid CommGraph-ST LR records
# 2. Verified formal Giotto LR records
# 3. Native SpaTalk LR records aggregated across FOVs
# 4. LR candidate information for all three methods
# 5. Original expression matrix for 970 genes
#
# Outputs
# 1. LR output statistics by method
# 2. Between-cluster top-10 LR Jaccard overlap
# 3. Overlap restricted to shared candidate LR pairs
# 4. Directions with fewer than 10 LR pairs and sensitivity analysis
# 5. Shared candidate set and quality validation report
#
# Manuscript reference: Supplementary Fig. S5a
#
# Analyze existing inference results and leave upstream experiment files intact.
# ============================================================

from pathlib import Path
from itertools import combinations
import hashlib
import json

import anndata as ad
import numpy as np
import pandas as pd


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

GIOTTO = BASE / "14_giotto_fov_corrected_retry02"

SPATALK = BASE / "10_spatalk/native_aggregated"

COMMGRAPH = BASE / "09_commgraphst_ccc_fov_970"

FILES = {
    "CommGraphST": (
        COMMGRAPH / "cluster_lr_graph_all_lr.csv"
    ),
    "Giotto": (
        GIOTTO / "verified_export/Giotto_cluster_LR.csv"
    ),
    "SpaTalk": (
        SPATALK / "SpaTalk_cluster_LR.csv"
    )
}

ADATA_FILE = (
    BASE / "08_marker_analysis_970"
    / "CosMx_NSCLC_TMA2_graph_aligned_raw_with_gnn_cluster.h5ad"
)

LR_DB = ROOT / "lr_pairs_human.csv"

SPA_CANDIDATE = (
    SPATALK / "SpaTalk_candidate_LR_all_fovs.csv"
)

METHODS = list(FILES)

PAIRS = [
    (i, j)
    for i in range(8)
    for j in range(8)
    if i != j
]

KEY = [
    "sender_cluster",
    "receiver_cluster",
    "ligand",
    "receptor"
]

assert json.loads(
    (
        BASE / "15_ccc_comparison_fov"
        / "comparison_qc.json"
    ).read_text()
)["PASS"]

assert len(PAIRS) == 56


# ============================================================
# 1. Load the native LR records from all three methods.
# ============================================================

def load_lr(method, path):

    df = pd.read_csv(path)

    if method == "CommGraphST":

        df = df.rename(columns={
            "cluster_i": "sender_cluster",
            "cluster_j": "receiver_cluster",
            "lr_score_sum": "score"
        })

    df = df[KEY + ["score"]].copy()

    for col in [
        "sender_cluster",
        "receiver_cluster"
    ]:

        v = pd.to_numeric(
            df[col],
            errors="raise"
        )

        assert (v % 1 == 0).all()

        df[col] = v.astype(int)

        assert df[col].between(0, 7).all()

    df["score"] = pd.to_numeric(
        df["score"],
        errors="raise"
    )

    assert df[KEY].notna().all().all()
    assert np.isfinite(df["score"]).all()
    assert (df["score"] >= 0).all()

    assert not df.duplicated(KEY).any()

    df = df.loc[
        df["sender_cluster"] !=
        df["receiver_cluster"]
    ].copy()

    return df


native = {
    method: load_lr(method, path)
    for method, path in FILES.items()
}

positive = {
    method: df.loc[
        df["score"] > 0
    ].copy()
    for method, df in native.items()
}


def lr_set(df):

    return set(
        df[["ligand", "receptor"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )


# ============================================================
# 2. Recover the LR candidate set used by CommGraph-ST.
#
# Reuse the expression preprocessing and mean expression filter from the original communication inference.
# ============================================================

adata = ad.read_h5ad(ADATA_FILE)

assert adata.shape == (39092, 970)
assert adata.var_names.is_unique

X = adata.X

if hasattr(X, "toarray"):
    X = X.toarray()

X = np.asarray(
    X,
    dtype=np.float32
).copy()

library_size = X.sum(axis=1)

X *= (
    10000.0 /
    np.maximum(library_size, 1.0)
)[:, None]

np.log1p(X, out=X)

gene_mean = X.mean(axis=0)

valid_genes = set(
    adata.var_names[
        gene_mean > 0.01
    ].astype(str)
)

db = pd.read_csv(LR_DB)

column_map = {
    c.lower(): c
    for c in db.columns
}

assert "ligand" in column_map
assert "receptor" in column_map

db = db[
    [
        column_map["ligand"],
        column_map["receptor"]
    ]
].dropna().copy()

db.columns = ["ligand", "receptor"]

db = db.astype(str)

comm_candidate = lr_set(
    db.loc[
        db["ligand"].isin(valid_genes) &
        db["receptor"].isin(valid_genes)
    ]
)

del X, adata


# ============================================================
# 3. Construct the shared LR candidate set.
#
# Giotto includes the complete grid of 675 candidate LR pairs.
# Use the union of SpaTalk's pre-inference candidate sets across 38 FOVs.
# ============================================================

giotto_candidate = lr_set(
    native["Giotto"]
)

spa_candidates_df = pd.read_csv(
    SPA_CANDIDATE
)

spa_candidate = lr_set(
    spa_candidates_df
)

candidates = {
    "CommGraphST": comm_candidate,
    "Giotto": giotto_candidate,
    "SpaTalk": spa_candidate
}

assert len(giotto_candidate) == 675

for method in METHODS:

    assert lr_set(
        positive[method]
    ).issubset(
        candidates[method]
    ), method

shared = set.intersection(
    *candidates.values()
)

assert len(shared) > 0

candidate_table = pd.DataFrame(
    sorted(shared),
    columns=["ligand", "receptor"]
)

candidate_table.to_csv(
    OUT / "shared_candidate_LR.csv",
    index=False
)

print("\n========== Candidate LR counts ==========")

for method in METHODS:

    print(
        method,
        len(candidates[method])
    )

print("Shared candidate LR:", len(shared))


# ============================================================
# 4. Summarize native LR outputs.
# ============================================================

summary_rows = []

for method in METHODS:

    df = positive[method]

    n_pairs = len(
        df[
            [
                "sender_cluster",
                "receiver_cluster"
            ]
        ].drop_duplicates()
    )

    summary_rows.append({
        "method": method,
        "LR_records": len(df),
        "unique_LR": len(lr_set(df)),
        "cluster_pairs": n_pairs,
        "candidate_LR": len(
            candidates[method]
        ),
        "shared_candidate_LR": len(shared)
    })

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "pair_summary.csv",
    index=False
)


# ============================================================
# 5. Restrict the analysis to shared candidates.
# ============================================================

restricted = {
    method: df.merge(
        candidate_table,
        on=["ligand", "receptor"],
        how="inner",
        validate="many_to_one"
    )
    for method, df in positive.items()
}


# ============================================================
# 6. Between-cluster top-10 LR overlap
#
# Leave scores missing for undetected LR pairs.
# Break score ties deterministically by gene name.
# ============================================================

def get_top_lr(df, i, j, k=10):

    sub = df.loc[
        (df["sender_cluster"] == i) &
        (df["receiver_cluster"] == j)
    ].copy()

    sub = sub.sort_values(
        ["score", "ligand", "receptor"],
        ascending=[False, True, True]
    )

    return lr_set(sub.head(k)), len(sub)


def compare_lr(tables, analysis):

    rows = []

    for a, b in combinations(METHODS, 2):

        for i, j in PAIRS:

            sa, na = get_top_lr(
                tables[a], i, j
            )

            sb, nb = get_top_lr(
                tables[b], i, j
            )

            union = sa | sb

            intersection = sa & sb

            # Jaccard overlap is undefined when both sets are empty.
            # Leave undefined values unassigned.

            jaccard = (
                len(intersection) / len(union)
                if union else np.nan
            )

            rows.append({
                "analysis": analysis,
                "comparison": f"{a}_vs_{b}",
                "sender_cluster": i,
                "receiver_cluster": j,
                "cluster_pair": f"{i}_{j}",
                "available_LR_A": na,
                "available_LR_B": nb,
                "topK_A": len(sa),
                "topK_B": len(sb),
                "top10_overlap": len(intersection),
                "union": len(union),
                "jaccard": jaccard,
                "both_have_top10": (
                    na >= 10 and nb >= 10
                ),
                "both_empty": (
                    not sa and not sb
                )
            })

    return pd.DataFrame(rows)


native_overlap = compare_lr(
    positive,
    "native"
)

shared_overlap = compare_lr(
    restricted,
    "shared_candidate"
)

assert len(native_overlap) == 168
assert len(shared_overlap) == 168

for df in [
    native_overlap,
    shared_overlap
]:

    assert df["jaccard"].dropna().between(
        0, 1
    ).all()


# ============================================================
# 7. Save results compatible with the original plotting code.
# ============================================================

native_overlap.to_csv(
    OUT / "all_method_pairwise_LR_overlap.csv",
    index=False
)

native_main = native_overlap.loc[
    native_overlap["comparison"].str.startswith(
        "CommGraphST_vs_"
    )
].copy()

native_main.to_csv(
    OUT / "pairwise_LR_overlap.csv",
    index=False
)

shared_overlap.to_csv(
    OUT / "shared_candidate_pairwise_LR_overlap.csv",
    index=False
)

combined = pd.concat(
    [
        native_overlap,
        shared_overlap
    ],
    ignore_index=True
)

combined.loc[
    combined["both_have_top10"]
].to_csv(
    OUT / "top10_complete_pairs_only.csv",
    index=False
)

combined.loc[
    ~combined["both_have_top10"]
].to_csv(
    OUT / "insufficient_top10_pairs.csv",
    index=False
)


# ============================================================
# 8. Summarize the LR overlap distribution.
# ============================================================

rows = []

for (analysis, comp), df in combined.groupby(
    ["analysis", "comparison"]
):

    for scope in [
        "all_pairs",
        "both_have_top10"
    ]:

        sub = df

        if scope == "both_have_top10":

            sub = sub.loc[
                sub["both_have_top10"]
            ]

        values = sub["jaccard"].dropna()

        rows.append({
            "analysis": analysis,
            "comparison": comp,
            "scope": scope,
            "n_pairs": len(sub),
            "valid_jaccard_pairs": len(values),
            "mean_jaccard": values.mean(),
            "median_jaccard": values.median(),
            "q25": values.quantile(0.25),
            "q75": values.quantile(0.75),
            "nonzero_overlap_pairs": int(
                (values > 0).sum()
            )
        })

overlap_summary = pd.DataFrame(rows)

overlap_summary.to_csv(
    OUT / "LR_overlap_summary.csv",
    index=False
)


# ============================================================
# 9. Save the quality validation report.
# ============================================================

input_paths = {
    **FILES,
    "expression": ADATA_FILE,
    "CommGraphST_LR_database": LR_DB,
    "SpaTalk_candidates": SPA_CANDIDATE
}

qc = {
    "PASS": True,
    "clusters": 8,
    "nonself_pairs": 56,
    "topK": 10,
    "candidate_counts": {
        m: len(candidates[m])
        for m in METHODS
    },
    "shared_candidate_count": len(shared),
    "native_comparison_rows": len(native_overlap),
    "shared_comparison_rows": len(shared_overlap),
    "positive_scores_only": True,
    "missing_LR_scores_imputed": False,
    "both_empty_jaccard": "undefined",
    "SpaTalk_candidate_scope": "union_across_FOVs",
    "inputs": {
        name: {
            "path": str(path),
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        }
        for name, path in input_paths.items()
    }
}

(OUT / "lr_comparison_qc.json").write_text(
    json.dumps(qc, indent=4),
    encoding="utf-8"
)

print("\n========== Native LR summary ==========")

print(summary.to_string(index=False))

print("\n========== LR overlap summary ==========")

print(
    overlap_summary.round(6).to_string(
        index=False
    )
)

print("\nOutput directory:", OUT)

print("\nLR COMPARISON: PASS")
