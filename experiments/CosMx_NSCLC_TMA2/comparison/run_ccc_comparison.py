#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ============================================================
# Purpose
# Compare communication matrices from three methods for the corrected CosMx NSCLC TMA2 dataset.
#
# Inputs
# 1. Formal CommGraph-ST communication matrix
# 2. Verified communication matrix from the corrected Giotto run
# 3. Native SpaTalk communication matrix aggregated across FOVs
#
# Outputs
# 1. Raw and normalized communication matrices
# 2. Pearson and Spearman correlations
# 3. Jaccard overlap of the top-k communication directions
# 4. Coverage of communication directions with positive scores
# 5. Core communication directions shared by all three methods
# 6. Full quality validation report
#
# Manuscript reference:
# Fig. 9、Fig. 10a、Fig. 10b、Fig. 10c
#
# Compare existing inference results and leave upstream outputs intact.
# ============================================================

from pathlib import Path
from itertools import combinations
import hashlib
import json
import math

import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr


# ============================================================
# 1. Configure paths.
# ============================================================

import argparse

_cli_parser = argparse.ArgumentParser()
_cli_parser.add_argument("--base", required=True)
_cli_parser.add_argument("--outdir", required=True)
_cli_args = _cli_parser.parse_args()

BASE = Path(_cli_args.base).resolve()

OUT = Path(_cli_args.outdir).resolve()

RAW_OUT = OUT / "raw_matrix"
NORM_OUT = OUT / "normalized_matrix"
STAT_OUT = OUT / "statistics"

GIOTTO = (
    BASE /
    "14_giotto_fov_corrected_retry02"
)

FILES = {
    "CommGraphST": (
        BASE /
        "09_commgraphst_ccc_fov_970/"
        "cluster_lr_graph_matrix.csv"
    ),
    "Giotto": (
        GIOTTO /
        "verified_export/"
        "Giotto_cluster_pair_matrix.csv"
    ),
    "SpaTalk": (
        BASE /
        "10_spatalk/native_aggregated/"
        "SpaTalk_cluster_pair_matrix.csv"
    )
}

assert (GIOTTO / "SUCCESS").read_text().strip() == "PASS"

assert (
    GIOTTO /
    "verified_export/"
    "RDS_CSV_CONSISTENCY_SUCCESS"
).read_text().strip() == "PASS"

for folder in [RAW_OUT, NORM_OUT, STAT_OUT]:
    folder.mkdir(parents=True, exist_ok=True)

CLUSTERS = list(range(8))

METHODS = list(FILES)

MASK = ~np.eye(8, dtype=bool)

PAIRS = [
    (i, j)
    for i in CLUSTERS
    for j in CLUSTERS
    if i != j
]

N_PAIRS = len(PAIRS)

assert N_PAIRS == 56


# ============================================================
# 2. Load and independently verify the matrices.
# ============================================================

def load_matrix(path):

    assert path.is_file(), path

    df = pd.read_csv(
        path,
        index_col=0
    )

    df.index = df.index.astype(int)
    df.columns = df.columns.astype(int)

    assert not df.index.duplicated().any()
    assert not df.columns.duplicated().any()

    assert df.shape == (8, 8)
    assert set(df.index) == set(CLUSTERS)
    assert set(df.columns) == set(CLUSTERS)

    df = df.reindex(
        index=CLUSTERS,
        columns=CLUSTERS
    )

    arr = df.to_numpy(dtype=float)

    assert np.isfinite(arr[MASK]).all()
    assert (arr[MASK] >= 0).all()

    return arr


matrices = {
    method: load_matrix(path)
    for method, path in FILES.items()
}

scores = {
    method: arr[MASK]
    for method, arr in matrices.items()
}

expected_positive = {
    "CommGraphST": 56,
    "Giotto": 56,
    "SpaTalk": 49
}

for method in METHODS:

    assert len(scores[method]) == 56

    assert (
        (scores[method] > 0).sum()
        == expected_positive[method]
    )

    print(
        method,
        "valid pairs:", len(scores[method]),
        "positive pairs:",
        int((scores[method] > 0).sum())
    )


# ============================================================
# 3. Raw and normalized matrices
# ============================================================

normalization_rows = []

for method, arr in matrices.items():

    # Retain the diagonal in each complete raw matrix.

    pd.DataFrame(
        arr,
        index=CLUSTERS,
        columns=CLUSTERS
    ).to_csv(
        RAW_OUT / f"{method}_full_matrix.csv"
    )

    # Mask self-communication in the formal cross-method comparison matrices.

    raw = arr.copy()

    np.fill_diagonal(raw, np.nan)

    pd.DataFrame(
        raw,
        index=CLUSTERS,
        columns=CLUSTERS
    ).to_csv(
        RAW_OUT / f"{method}_matrix.csv"
    )

    # Apply min–max normalization independently using the 56 non-self directions.

    values = raw[MASK]

    vmin = float(values.min())
    vmax = float(values.max())

    assert vmax > vmin

    norm = (raw - vmin) / (vmax - vmin)

    assert np.isclose(norm[MASK].min(), 0)
    assert np.isclose(norm[MASK].max(), 1)

    pd.DataFrame(
        norm,
        index=CLUSTERS,
        columns=CLUSTERS
    ).to_csv(
        NORM_OUT / f"{method}_matrix.csv"
    )

    normalization_rows.append({
        "method": method,
        "raw_min": vmin,
        "raw_max": vmax,
        "n_pairs": N_PAIRS
    })

pd.DataFrame(
    normalization_rows
).to_csv(
    STAT_OUT / "normalization_summary.csv",
    index=False
)


# ============================================================
# 4. Save the consolidated communication direction scores.
# ============================================================

pair_df = pd.DataFrame(
    PAIRS,
    columns=[
        "sender_cluster",
        "receiver_cluster"
    ]
)

for method in METHODS:
    pair_df[method] = scores[method]

pair_df.to_csv(
    STAT_OUT / "aligned_pair_scores.csv",
    index=False
)


# ============================================================
# 5. Pearson and Spearman correlations
# ============================================================

corr_rows = []

for a, b in combinations(METHODS, 2):

    x = scores[a]
    y = scores[b]

    r = float(pearsonr(x, y)[0])
    rho = float(spearmanr(x, y)[0])

    assert np.isfinite(r)
    assert np.isfinite(rho)

    corr_rows.append({
        "comparison": f"{a}_vs_{b}",
        "pearson": r,
        "spearman": rho,
        "n_pairs": N_PAIRS
    })

corr = pd.DataFrame(corr_rows)

corr.to_csv(
    STAT_OUT / "all_method_correlation.csv",
    index=False
)

# Preserve compatibility with the original Fig. 10a plotting input.
# Retain only comparisons between CommGraph-ST and each baseline.

corr_main = corr.loc[
    corr["comparison"].str.startswith(
        "CommGraphST_vs_"
    )
]

corr_main.to_csv(
    STAT_OUT / "full_matrix_correlation.csv",
    index=False
)


# ============================================================
# 6. Top-k communication direction overlap
# ============================================================

rankings = {}

for method in METHODS:

    rank_df = pair_df[
        [
            "sender_cluster",
            "receiver_cluster",
            method
        ]
    ].rename(
        columns={method: "score"}
    )

    # Break score ties using the fixed cluster IDs.

    rank_df = rank_df.sort_values(
        [
            "score",
            "sender_cluster",
            "receiver_cluster"
        ],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    rank_df.insert(
        0,
        "rank",
        np.arange(1, N_PAIRS + 1)
    )

    rankings[method] = rank_df

    rank_df.to_csv(
        STAT_OUT / f"{method}_pair_ranking.csv",
        index=False
    )


def top_set(method, k):

    df = rankings[method].head(k)

    return set(
        df[
            [
                "sender_cluster",
                "receiver_cluster"
            ]
        ].itertuples(
            index=False,
            name=None
        )
    )


overlap_rows = []

common_rows = []

for fraction in [0.05, 0.10, 0.20]:

    k = math.ceil(
        fraction * N_PAIRS
    )

    for a, b in combinations(METHODS, 2):

        sa = top_set(a, k)
        sb = top_set(b, k)

        intersection = sa & sb
        union = sa | sb

        overlap_rows.append({
            "fraction": fraction,
            "comparison": f"{a}_vs_{b}",
            "topK": k,
            f"{a}_topK": k,
            f"{b}_topK": k,
            "intersection": len(intersection),
            "union": len(union),
            "jaccard": (
                len(intersection) /
                len(union)
            )
        })

    common = set.intersection(
        *[
            top_set(method, k)
            for method in METHODS
        ]
    )

    for i, j in sorted(common):

        common_rows.append({
            "fraction": fraction,
            "topK": k,
            "sender_cluster": i,
            "receiver_cluster": j
        })

overlap = pd.DataFrame(overlap_rows)

overlap.to_csv(
    STAT_OUT / "all_method_topk_overlap.csv",
    index=False
)

overlap.loc[
    overlap["comparison"].str.startswith(
        "CommGraphST_vs_"
    )
].to_csv(
    STAT_OUT / "detected_topk_overlap.csv",
    index=False
)

common_df = pd.DataFrame(
    common_rows,
    columns=[
        "fraction",
        "topK",
        "sender_cluster",
        "receiver_cluster"
    ]
)

common_df.to_csv(
    STAT_OUT / "three_method_common_topk.csv",
    index=False
)


# ============================================================
# 7. Coverage of communication directions with positive scores
# ============================================================

density_rows = []

for method in METHODS:

    n_positive = int(
        (scores[method] > 0).sum()
    )

    density_rows.append({
        "method": method,
        "detected_pairs": n_positive,
        "total_pairs": N_PAIRS,
        "zero_score_pairs": (
            N_PAIRS - n_positive
        ),
        "density": n_positive / N_PAIRS
    })

density = pd.DataFrame(
    density_rows
)

density.to_csv(
    STAT_OUT / "communication_density.csv",
    index=False
)


# ============================================================
# 8. Save an additional fixed top-10 comparison.
# Save tabular results without adding manuscript figures or tables.
# ============================================================

top10_rows = []

for a, b in combinations(METHODS, 2):

    sa = top_set(a, 10)
    sb = top_set(b, 10)

    top10_rows.append({
        "comparison": f"{a}_vs_{b}",
        "topK": 10,
        "intersection": len(sa & sb),
        "jaccard": (
            len(sa & sb) /
            len(sa | sb)
        )
    })

top10 = pd.DataFrame(top10_rows)

top10.to_csv(
    STAT_OUT / "fixed_top10_overlap.csv",
    index=False
)

common10 = sorted(
    set.intersection(
        *[
            top_set(method, 10)
            for method in METHODS
        ]
    )
)

pd.DataFrame(
    common10,
    columns=[
        "sender_cluster",
        "receiver_cluster"
    ]
).to_csv(
    STAT_OUT / "three_method_common_top10.csv",
    index=False
)


# ============================================================
# 9. Quality validation and input provenance
# ============================================================

assert len(corr) == 3
assert len(overlap) == 9

assert overlap["jaccard"].between(
    0, 1
).all()

assert density["density"].between(
    0, 1
).all()

assert set(overlap["topK"]) == {
    3, 6, 12
}

summary = {
    "PASS": True,
    "methods": METHODS,
    "clusters": 8,
    "nonself_pairs": 56,
    "self_interactions_excluded": True,
    "normalization": (
        "independent_minmax_nonself"
    ),
    "correlation_input": "raw_scores",
    "coverage_definition": (
        "positive_raw_score_fraction"
    ),
    "topk_rule": "ceil(fraction * 56)",
    "topk_values": [3, 6, 12],
    "common_top10_count": len(common10),
    "inputs": {
        method: {
            "path": str(path),
            "sha256": hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
        }
        for method, path in FILES.items()
    }
}

(OUT / "comparison_qc.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)


# ============================================================
# 10. Export results.
# ============================================================

print("\n========== Matrix correlation ==========")
print(corr.to_string(index=False))

print("\n========== Top-k overlap ==========")
print(
    overlap[
        [
            "fraction",
            "comparison",
            "topK",
            "intersection",
            "jaccard"
        ]
    ].to_string(index=False)
)

print("\n========== Positive-score coverage ==========")
print(density.to_string(index=False))

print("\n========== Fixed Top-10 overlap ==========")
print(top10.to_string(index=False))

print("\n========== Three-method common Top-10 ==========")
print(common10)

print("\n========== Top 10 pairs ==========")

for method in METHODS:

    print("\n", method)

    print(
        rankings[method]
        .head(10)
        .to_string(index=False)
    )

print("\nOutput directory:", OUT)

print("\nCCC MATRIX COMPARISON: PASS")
