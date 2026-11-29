# ============================================================
# Purpose
# Independently verify the corrected formal Giotto communication inference results
# and export standardized tables for communication matrix comparisons and LR overlap analysis.
#
# Inputs
# 1. Native Giotto CCC results
# 2. Spatial network validation results
# 3. Original LR database and list of 970 genes
#
# Outputs
# 1. Giotto_cluster_LR.csv
# 2. Giotto_cluster_pair_score.csv
# 3. Giotto_cluster_pair_matrix.csv
# 4. verification_summary.json
#
# Use the original inference results for read-only verification and export.
# ============================================================

from pathlib import Path
import json
import numpy as np
import pandas as pd

import argparse

parser = argparse.ArgumentParser(description="Restore the original Giotto result export.")
parser.add_argument("--run-dir", type=Path, required=True)
parser.add_argument("--genes", type=Path, required=True)
parser.add_argument("--lr-db", type=Path, required=True)
parser.add_argument("--outdir", type=Path, required=True)
args = parser.parse_args()
fix = args.run_dir
result = fix / "results"
out = args.outdir
if out.exists():
    raise FileExistsError(out)

# ============================================================
# 1. Check that the formal run completed.
# ============================================================

assert (fix / "SUCCESS").read_text().strip() == "PASS"

csv_file = result / "Giotto_CCC_result.csv"

rds_file = result / "Giotto_CCC_result.rds"

assert csv_file.is_file()
assert rds_file.is_file()

assert csv_file.stat().st_size > 0
assert rds_file.stat().st_size > 0

# ============================================================
# 2. Check the spatial network validation results.
# ============================================================

qc = pd.read_csv(
    result / "Giotto_corrected_network_qc.csv"
).iloc[0]

assert int(qc["cells"]) == 39092
assert int(qc["genes"]) == 970
assert int(qc["fovs"]) == 38
assert int(qc["k"]) == 10
assert int(qc["total_edges"]) == 224920
assert int(qc["cross_fov_edges"]) == 0

# ============================================================
# 3. Read the native Giotto communication results.
# ============================================================

raw = pd.read_csv(csv_file)

print("Raw result shape:", raw.shape)
print("Raw columns:", raw.columns.tolist())

required = {
    "lig_cell_type",
    "rec_cell_type",
    "ligand",
    "receptor",
    "LR_expr",
    "pvalue",
    "p.adj",
    "PI"
}

assert required.issubset(raw.columns)

df = raw.rename(columns={
    "lig_cell_type": "sender_cluster",
    "rec_cell_type": "receiver_cluster",
    "LR_expr": "score",
    "p.adj": "p_adj"
}).copy()

columns = [
    "sender_cluster",
    "receiver_cluster",
    "ligand",
    "receptor",
    "score",
    "pvalue",
    "p_adj",
    "PI"
]

df = df[columns].copy()

for col in ["sender_cluster", "receiver_cluster"]:

    df[col] = pd.to_numeric(
        df[col],
        errors="raise"
    )

    assert (df[col] % 1 == 0).all()

    df[col] = df[col].astype(int)

for col in ["score", "pvalue", "p_adj", "PI"]:

    df[col] = pd.to_numeric(
        df[col],
        errors="raise"
    )

# ============================================================
# 4. Validate clusters and scores.
# ============================================================

clusters = list(range(8))

assert set(df["sender_cluster"]) == set(clusters)
assert set(df["receiver_cluster"]) == set(clusters)

assert np.isfinite(df["score"]).all()
assert (df["score"] >= 0).all()

key = [
    "sender_cluster",
    "receiver_cluster",
    "ligand",
    "receptor"
]

assert not df.duplicated(key).any()

# Check the range of p-values and identify missing values.

for col in ["pvalue", "p_adj"]:

    valid = df[col].dropna()

    assert np.isfinite(valid).all()

    assert valid.between(0, 1).all()

    print(f"{col} missing:", df[col].isna().sum())

# ============================================================
# 5. Validate the set of candidate LR pairs.
# ============================================================

genes = pd.read_csv(
    args.genes,
    sep="\t",
    header=None,
    dtype=str
).iloc[:, 0]

gene_set = set(genes)

assert len(gene_set) == 970

lr_db = pd.read_csv(
    args.lr_db
)

candidate = lr_db.loc[
    lr_db["ligand"].isin(gene_set) &
    lr_db["receptor"].isin(gene_set),
    ["ligand", "receptor"]
].drop_duplicates()

expected_lr = set(
    candidate.itertuples(index=False, name=None)
)

actual_lr = set(
    df[["ligand", "receptor"]]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

assert len(expected_lr) == 675
assert actual_lr.issubset(expected_lr)

print("Expected unique LR:", len(expected_lr))
print("Actual unique LR:", len(actual_lr))
print("Missing candidate LR:", len(expected_lr - actual_lr))

# ============================================================
# 6. Aggregate communication scores by directed cluster pair.
# Follow the original Giotto aggregation procedure and sum all native LR scores.
# Include scores regardless of statistical significance.
# ============================================================

pair_score = (
    df.groupby(
        ["sender_cluster", "receiver_cluster"],
        as_index=False
    )["score"]
    .sum()
)

matrix = (
    pair_score.pivot(
        index="sender_cluster",
        columns="receiver_cluster",
        values="score"
    )
    .reindex(
        index=clusters,
        columns=clusters
    )
)

# Keep unobserved directions missing so they remain distinguishable from zero scores.

offdiag = ~np.eye(8, dtype=bool)

offdiag_scores = matrix.to_numpy()[offdiag]

n_finite_offdiag = int(
    np.isfinite(offdiag_scores).sum()
)

n_positive_offdiag = int(
    (offdiag_scores > 0).sum()
)

pair_lr_counts = (
    df.groupby(
        ["sender_cluster", "receiver_cluster"]
    ).size()
)

# ============================================================
# 7. Summarize quality checks.
# ============================================================

summary = {
    "cells": 39092,
    "genes": 970,
    "clusters": 8,
    "fovs": 38,
    "network_edges": 224920,
    "cross_fov_edges": 0,
    "raw_lr_records": int(len(df)),
    "expected_unique_lr": len(expected_lr),
    "actual_unique_lr": len(actual_lr),
    "cluster_pairs": int(len(pair_score)),
    "finite_nonself_pairs": n_finite_offdiag,
    "positive_nonself_pairs": n_positive_offdiag,
    "expected_nonself_pairs": 56,
    "min_lr_records_per_pair": int(pair_lr_counts.min()),
    "max_lr_records_per_pair": int(pair_lr_counts.max()),
    "significant_lr_records_p_adj_005": int(
        (df["p_adj"] < 0.05).sum()
    ),
    "missing_pvalue": int(df["pvalue"].isna().sum()),
    "missing_p_adj": int(df["p_adj"].isna().sum()),
    "complete_lr_grid": bool(
        len(df) == 64 * 675
        and len(actual_lr) == 675
        and len(pair_score) == 64
    ),
    "rds_content_verified": False
}

# ============================================================
# 8. Save standardized outputs.
# ============================================================

out.mkdir(parents=True, exist_ok=True)

df.to_csv(
    out / "Giotto_cluster_LR.csv",
    index=False
)

pair_score.to_csv(
    out / "Giotto_cluster_pair_score.csv",
    index=False
)

matrix.to_csv(
    out / "Giotto_cluster_pair_matrix.csv"
)

(out / "verification_summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n========== Verification summary ==========")

print(json.dumps(summary, indent=4))

print("\n========== Communication matrix ==========")

print(matrix.round(4).to_string())

print("\n========== Top 10 nonself pairs ==========")

print(
    pair_score.loc[
        pair_score["sender_cluster"] !=
        pair_score["receiver_cluster"]
    ]
    .sort_values("score", ascending=False)
    .head(10)
    .to_string(index=False)
)

print("\n========== Output directory ==========")

print(out)

print("\nGIOTTO CSV VERIFICATION: PASS")
