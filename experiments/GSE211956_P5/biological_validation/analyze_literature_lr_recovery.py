#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Purpose: Recovery of literature-supported LR interactions
# Input: Graph-aligned Top-300 LR results
# Output: Global and core-pair best LR ranks
# Adapted from the original experimental source.
# Numerical calculations are preserved.

import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--base", required=True)
_parser.add_argument("--outdir", required=True)
_parser.add_argument("--adata", required=True)
_args = _parser.parse_args()

import os
import pandas as pd
import numpy as np


# =========================================================
# Paths
# =========================================================

input_csv = _args.adata

outdir = _args.outdir
os.makedirs(outdir, exist_ok=True)

output_csv = os.path.join(
    outdir,
    "HGSOC_P5_literature_lr_recovery.csv"
)



# =========================================================
# Plot style
# =========================================================



# =========================================================
# Load data
# =========================================================

df = pd.read_csv(input_csv)

df["cluster_i"] = df["cluster_i"].astype(int)
df["cluster_j"] = df["cluster_j"].astype(int)


# =========================================================
# Literature-supported LR pairs
# =========================================================

target_pairs = [
    ("CXCL10", "ACKR1"),
    ("CXCL10", "CXCR3"),
    ("EFNB2", "EPHB4"),
    ("EFNB2", "EPHB3"),
    ("EFNB2", "EPHB2"),
    ("FGF9", "FGFR1"),
    ("FGF18", "FGFR1"),
    ("FGF18", "FGFR2"),
]


# Core communication pairs identified in HGSOC P5
core_pairs = {
    (4, 4),
    (0, 4),
    (4, 0),
    (0, 0),
}


# =========================================================
# Calculate global and core-pair best ranks
# =========================================================

rows = []

for ligand, receptor in target_pairs:

    sub = df[
        (df["ligand"] == ligand) &
        (df["receptor"] == receptor) &
        (df["lr_score_sum"] > 0)
    ].copy()

    if len(sub) == 0:
        continue

    # Global best
    global_best = (
        sub.sort_values(
            ["rank", "lr_score_frac_in_pair"],
            ascending=[True, False]
        )
        .iloc[0]
    )

    # Core-pair subset
    core_mask = sub.apply(
        lambda r: (
            int(r["cluster_i"]),
            int(r["cluster_j"])
        ) in core_pairs,
        axis=1
    )

    core_sub = sub[core_mask].copy()

    if len(core_sub) > 0:

        core_best = (
            core_sub.sort_values(
                ["rank", "lr_score_frac_in_pair"],
                ascending=[True, False]
            )
            .iloc[0]
        )

        core_best_rank = int(core_best["rank"])
        core_cluster_pair = (
            f'{int(core_best["cluster_i"])}→'
            f'{int(core_best["cluster_j"])}'
        )
        core_score = float(core_best["lr_score_sum"])

    else:

        core_best_rank = np.nan
        core_cluster_pair = ""
        core_score = np.nan

    rows.append({
        "ligand": ligand,
        "receptor": receptor,
        "lr_pair": f"{ligand}–{receptor}",

        "global_best_rank": int(global_best["rank"]),
        "global_cluster_pair":
            f'{int(global_best["cluster_i"])}→'
            f'{int(global_best["cluster_j"])}',
        "global_score": float(global_best["lr_score_sum"]),

        "core_best_rank": core_best_rank,
        "core_cluster_pair": core_cluster_pair,
        "core_score": core_score,
    })


result = pd.DataFrame(rows)


# Sort according to global best rank
result = result.sort_values(
    "global_best_rank",
    ascending=True
).reset_index(drop=True)


# =========================================================
# Save summary table
# =========================================================

result.to_csv(
    output_csv,
    index=False
)

print("\n===== Literature-supported LR recovery =====")
print(result.to_string(index=False))

print("\nSaved:")
print(output_csv)


# =========================================================
# Plot
# =========================================================

