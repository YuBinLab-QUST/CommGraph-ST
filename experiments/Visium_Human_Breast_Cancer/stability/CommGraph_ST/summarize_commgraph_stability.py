"""
Purpose
-------
Reproduce the historical Top-20 stability summary of
CommGraph-ST across four subsampling fractions.

Input
-----
--base: Directory containing individual stability_summary.csv
files in fraction_rep subdirectories.

Outputs
-------
CommGraphST_corrected_stability_top20.csv
CommGraphST_corrected_stability_mean_top20.csv

The original aggregation procedure executed on
2026-09-14 is preserved. Only the input directory
is parameterized.
"""

import pandas as pd
import glob
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--base", required=True)
args = parser.parse_args()

base = args.base

files = glob.glob(
    f"{base}/*/stability_summary.csv"
)

rows = []

for f in files:

    df = pd.read_csv(f)

    folder = os.path.basename(
        os.path.dirname(f)
    )

    frac, rep = folder.split("_")

    df["fraction"] = int(frac)
    df["rep"] = rep
    rows.append(df)

out = pd.concat(rows, ignore_index=True)

out20 = out[
    out["topk"] == 20
].copy()

out20 = out20.sort_values(
    ["fraction", "rep"]
)

cols = [
    "fraction",
    "rep",
    "score_spearman",
    "score_pearson",
    "edge_spearman",
    "edge_pearson",
    "topk_recall",
    "jaccard"
]

out20 = out20[cols]

save_detail = (
    f"{base}/"
    "CommGraphST_corrected_stability_top20.csv"
)

out20.to_csv(
    save_detail,
    index=False
)

print("\n===== Corrected individual results =====")
print(
    out20.to_string(index=False)
)

mean = (
    out20
    .groupby("fraction")[
        [
            "score_spearman",
            "score_pearson",
            "edge_spearman",
            "edge_pearson",
            "topk_recall",
            "jaccard"
        ]
    ]
    .mean()
)

std = (
    out20
    .groupby("fraction")[
        [
            "score_spearman",
            "score_pearson",
            "edge_spearman",
            "edge_pearson",
            "topk_recall",
            "jaccard"
        ]
    ]
    .std()
)

print("\n===== Mean by fraction =====")
print(mean)

print("\n===== STD by fraction =====")
print(std)

save_mean = (
    f"{base}/"
    "CommGraphST_corrected_stability_mean_top20.csv"
)

mean.to_csv(save_mean)

print("\nSaved:")
print(save_detail)
print(save_mean)
