# -*- coding: utf-8 -*-
"""
Purpose
    Compare COMMOT stability between the full dataset and multiple subsamples.

Purpose
    1) Read the COMMOT cluster matrix for the full dataset.
    2) Read the COMMOT cluster matrices for the subsamples.
    3) Align shared clusters.
    4) Calculate:
       - off-diagonal Spearman / Pearson
       - Top 5 overlap
       - Top 10 overlap
    5) Summarize results per repeat and calculate means and standard deviations.

Inputs
    --full_matrix:
        cluster_commot_matrix.csv for the full dataset
    --subsample_root:
        Directory with rep1/rep2/rep3 subdirectories, each containing cluster_commot_matrix.csv
    --outdir:
        Output directory
    --topk_abs:
        Absolute k values, defaulting to "5,10"

Outputs
    1) stability_details.csv
    2) stability_summary.csv
    3) stability_summary.txt
"""

import os
import re
import glob
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr


def clean_label(x: str) -> str:
    x = str(x).strip().strip('"').strip("'")
    if x.startswith("C"):
        x = x[1:]
    return x


def load_square_matrix(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = [clean_label(i) for i in df.index]
    df.columns = [clean_label(c) for c in df.columns]
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Matrix is not square: {path}, shape={df.shape}")

    common = sorted(set(df.index).intersection(df.columns))
    if len(common) < 2:
        raise ValueError(f"Row/column labels do not match enough in {path}")
    df = df.loc[common, common]
    return df


def align_two_mats(a: pd.DataFrame, b: pd.DataFrame):
    common = sorted(
        set(a.index).intersection(a.columns)
        .intersection(b.index).intersection(b.columns)
    )
    if len(common) < 2:
        raise ValueError("Common clusters too few.")
    return a.loc[common, common], b.loc[common, common], common


def offdiag_values(mat: pd.DataFrame):
    arr = mat.values.astype(float)
    mask = ~np.eye(arr.shape[0], dtype=bool)
    return arr[mask]


def directed_pairs_from_matrix(mat: pd.DataFrame):
    rows = []
    for i in mat.index:
        for j in mat.columns:
            if i == j:
                continue
            rows.append((i, j, float(mat.loc[i, j])))
    df = pd.DataFrame(rows, columns=["cluster_i", "cluster_j", "score"])
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    return df


def topk_overlap(full_mat: pd.DataFrame, sub_mat: pd.DataFrame, k: int):
    full_df = directed_pairs_from_matrix(full_mat)
    sub_df = directed_pairs_from_matrix(sub_mat)

    full_top = set(zip(full_df.head(k)["cluster_i"], full_df.head(k)["cluster_j"]))
    sub_top = set(zip(sub_df.head(k)["cluster_i"], sub_df.head(k)["cluster_j"]))

    inter = len(full_top & sub_top)
    union = len(full_top | sub_top)

    return {
        "k": k,
        "intersection": inter,
        "overlap_rate_inter_over_full": inter / len(full_top) if len(full_top) > 0 else 0.0,
        "jaccard": inter / union if union > 0 else 0.0,
    }


def extract_rep_name(path: str) -> str:
    m = re.search(r"(rep\d+)", path)
    return m.group(1) if m else os.path.basename(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full_matrix", required=True)
    parser.add_argument("--subsample_root", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--topk_abs", default="5,10")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    full_mat = load_square_matrix(args.full_matrix)

    rep_matrix_files = sorted(
        glob.glob(os.path.join(args.subsample_root, "rep*", "cluster_commot_matrix.csv"))
    )
    if len(rep_matrix_files) == 0:
        raise FileNotFoundError("No subsample COMMOT matrices found.")

    ks = [int(x.strip()) for x in args.topk_abs.split(",") if x.strip()]

    detail_rows = []

    for rep_path in rep_matrix_files:
        rep_name = extract_rep_name(rep_path)
        sub_mat = load_square_matrix(rep_path)

        full_aligned, sub_aligned, common = align_two_mats(full_mat, sub_mat)

        x = np.nan_to_num(offdiag_values(full_aligned), nan=0.0, posinf=0.0, neginf=0.0)
        y = np.nan_to_num(offdiag_values(sub_aligned), nan=0.0, posinf=0.0, neginf=0.0)

        sp_r, sp_p = spearmanr(x, y)
        pe_r, pe_p = pearsonr(x, y)

        base_row = {
            "rep": rep_name,
            "n_common_clusters": len(common),
            "common_clusters": ",".join(common),
            "n_values": len(x),
            "spearman_r": sp_r,
            "spearman_p": sp_p,
            "pearson_r": pe_r,
            "pearson_p": pe_p,
        }

        for k in ks:
            overlap = topk_overlap(full_aligned, sub_aligned, k)
            row = dict(base_row)
            row.update({
                "topk": k,
                "intersection": overlap["intersection"],
                "overlap_rate_inter_over_full": overlap["overlap_rate_inter_over_full"],
                "jaccard": overlap["jaccard"],
            })
            detail_rows.append(row)

    detail_df = pd.DataFrame(detail_rows)
    detail_path = os.path.join(args.outdir, "stability_details.csv")
    detail_df.to_csv(detail_path, index=False)

    summary_rows = []
    for k in ks:
        sub = detail_df[detail_df["topk"] == k]
        summary_rows.append({
            "topk": k,
            "mean_spearman_r": sub["spearman_r"].mean(),
            "std_spearman_r": sub["spearman_r"].std(ddof=1),
            "mean_pearson_r": sub["pearson_r"].mean(),
            "std_pearson_r": sub["pearson_r"].std(ddof=1),
            "mean_intersection": sub["intersection"].mean(),
            "std_intersection": sub["intersection"].std(ddof=1),
            "mean_overlap_rate": sub["overlap_rate_inter_over_full"].mean(),
            "std_overlap_rate": sub["overlap_rate_inter_over_full"].std(ddof=1),
            "mean_jaccard": sub["jaccard"].mean(),
            "std_jaccard": sub["jaccard"].std(ddof=1),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.outdir, "stability_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    txt_path = os.path.join(args.outdir, "stability_summary.txt")
    with open(txt_path, "w") as f:
        f.write("=== COMMOT stability (full vs subsamples) ===\n\n")
        for _, row in summary_df.iterrows():
            f.write(f"Top {int(row['topk'])}\n")
            f.write(f"  mean Spearman r = {row['mean_spearman_r']:.4f} ± {row['std_spearman_r']:.4f}\n")
            f.write(f"  mean Pearson  r = {row['mean_pearson_r']:.4f} ± {row['std_pearson_r']:.4f}\n")
            f.write(f"  mean intersection = {row['mean_intersection']:.2f} ± {row['std_intersection']:.2f}\n")
            f.write(f"  mean overlap rate = {row['mean_overlap_rate']:.4f} ± {row['std_overlap_rate']:.4f}\n")
            f.write(f"  mean jaccard = {row['mean_jaccard']:.4f} ± {row['std_jaccard']:.4f}\n\n")

    print("✅ COMMOT stability comparison finished.")
    print("Saved:", detail_path)
    print("Saved:", summary_path)
    print("Saved:", txt_path)


if __name__ == "__main__":
    main()