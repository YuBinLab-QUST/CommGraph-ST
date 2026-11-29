# -*- coding: utf-8 -*-
"""
Purpose
    Subsample spots from the existing breast cancer H5AD with raw expression and gnn_cluster labels.
    Generate multiple 80% subsample H5AD files for downstream stability experiments.

Purpose
    1) Randomly sample a fraction of spots from the full dataset (default: 80%).
    2) Preserve the original expression matrix X, obs metadata, and obsm["spatial"].
    3) Generate replicate subsamples for rerunning V3, CellChat, and COMMOT.
    4) Set random seeds to make each replicate reproducible.

Inputs
    --input_h5ad:
        Original input H5AD, containing at least:
        - adata.X
        - adata.obs["gnn_cluster"]
        - adata.obsm["spatial"]

    --outdir:
        Output directory

    --fraction:
        Fraction of spots retained per subsample, defaulting to 0.8

    --n_repeats:
        Number of replicate subsamples, defaulting to 3

    --base_seed:
        Base random seed, defaulting to 2026
        Replicate i uses seed = base_seed + i.

Outputs
    1) subsample_80_rep1.h5ad
    2) subsample_80_rep2.h5ad
    3) subsample_80_rep3.h5ad
    4) subsample_summary.csv
       Record the following for each subset:
       - seed
       - Original spot count
       - Spot count after subsampling
       - Cluster distribution

Example command:
    python ccc_inference_v1/make_subsample_h5ad_for_stability.py \
      --input_h5ad /path/to/breast_cancer_visium/marker_from_gnn_alpha0_0/V1_HLN_raw_with_gnn_cluster.h5ad \
      --outdir /path/to/breast_cancer_visium/stability_subsamples \
      --fraction 0.8 \
      --n_repeats 3 \
      --base_seed 2026
"""

import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_h5ad", required=True, help="Input full h5ad")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--fraction", type=float, default=0.8, help="Subsample fraction")
    parser.add_argument("--n_repeats", type=int, default=3, help="Number of repeats")
    parser.add_argument("--base_seed", type=int, default=2026, help="Base random seed")
    parser.add_argument("--cluster_key", type=str, default="gnn_cluster", help="Cluster column in obs")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=== Load full h5ad ===")
    adata = sc.read_h5ad(args.input_h5ad)
    print(adata)

    if args.cluster_key not in adata.obs.columns:
        raise ValueError(f"{args.cluster_key} not found in adata.obs")

    if "spatial" not in adata.obsm:
        raise ValueError("obsm['spatial'] not found in input h5ad")

    n_total = adata.n_obs
    n_keep = int(round(n_total * args.fraction))

    if n_keep < 2:
        raise ValueError(f"Too few spots kept: n_keep={n_keep}")

    print(f"Total spots = {n_total}")
    print(f"Keep fraction = {args.fraction}")
    print(f"Keep spots = {n_keep}")
    print(f"Repeats = {args.n_repeats}")

    summary_rows = []

    full_cluster_counts = (
        adata.obs[args.cluster_key].astype(str).value_counts().sort_index().to_dict()
    )
    print("Full cluster distribution:", full_cluster_counts)

    for rep in range(1, args.n_repeats + 1):
        seed = args.base_seed + rep
        rng = np.random.default_rng(seed)

        idx = np.arange(n_total)
        keep_idx = np.sort(rng.choice(idx, size=n_keep, replace=False))

        adata_sub = adata[keep_idx].copy()

        out_path = os.path.join(
            args.outdir,
            f"subsample_{int(args.fraction * 100)}_rep{rep}.h5ad"
        )
        adata_sub.write_h5ad(out_path)

        cluster_counts = (
            adata_sub.obs[args.cluster_key].astype(str).value_counts().sort_index().to_dict()
        )

        row = {
            "rep": rep,
            "seed": seed,
            "n_total": n_total,
            "n_keep": adata_sub.n_obs,
            "fraction": args.fraction,
            "output_h5ad": out_path,
        }

        # Expand the cluster distribution into table columns.
        for c in sorted(set(full_cluster_counts.keys()).union(cluster_counts.keys())):
            row[f"cluster_{c}_count"] = cluster_counts.get(c, 0)

        summary_rows.append(row)

        print(f"\n=== Repeat {rep} ===")
        print(f"Seed = {seed}")
        print(f"Saved: {out_path}")
        print(f"Subsample cluster distribution: {cluster_counts}")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.outdir, "subsample_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n✅ Subsampling finished.")
    print("Summary saved to:", summary_path)


if __name__ == "__main__":
    main()