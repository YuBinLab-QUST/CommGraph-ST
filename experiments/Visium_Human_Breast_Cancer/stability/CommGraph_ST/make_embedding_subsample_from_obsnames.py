# -*- coding: utf-8 -*-
"""
Purpose
    Use obs_names from a subsampled raw H5AD
    to extract the corresponding rows from the Geneformer embedding H5AD
    for graph construction in downstream V3 stability experiments.

Inputs
    --embedding_h5ad:
        Full Geneformer embedding H5AD, for example /path/to/data/V1_Human_Breast_Cancer_geneformer_layer12.h5ad
    --subsample_h5ad:
        Subsampled raw H5AD supplying obs_names
    --output_h5ad:
        Output H5AD with the subset of embeddings

Outputs
    A new H5AD containing:
    - X: Subset of Geneformer embeddings
    - obs: Aligned to the subsample
    - obsm["spatial"]: Aligned to the subsample
"""

import argparse
import scanpy as sc
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding_h5ad", required=True)
    parser.add_argument("--subsample_h5ad", required=True)
    parser.add_argument("--output_h5ad", required=True)
    args = parser.parse_args()

    print("=== Load full embedding h5ad ===")
    adata_emb = sc.read_h5ad(args.embedding_h5ad)
    print(adata_emb)

    print("=== Load subsample raw h5ad ===")
    adata_sub = sc.read_h5ad(args.subsample_h5ad)
    print(adata_sub)

    sub_obs = adata_sub.obs_names.astype(str)
    emb_obs = adata_emb.obs_names.astype(str)

    missing = np.setdiff1d(sub_obs, emb_obs)
    if len(missing) > 0:
        raise ValueError(
            f"Some subsample obs_names are missing in embedding h5ad. "
            f"Missing count = {len(missing)}, example = {missing[:5]}"
        )

    print("=== Subset embedding h5ad by subsample obs_names ===")
    adata_emb_sub = adata_emb[sub_obs].copy()

    # Verify that the row order matches exactly.
    if not np.array_equal(adata_emb_sub.obs_names.astype(str), sub_obs):
        raise ValueError("Subset embedding obs_names order does not match subsample obs_names.")

    adata_emb_sub.write_h5ad(args.output_h5ad)
    print("✅ Saved embedding subsample to:", args.output_h5ad)


if __name__ == "__main__":
    main()