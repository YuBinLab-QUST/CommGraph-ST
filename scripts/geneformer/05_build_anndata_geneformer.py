#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
File: 05_build_anndata_geneformer.py

Purpose
-------
Combine obs metadata and spatial coordinates from raw AnnData with the Geneformer embeddings
to build the AnnData used by build_graphs_v2.py and SEST-GNN.

Follow the output interface of build_anndata_visium_geneformer.py:
- adata.X = Geneformer embedding
- adata.obs = aligned spot or cell metadata
- adata.obsm["spatial"] = aligned two-dimensional spatial coordinates

Barcode alignment
--------
Matching embedding.shape[0] to raw.n_obs only verifies the row count.
Read the barcode sequence saved by step 04 and align the rows by barcode.

Inputs
------
--raw: Standard raw H5AD from step 01
--embedding: *_embedding.npy from step 04
--barcodes: *_barcodes.txt from step 04

Outputs
-------
--output: H5AD compatible with build_graphs_v2.py
"""

import argparse
from pathlib import Path
import numpy as np
import scanpy as sc
import anndata as ad


def read_barcodes(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True)
    parser.add_argument("--embedding", required=True)
    parser.add_argument("--barcodes", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model_name", default="Geneformer-V2-316M")
    parser.add_argument("--emb_layer", default="second-to-last")
    args = parser.parse_args()

    print("======================================")
    print("Building CommGraph-ST Geneformer AnnData")
    print("Raw       :", args.raw)
    print("Embedding :", args.embedding)
    print("Barcodes  :", args.barcodes)
    print("Output    :", args.output)
    print("======================================")

    adata_raw = sc.read_h5ad(args.raw)
    embedding = np.load(args.embedding)
    barcodes = read_barcodes(args.barcodes)

    print("Loaded raw:", adata_raw)
    print("Embedding shape:", embedding.shape)
    print("Barcode count:", len(barcodes))

    if embedding.ndim != 2:
        raise ValueError(f"Embedding must be 2-D, got shape {embedding.shape}.")
    if embedding.shape[0] != len(barcodes):
        raise ValueError(
            f"Embedding rows ({embedding.shape[0]}) != barcode count ({len(barcodes)})."
        )
    if len(barcodes) != len(set(barcodes)):
        raise ValueError("Duplicate barcodes in embedding barcode file.")
    if not adata_raw.obs_names.is_unique:
        raise ValueError("raw AnnData obs_names are not unique.")

    raw_index = set(adata_raw.obs_names.astype(str))
    missing = [bc for bc in barcodes if bc not in raw_index]
    if missing:
        raise ValueError(
            f"{len(missing)} embedding barcodes are absent from raw AnnData. "
            f"Examples: {missing[:10]}"
        )

    # Reorder raw observations to match the embedding barcodes.
    adata_aligned = adata_raw[barcodes].copy()

    if "spatial" in adata_aligned.obsm:
        spatial = np.asarray(adata_aligned.obsm["spatial"])[:, :2].copy()
    elif {"x", "y"}.issubset(adata_aligned.obs.columns):
        spatial = adata_aligned.obs[["x", "y"]].to_numpy(dtype=float)
    else:
        raise ValueError("No spatial coordinates found after barcode alignment.")

    if spatial.shape[0] != embedding.shape[0]:
        raise ValueError("Spatial/embedding observation count mismatch.")
    if not np.isfinite(spatial).all():
        raise ValueError("Spatial coordinates contain NaN/Inf.")
    if not np.isfinite(embedding).all():
        raise ValueError("Embedding contains NaN/Inf.")

    embedding = np.asarray(embedding, dtype=np.float32)
    adata_new = ad.AnnData(
        X=embedding,
        obs=adata_aligned.obs.copy(),
        obsm={"spatial": spatial},
    )
    adata_new.obs_names = barcodes
    adata_new.var_names = [f"GF_{i:04d}" for i in range(embedding.shape[1])]
    adata_new.uns["geneformer"] = {
        "model_name": args.model_name,
        "embedding_layer": args.emb_layer,
        "pooling": "cell_mean_pool",
        "source_raw_h5ad": str(Path(args.raw).resolve()),
        "barcode_aligned": True,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata_new.write_h5ad(out)

    print("New AnnData:", adata_new)
    print("spatial shape:", adata_new.obsm["spatial"].shape)
    print("Saved ->", out)
    print("\nCompatible with existing build_graphs_v2.py")


if __name__ == "__main__":
    main()
