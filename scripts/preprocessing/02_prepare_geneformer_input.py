#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
File: 02_prepare_geneformer_input.py

Purpose
-------
Prepare standard raw spatial AnnData for Geneformer's official TranscriptomeTokenizer.
This script supersedes select_hvg_visium.py in the Geneformer workflow.

Preprocessing rules
--------
- Skip highly variable gene selection.
- Skip normalize_total.
- Skip log1p.
- Retain raw counts and all available genes.
- Add obs["n_counts"], obs["filter_pass"], and obs["spot_id"].

Continue using select_hvg_visium.py for PCA/HVG or conventional expression baselines.
Use the raw-count output from this script as Geneformer input.

Inputs
------
--input: Raw .h5ad file produced by step 01
--filter_in_tissue: auto / yes / no

Outputs
-------
--output: .h5ad input for the Geneformer tokenizer
"""

import argparse
from pathlib import Path
import numpy as np
import scanpy as sc
import scipy.sparse as sp


def matrix_sum_rows(X):
    if sp.issparse(X):
        return np.asarray(X.sum(axis=1)).ravel()
    return np.asarray(X).sum(axis=1)


def validate_raw_counts(X, allow_noninteger_counts=False, max_check=1_000_000):
    if sp.issparse(X):
        values = np.asarray(X.data)
    else:
        values = np.asarray(X).ravel()

    if values.size == 0:
        return
    if values.size > max_check:
        idx = np.linspace(0, values.size - 1, max_check, dtype=np.int64)
        checked = values[idx]
    else:
        checked = values

    if not np.isfinite(checked).all():
        raise ValueError("Expression matrix contains NaN/Inf.")
    if np.nanmin(checked) < 0:
        raise ValueError("Expression matrix contains negative values; raw counts are required.")

    if not allow_noninteger_counts:
        fractional = np.abs(checked - np.rint(checked))
        if np.nanmax(fractional) > 1e-6:
            raise ValueError(
                "Expression matrix contains non-integer-like values. Geneformer expects "
                "raw counts without normalization/log1p. If this is intentional count-like "
                "noninteger data, rerun with --allow_noninteger_counts."
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--filter_in_tissue", default="auto", choices=["auto", "yes", "no"])
    parser.add_argument("--in_tissue_key", default="in_tissue")
    parser.add_argument("--allow_noninteger_counts", action="store_true")
    args = parser.parse_args()

    print("======================================")
    print("Preparing official Geneformer input")
    print("Input :", args.input)
    print("Output:", args.output)
    print("======================================")

    adata = sc.read_h5ad(args.input)
    print("Loaded:", adata)

    if not adata.obs_names.is_unique:
        raise ValueError("obs_names are not unique.")
    if "ensembl_id" not in adata.var.columns:
        raise ValueError(
            "adata.var['ensembl_id'] is missing. Run 01_build_raw_spatial_h5ad.py first."
        )

    validate_raw_counts(adata.X, args.allow_noninteger_counts)

    has_tissue = args.in_tissue_key in adata.obs.columns
    if args.filter_in_tissue == "yes":
        if not has_tissue:
            raise ValueError(
                f"--filter_in_tissue yes but obs[{args.in_tissue_key!r}] is missing."
            )
        mask = adata.obs[args.in_tissue_key].astype(int).to_numpy() == 1
        adata = adata[mask].copy()
        print(f"Filtered by {args.in_tissue_key}==1:", adata)
    elif args.filter_in_tissue == "auto" and has_tissue:
        mask = adata.obs[args.in_tissue_key].astype(int).to_numpy() == 1
        adata = adata[mask].copy()
        print(f"Auto-filtered by {args.in_tissue_key}==1:", adata)
    else:
        print("No in_tissue filtering applied.")

    n_counts = matrix_sum_rows(adata.X).astype(np.float64)
    zero_mask = n_counts <= 0
    if zero_mask.any():
        print(f"Removing {int(zero_mask.sum())} zero-count spots/cells.")
        adata = adata[~zero_mask].copy()
        n_counts = matrix_sum_rows(adata.X).astype(np.float64)

    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("No observations/genes remain after preparation.")

    adata.obs["n_counts"] = n_counts
    adata.obs["filter_pass"] = 1
    adata.obs["spot_id"] = adata.obs_names.astype(str)
    adata.uns["geneformer_input"] = {
        "raw_counts": True,
        "feature_selection": "none",
        "normalization": "none",
        "log1p": False,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out)

    print("Prepared Geneformer input:", adata)
    print("n_counts min/max:", float(n_counts.min()), float(n_counts.max()))
    print("Saved ->", out)


if __name__ == "__main__":
    main()
