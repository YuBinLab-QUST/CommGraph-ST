#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
File: 01_build_raw_spatial_h5ad.py

Purpose
-------
Convert raw spatial transcriptomics inputs to the raw AnnData format used by the CommGraph-ST front end.
As in build_raw_visium_h5ad.py, load expression and align spatial coordinates by barcode.
Save raw counts, obs metadata, and coordinates in obsm["spatial"].

Supported inputs and features:
- 10x Visium filtered_feature_bc_matrix.h5
- Existing non-10x .h5ad files
- Legacy tissue_positions_list.csv without a header
- Newer tissue_positions.csv with a header
- Generic coordinate CSV with barcode, x, and y columns
- Automatic or explicit Ensembl ID mapping

Inputs
------
--input: 10x .h5 or an existing .h5ad file
--positions: Optional spatial coordinate CSV
--gene_mapping_csv: Optional gene symbol-to-Ensembl mapping table

Outputs
-------
--output: Standard raw .h5ad file
- adata.X contains raw counts.
- adata.var["ensembl_id"] contains the Ensembl IDs required by Geneformer.
- adata.var["gene_symbol"] contains the gene symbols.
- adata.obsm["spatial"] contains two-dimensional spatial coordinates.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc


def strip_ensembl_version(values):
    s = pd.Series(values, dtype="string")
    return s.str.replace(r"\.\d+$", "", regex=True)


def looks_like_ensembl(values, sample_n=500):
    vals = pd.Series(values, dtype="string").dropna().astype(str)
    if len(vals) == 0:
        return False
    vals = vals.iloc[: min(sample_n, len(vals))]
    ok = vals.str.match(r"^ENS[A-Z0-9]*G\d+", na=False)
    return float(ok.mean()) >= 0.80


def read_input(input_path, input_type):
    input_path = Path(input_path)
    if input_type == "auto":
        if input_path.suffix.lower() == ".h5ad":
            input_type = "h5ad"
        elif input_path.suffix.lower() in {".h5", ".hdf5"}:
            input_type = "10x_h5"
        else:
            raise ValueError(
                f"Cannot infer input_type from {input_path.suffix}; "
                "set --input_type 10x_h5 or h5ad."
            )

    if input_type == "10x_h5":
        print("Loading 10x H5:", input_path)
        adata = sc.read_10x_h5(str(input_path))
        original_symbols = pd.Index(adata.var_names.astype(str))
        adata.var["gene_symbol"] = original_symbols.to_numpy()
        adata.var_names_make_unique()
    elif input_type == "h5ad":
        print("Loading h5ad:", input_path)
        adata = sc.read_h5ad(str(input_path))
        adata.obs_names = adata.obs_names.astype(str)
        adata.var_names = adata.var_names.astype(str)
        if "gene_symbol" not in adata.var.columns:
            adata.var["gene_symbol"] = adata.var_names.astype(str)
    else:
        raise ValueError(f"Unsupported input_type: {input_type}")

    adata.obs_names = adata.obs_names.astype(str)
    if not adata.obs_names.is_unique:
        raise ValueError("obs_names/barcodes are not unique.")
    return adata, input_type


def attach_ensembl_ids(
    adata,
    gene_id_col="auto",
    gene_mapping_csv=None,
    mapping_symbol_col="gene_symbol",
    mapping_ensembl_col="ensembl_id",
):
    source = None
    ensembl = None

    if gene_id_col != "auto":
        if gene_id_col not in adata.var.columns:
            raise ValueError(
                f"--gene_id_col={gene_id_col} not found. "
                f"Available var columns: {list(adata.var.columns)}"
            )
        ensembl = adata.var[gene_id_col].astype(str)
        source = f"var[{gene_id_col}]"
    else:
        for col in ["ensembl_id", "gene_ids", "gene_id", "feature_id"]:
            if col in adata.var.columns and looks_like_ensembl(adata.var[col]):
                ensembl = adata.var[col].astype(str)
                source = f"var[{col}]"
                break
        if ensembl is None and looks_like_ensembl(adata.var_names):
            ensembl = pd.Series(
                adata.var_names.astype(str), index=adata.var_names, dtype="string"
            )
            source = "var_names"

    if ensembl is None and gene_mapping_csv is not None:
        mapping = pd.read_csv(gene_mapping_csv)
        needed = {mapping_symbol_col, mapping_ensembl_col}
        if not needed.issubset(mapping.columns):
            raise ValueError(
                f"Mapping CSV must contain {mapping_symbol_col!r} and "
                f"{mapping_ensembl_col!r}."
            )
        mapping = mapping[[mapping_symbol_col, mapping_ensembl_col]].dropna()
        mapping[mapping_symbol_col] = mapping[mapping_symbol_col].astype(str)
        mapping[mapping_ensembl_col] = mapping[mapping_ensembl_col].astype(str)
        mapping = mapping.drop_duplicates(mapping_symbol_col, keep="first")
        mapper = dict(zip(mapping[mapping_symbol_col], mapping[mapping_ensembl_col]))
        symbols = (
            adata.var["gene_symbol"].astype(str)
            if "gene_symbol" in adata.var.columns
            else pd.Series(adata.var_names.astype(str), index=adata.var_names)
        )
        ensembl = symbols.map(mapper)
        source = f"mapping_csv:{gene_mapping_csv}"

    if ensembl is None:
        raise ValueError(
            "Cannot obtain Ensembl IDs. Geneformer requires var['ensembl_id']. "
            "For 10x this is usually var['gene_ids']; for non-10x use "
            "--gene_id_col or --gene_mapping_csv."
        )

    ensembl = strip_ensembl_version(ensembl)
    if len(ensembl) != adata.n_vars:
        raise ValueError("Ensembl ID length does not match n_vars.")

    missing = ensembl.isna() | (ensembl.astype(str).str.len() == 0) | (ensembl.astype(str) == "nan")
    if bool(missing.any()):
        bad_idx = np.flatnonzero(missing.to_numpy())[:10]
        bad_genes = [str(adata.var_names[i]) for i in bad_idx]
        raise ValueError(
            f"{int(missing.sum())} genes have missing Ensembl IDs. "
            f"Examples: {bad_genes}"
        )

    adata.var["ensembl_id"] = ensembl.astype(str).to_numpy()
    print("Ensembl ID source:", source)
    print("Example Ensembl IDs:", adata.var["ensembl_id"].head().tolist())
    return adata


def read_positions_table(path, positions_format="auto"):
    path = Path(path)
    if positions_format == "generic":
        return pd.read_csv(path)

    probe = pd.read_csv(path, nrows=2)
    if "barcode" in probe.columns:
        return pd.read_csv(path)

    # Legacy headerless 10x format.
    df = pd.read_csv(path, header=None)
    if df.shape[1] >= 6:
        df = df.iloc[:, :6].copy()
        df.columns = [
            "barcode", "in_tissue", "array_row", "array_col",
            "pxl_row_in_fullres", "pxl_col_in_fullres",
        ]
        return df

    if positions_format == "10x":
        raise ValueError("Unrecognized 10x positions file.")
    raise ValueError(
        "Could not infer positions format. For a generic table use "
        "--positions_format generic with --barcode_col/--x_col/--y_col."
    )


def attach_positions(adata, positions_path, positions_format, barcode_col, x_col, y_col):
    df = read_positions_table(positions_path, positions_format)
    if barcode_col not in df.columns:
        raise ValueError(
            f"Barcode column {barcode_col!r} not found. Available: {list(df.columns)}"
        )

    df[barcode_col] = df[barcode_col].astype(str)
    if df[barcode_col].duplicated().any():
        ex = df.loc[df[barcode_col].duplicated(), barcode_col].head().tolist()
        raise ValueError(f"Duplicate barcodes in positions table. Examples: {ex}")
    df = df.set_index(barcode_col)

    missing = adata.obs_names.difference(df.index)
    if len(missing) > 0:
        raise ValueError(
            f"{len(missing)} expression barcodes are missing from positions table. "
            f"Examples: {missing[:10].tolist()}"
        )
    aligned = df.reindex(adata.obs_names)

    for col in ["in_tissue", "array_row", "array_col"]:
        if col in aligned.columns:
            adata.obs[col] = aligned[col].to_numpy()

    if x_col is not None or y_col is not None:
        if x_col is None or y_col is None:
            raise ValueError("--x_col and --y_col must be provided together.")
        if x_col not in aligned.columns or y_col not in aligned.columns:
            raise ValueError(
                f"Requested x/y columns not found. Available: {list(aligned.columns)}"
            )
        x = pd.to_numeric(aligned[x_col], errors="raise").to_numpy()
        y = pd.to_numeric(aligned[y_col], errors="raise").to_numpy()
    elif {"pxl_col_in_fullres", "pxl_row_in_fullres"}.issubset(aligned.columns):
        # Preserve the coordinate convention: x = full-resolution column, y = full-resolution row.
        x = pd.to_numeric(aligned["pxl_col_in_fullres"], errors="raise").to_numpy()
        y = pd.to_numeric(aligned["pxl_row_in_fullres"], errors="raise").to_numpy()
    elif {"x", "y"}.issubset(aligned.columns):
        x = pd.to_numeric(aligned["x"], errors="raise").to_numpy()
        y = pd.to_numeric(aligned["y"], errors="raise").to_numpy()
    else:
        raise ValueError("Cannot determine x/y coordinates; specify --x_col and --y_col.")

    spatial = np.column_stack([x, y]).astype(np.float64)
    if not np.isfinite(spatial).all():
        raise ValueError("Spatial coordinates contain NaN/Inf.")
    adata.obsm["spatial"] = spatial
    return adata


def validate_existing_spatial(adata):
    if "spatial" in adata.obsm:
        spatial = np.asarray(adata.obsm["spatial"])
        if spatial.ndim != 2 or spatial.shape[0] != adata.n_obs or spatial.shape[1] < 2:
            raise ValueError(f"Invalid obsm['spatial'] shape: {spatial.shape}")
        if not np.isfinite(spatial[:, :2]).all():
            raise ValueError("obsm['spatial'] contains NaN/Inf.")
        return True
    if {"x", "y"}.issubset(adata.obs.columns):
        spatial = adata.obs[["x", "y"]].to_numpy(dtype=float)
        if not np.isfinite(spatial).all():
            raise ValueError("obs['x','y'] contains NaN/Inf.")
        adata.obsm["spatial"] = spatial
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--h5", dest="input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--input_type", default="auto", choices=["auto", "10x_h5", "h5ad"])
    parser.add_argument("--positions", "--pos_csv", dest="positions", default=None)
    parser.add_argument("--positions_format", default="auto", choices=["auto", "10x", "generic"])
    parser.add_argument("--barcode_col", default="barcode")
    parser.add_argument("--x_col", default=None)
    parser.add_argument("--y_col", default=None)
    parser.add_argument("--gene_id_col", default="auto")
    parser.add_argument("--gene_mapping_csv", default=None)
    parser.add_argument("--mapping_symbol_col", default="gene_symbol")
    parser.add_argument("--mapping_ensembl_col", default="ensembl_id")
    args = parser.parse_args()

    print("======================================")
    print("Building standardized raw spatial AnnData")
    print("Input      :", args.input)
    print("Input type :", args.input_type)
    print("Positions  :", args.positions)
    print("Output     :", args.output)
    print("======================================")

    adata, detected_type = read_input(args.input, args.input_type)
    print("Loaded:", adata)
    adata = attach_ensembl_ids(
        adata,
        gene_id_col=args.gene_id_col,
        gene_mapping_csv=args.gene_mapping_csv,
        mapping_symbol_col=args.mapping_symbol_col,
        mapping_ensembl_col=args.mapping_ensembl_col,
    )

    if args.positions is not None:
        adata = attach_positions(
            adata, args.positions, args.positions_format,
            args.barcode_col, args.x_col, args.y_col,
        )
        print("Attached spatial coordinates from:", args.positions)
    else:
        if not validate_existing_spatial(adata):
            raise ValueError(
                "No spatial coordinates found. Provide --positions or ensure h5ad "
                "contains obsm['spatial'] / obs['x','y']."
            )
        print("Using spatial coordinates already stored in h5ad.")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    adata.uns["commgraph_st_input"] = {
        "source_file": str(Path(args.input).resolve()),
        "source_type": detected_type,
        "raw_counts_expected": True,
    }

    print("Final AnnData:", adata)
    print("obs columns:", list(adata.obs.columns))
    print("var columns:", list(adata.var.columns))
    print("spatial shape:", np.asarray(adata.obsm["spatial"]).shape)
    adata.write_h5ad(out)
    print("Saved standardized raw AnnData ->", out)


if __name__ == "__main__":
    main()
