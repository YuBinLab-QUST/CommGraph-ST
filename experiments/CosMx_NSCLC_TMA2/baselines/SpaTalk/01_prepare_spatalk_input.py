#!/usr/bin/env python3
"""Export a graph-aligned raw AnnData file as SpaTalk single-cell inputs.

The exported count matrix is sparse and has SpaTalk's required orientation:
genes (rows) x cells (columns).  No normalization, log transformation, or cell
reordering is performed.
"""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmwrite


DEFAULT_INPUT = "CosMx_NSCLC_TMA2_graph_aligned_raw_with_gnn_cluster.h5ad"


def as_csr(matrix: object) -> sp.csr_matrix:
    """Return a CSR count matrix without changing its numeric values."""
    if sp.issparse(matrix):
        return matrix.tocsr(copy=False)
    return sp.csr_matrix(np.asarray(matrix))


def validate_raw_counts(matrix: sp.csr_matrix) -> None:
    """Reject matrices that cannot safely be described as raw counts."""
    values = np.asarray(matrix.data)
    if not np.isfinite(values).all():
        raise ValueError("adata.X contains NaN or Inf values.")
    if (values < 0).any():
        raise ValueError("adata.X contains negative values, so it is not raw counts.")
    if not np.allclose(values, np.rint(values), rtol=0.0, atol=1e-8):
        raise ValueError(
            "adata.X contains non-integer values. Refusing to export a normalized "
            "or transformed matrix as raw counts."
        )


def require_unique(values: pd.Index, label: str) -> None:
    if not values.is_unique:
        duplicates = values[values.duplicated()].unique().tolist()[:10]
        raise ValueError(f"{label} must be unique. Duplicate examples: {duplicates}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert graph-aligned raw AnnData into SpaTalk input files."
    )
    parser.add_argument(
        "--input-h5ad",
        default=DEFAULT_INPUT,
        help=f"Raw-count h5ad input (default: {DEFAULT_INPUT})",
    )
    parser.add_argument("--outdir", required=True, help="Directory for SpaTalk inputs")
    parser.add_argument("--celltype-key", default="gnn_cluster")
    parser.add_argument("--gene-symbol-key", default="gene_symbol")
    args = parser.parse_args()

    input_path = Path(args.input_h5ad).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input h5ad does not exist: {input_path}")

    adata = sc.read_h5ad(input_path)
    if args.celltype_key not in adata.obs.columns:
        raise KeyError(f"obs[{args.celltype_key!r}] is missing.")
    if args.gene_symbol_key not in adata.var.columns:
        raise KeyError(f"var[{args.gene_symbol_key!r}] is missing.")
    if "spatial" not in adata.obsm:
        raise KeyError("obsm['spatial'] is missing.")

    cells = pd.Index(adata.obs_names.astype(str), name="cell")
    require_unique(cells, "obs_names / cell IDs")

    coordinates = np.asarray(adata.obsm["spatial"])
    if coordinates.ndim != 2 or coordinates.shape[0] != adata.n_obs or coordinates.shape[1] < 2:
        raise ValueError("obsm['spatial'] must have shape (n_cells, >=2).")
    coordinates = np.asarray(coordinates[:, :2], dtype=np.float64)
    if not np.isfinite(coordinates).all():
        raise ValueError("Spatial coordinates contain NaN or Inf.")

    celltypes = pd.Series(adata.obs[args.celltype_key], index=cells, dtype="string")
    if celltypes.isna().any() or (celltypes.str.strip() == "").any():
        raise ValueError(f"obs[{args.celltype_key!r}] contains missing or empty cell types.")
    celltypes = celltypes.astype(str)

    raw_counts = as_csr(adata.X)
    validate_raw_counts(raw_counts)

    gene_symbols = pd.Series(adata.var[args.gene_symbol_key], dtype="string").str.strip()
    empty_symbol = gene_symbols.isna() | (gene_symbols == "")
    valid_gene_mask = ~empty_symbol.to_numpy()
    valid_symbols = gene_symbols[valid_gene_mask].astype(str).to_numpy()
    if valid_symbols.size == 0:
        raise ValueError("No non-empty gene symbols remain for SpaTalk export.")

    # factorize(sort=False) preserves the first-seen gene-symbol order.
    gene_codes, unique_symbols = pd.factorize(valid_symbols, sort=False)
    symbol_counts = pd.Series(valid_symbols).value_counts()
    duplicated_symbol_count = int((symbol_counts > 1).sum())
    duplicate_gene_rows = int(valid_symbols.size - unique_symbols.size)

    # Input is cells x genes.  Transpose to SpaTalk's genes x cells orientation,
    # then sum rows that map to the same gene symbol without densifying the matrix.
    gene_by_cell = raw_counts[:, valid_gene_mask].transpose().tocoo()
    gene_by_cell = sp.coo_matrix(
        (gene_by_cell.data, (gene_codes[gene_by_cell.row], gene_by_cell.col)),
        shape=(len(unique_symbols), adata.n_obs),
    ).tocsr()
    gene_by_cell.sum_duplicates()

    spatial_meta = pd.DataFrame(
        {"cell": cells.to_numpy(), "x": coordinates[:, 0], "y": coordinates[:, 1]}
    )
    celltype_table = pd.DataFrame(
        {"cell": cells.to_numpy(), "celltype": celltypes.to_numpy()}
    )

    order_checks = {
        "cell_ids_unique": bool(cells.is_unique),
        "matrix_column_count_matches_cells": bool(gene_by_cell.shape[1] == len(cells)),
        "spatial_meta_cell_order_matches_cells": bool(
            np.array_equal(spatial_meta["cell"].to_numpy(), cells.to_numpy())
        ),
        "celltypes_cell_order_matches_cells": bool(
            np.array_equal(celltype_table["cell"].to_numpy(), cells.to_numpy())
        ),
        "spatial_and_celltype_order_match": bool(
            np.array_equal(
                spatial_meta["cell"].to_numpy(), celltype_table["cell"].to_numpy()
            )
        ),
    }
    if not all(order_checks.values()):
        raise RuntimeError(f"Order consistency check failed: {order_checks}")

    outdir.mkdir(parents=True, exist_ok=True)
    with gzip.open(outdir / "counts_gene_by_cell.mtx.gz", "wb") as handle:
        mmwrite(handle, gene_by_cell)
    pd.DataFrame({"gene_symbol": unique_symbols}).to_csv(
        outdir / "genes.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    pd.DataFrame({"cell": cells.to_numpy()}).to_csv(
        outdir / "cells.tsv.gz", sep="\t", index=False, compression="gzip"
    )
    spatial_meta.to_csv(outdir / "spatial_meta.csv", index=False)
    celltype_table.to_csv(
        outdir / "celltypes.tsv.gz", sep="\t", index=False, compression="gzip"
    )

    qc = {
        "source_h5ad": str(input_path),
        "celltype_key": args.celltype_key,
        "gene_symbol_key": args.gene_symbol_key,
        "matrix_orientation": "genes_x_cells",
        "counts_transform": "none_raw_counts_preserved",
        "n_cells": int(adata.n_obs),
        "n_genes_input": int(adata.n_vars),
        "n_genes_nonempty_symbol": int(valid_symbols.size),
        "n_genes": int(gene_by_cell.shape[0]),
        "empty_gene_symbol_count": int(empty_symbol.sum()),
        "duplicate_gene_symbol_count": duplicated_symbol_count,
        "duplicate_gene_rows_collapsed": duplicate_gene_rows,
        "input_count_sum": float(raw_counts.sum()),
        "exported_count_sum": float(gene_by_cell.sum()),
        "exported_matrix_nnz": int(gene_by_cell.nnz),
        "order_consistency": order_checks,
    }
    with open(outdir / "input_qc.json", "w", encoding="utf-8") as handle:
        json.dump(qc, handle, indent=2, ensure_ascii=False)

    print(f"Saved SpaTalk inputs to: {outdir}")
    print(json.dumps(qc, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
