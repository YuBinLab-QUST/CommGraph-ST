# ============================================================
# Purpose
# Prepare Giotto input files for the corrected CosMx NSCLC TMA2 dataset.
#
# Inputs
# Raw expression matrix for 970 genes and updated GNN cluster labels.
#
# Outputs
# Expression matrix, gene IDs,
# cell IDs, spatial coordinates, cluster labels, and the QC report under 11_giotto/input/.
#
# Preserve raw counts, cell order, and existing cluster labels.
# ============================================================

from pathlib import Path
import gzip
import json
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmwrite, mmread

import argparse

parser = argparse.ArgumentParser(description="Restore the original Giotto input export.")
parser.add_argument("--adata", type=Path, required=True)
parser.add_argument("--outdir", type=Path, required=True)
args = parser.parse_args()
input_path = args.adata
outdir = args.outdir

if outdir.exists():
    raise FileExistsError(outdir)

adata = sc.read_h5ad(input_path)

assert adata.shape == (39092, 970)
assert adata.obs_names.is_unique
assert adata.var_names.is_unique

cells = adata.obs_names.astype(str).to_numpy()

genes = adata.var["gene_symbol"].astype(str).to_numpy()

labels = adata.obs["gnn_cluster"].astype(str).to_numpy()

coords = np.asarray(adata.obsm["spatial"])[:, :2]

assert len(np.unique(genes)) == 970
assert set(labels) == set(map(str, range(8)))
assert coords.shape == (39092, 2)
assert np.isfinite(coords).all()

X = sp.csr_matrix(adata.X)

assert np.isfinite(X.data).all()
assert (X.data >= 0).all()
assert np.equal(X.data, np.floor(X.data)).all()

count_sum = float(X.sum(dtype=np.float64))

assert count_sum == 22820331.0

# Convert to gene-by-cell orientation.
matrix = X.T.tocoo()

outdir.mkdir(parents=True, exist_ok=False)

print("========== Exporting Giotto inputs ==========")

with gzip.open(
    outdir / "counts_gene_by_cell.mtx.gz", "wb"
) as f:
    mmwrite(f, matrix)

pd.Series(genes).to_csv(
    outdir / "genes.tsv.gz",
    sep="\t",
    index=False,
    header=False,
    compression="gzip"
)

pd.Series(cells).to_csv(
    outdir / "cells.tsv.gz",
    sep="\t",
    index=False,
    header=False,
    compression="gzip"
)

pd.DataFrame({
    "cell": cells,
    "x": coords[:, 0],
    "y": coords[:, 1]
}).to_csv(
    outdir / "spatial_meta.csv",
    index=False
)

pd.DataFrame({
    "cell": cells,
    "celltype": labels
}).to_csv(
    outdir / "celltypes.tsv.gz",
    sep="\t",
    index=False,
    compression="gzip"
)

print("\n========== Reloading exported files ==========")

with gzip.open(
    outdir / "counts_gene_by_cell.mtx.gz", "rb"
) as f:
    saved_matrix = mmread(f).tocsr()

saved_cells = pd.read_csv(
    outdir / "cells.tsv.gz",
    sep="\t",
    header=None,
    dtype=str
)[0].to_numpy()

saved_genes = pd.read_csv(
    outdir / "genes.tsv.gz",
    sep="\t",
    header=None,
    dtype=str
)[0].to_numpy()

saved_coords = pd.read_csv(
    outdir / "spatial_meta.csv",
    dtype={"cell": str}
)

saved_types = pd.read_csv(
    outdir / "celltypes.tsv.gz",
    sep="\t",
    dtype=str
)

assert saved_matrix.shape == (970, 39092)

assert (saved_matrix != X.T.tocsr()).nnz == 0

assert np.array_equal(saved_genes, genes)
assert np.array_equal(saved_cells, cells)
assert np.array_equal(saved_coords["cell"], cells)
assert np.array_equal(saved_types["cell"], cells)
assert np.array_equal(saved_types["celltype"], labels)

assert np.allclose(
    saved_coords[["x", "y"]].values,
    coords,
    rtol=0,
    atol=1e-8
)

qc = {
    "source_h5ad": str(input_path.resolve()),
    "n_cells": 39092,
    "n_genes": 970,
    "n_clusters": 8,
    "matrix_orientation": "genes_x_cells",
    "raw_count_sum": count_sum,
    "exported_count_sum": float(
        saved_matrix.sum(dtype=np.float64)
    ),
    "matrix_values_identical": True,
    "cell_order_identical": True,
    "gene_order_identical": True,
    "cluster_labels_identical": True,
    "spatial_coordinates_identical_within_tolerance": True,
    "normalization": "none",
    "PASS": True
}

with open(outdir / "input_qc.json", "w") as f:
    json.dump(qc, f, indent=4)

print(json.dumps(qc, indent=4))

print("\nCluster counts:")
print(pd.Series(labels).value_counts().sort_index())

print("\nSaved:", outdir)
print("GIOTTO INPUT VALIDATION: PASS")
