# -*- coding: utf-8 -*-
"""
Purpose
-------
Prepare expression and cluster metadata for CellChat.

Inputs
------
--adata
    Raw expression AnnData containing gnn_cluster.
--outdir
    Directory for exported CellChat inputs.

Outputs
-------
cellchat_expr.csv
    Normalized and log-transformed expression matrix.
cellchat_meta.csv
    Spot identifiers and GNN cluster labels.

Adapted from the original breast cancer experiment.
Only file paths and documentation are modified.
"""

import os
import anndata as ad
import pandas as pd
import numpy as np
import scanpy as sc

import argparse

parser = argparse.ArgumentParser(
    description="Prepare CellChat expression and metadata."
)

parser.add_argument("--adata", required=True)
parser.add_argument("--outdir", required=True)

args = parser.parse_args()

outdir = args.outdir
os.makedirs(outdir, exist_ok=True)

# Load the input AnnData.
adata = ad.read_h5ad(args.adata)

# Normalize the expression matrix and apply log1p.
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# Export the cell-by-gene expression matrix.
expr = pd.DataFrame(
    adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X,
    index=adata.obs_names,
    columns=adata.var_names
)
expr.to_csv(os.path.join(outdir, "cellchat_expr.csv"))

# Export cluster labels.
meta = adata.obs[["gnn_cluster"]].copy()
meta.to_csv(os.path.join(outdir, "cellchat_meta.csv"))

print("✅ CellChat input files exported")
print("Expression matrix:", os.path.join(outdir, "cellchat_expr.csv"))
print("Metadata table:", os.path.join(outdir, "cellchat_meta.csv"))