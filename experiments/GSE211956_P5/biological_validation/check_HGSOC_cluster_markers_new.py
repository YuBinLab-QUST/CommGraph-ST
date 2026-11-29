#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Purpose: HGSOC cluster marker statistics
# Input: Raw expression and graph-aware cluster labels
# Output: Marker expression and positive spot fractions
# Adapted from the original experimental source.
# Numerical calculations are preserved.

import argparse
_parser = argparse.ArgumentParser()
_parser.add_argument("--base", required=True)
_parser.add_argument("--outdir", required=True)
_parser.add_argument("--adata", required=True)
_args = _parser.parse_args()

from pathlib import Path
Path(_args.outdir).mkdir(parents=True, exist_ok=True)
import scanpy as sc
import pandas as pd
import numpy as np
import scipy.sparse as sp

input_file = _args.adata

output_file = str(Path(_args.outdir) / "HGSOC_cluster_marker_panel.csv")

adata = sc.read_h5ad(input_file)

# Save raw counts.
adata.layers["counts_raw"] = adata.X.copy()

# normalize + log1p
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

marker_groups = {

    "Tumor_epithelial": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT7",
        "MUC1", "MSLN", "WFDC2", "PAX8"
    ],

    "Subclone_markers": [
        "PIGR", "PTGS1"
    ],

    "Fibroblast_stromal": [
        "COL1A1", "COL1A2", "COL3A1",
        "DCN", "LUM", "COL6A1", "COL6A2"
    ],

    "Macrophage_myeloid": [
        "C1QA", "C1QB", "C1QC",
        "APOE", "LST1", "FCER1G", "TYROBP", "SPP1"
    ],

    "T_cell": [
        "CD3D", "CD3E", "TRBC1", "TRBC2", "CCL5"
    ],

    "Endothelial": [
        "PECAM1", "VWF", "KDR", "ENG", "EMCN"
    ],

    "B_Plasma": [
        "CD79A", "MS4A1", "CD74",
        "JCHAIN", "MZB1", "IGKC"
    ],
}

rows = []

clusters = adata.obs["gnn_cluster"].cat.categories

for cluster in clusters:

    mask = adata.obs["gnn_cluster"] == cluster
    sub = adata[mask]

    for marker_type, genes in marker_groups.items():

        for gene in genes:

            if gene not in adata.var_names:
                continue

            x_norm = sub[:, gene].X
            if sp.issparse(x_norm):
                x_norm = x_norm.toarray().ravel()
            else:
                x_norm = np.asarray(x_norm).ravel()

            x_raw = sub[:, gene].layers["counts_raw"]
            if sp.issparse(x_raw):
                x_raw = x_raw.toarray().ravel()
            else:
                x_raw = np.asarray(x_raw).ravel()

            rows.append({
                "cluster": cluster,
                "marker_type": marker_type,
                "gene": gene,
                "n_spots": int(mask.sum()),
                "mean_log_expression": float(x_norm.mean()),
                "pct_expressing": float((x_raw > 0).mean()),
                "mean_raw_count": float(x_raw.mean()),
            })

df = pd.DataFrame(rows)

df.to_csv(output_file, index=False)

print("\nSaved:")
print(output_file)

# Average each marker group within each cluster.
summary = (
    df.groupby(["cluster", "marker_type"])
      .agg(
          mean_expression=("mean_log_expression", "mean"),
          mean_pct_expressing=("pct_expressing", "mean")
      )
      .reset_index()
)

summary_file = str(Path(_args.outdir) / "HGSOC_cluster_marker_group_summary.csv")

summary.to_csv(summary_file, index=False)

print("\n===== Marker group summary =====")
print(summary.to_string(index=False))

print("\nSaved:")
print(summary_file)