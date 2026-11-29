# -*- coding: utf-8 -*-
"""
Purpose
-------
Restore the FOV metadata export procedure used on
2026-11-25 for the CosMx NSCLC TMA2 SpaTalk experiment.

Inputs
------
--adata
    Graph-aligned raw AnnData with FOV and GNN labels.
--outdir
    Output directory for FOV metadata.

Outputs
-------
cell_fov.csv
selected_fov.txt

The original metadata extraction and probe selection
logic are preserved. Only paths are parameterized.
"""

from pathlib import Path
import argparse
import scanpy as sc
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--adata", type=Path, required=True)
parser.add_argument("--outdir", type=Path, required=True)
args = parser.parse_args()

adata = sc.read_h5ad(
    args.adata,
    backed="r"
)

meta = pd.DataFrame({
    "cell": adata.obs_names.astype(str),
    "fov": adata.obs["fov"].astype(str).values,
    "cluster": adata.obs["gnn_cluster"].astype(str).values
})

table = pd.crosstab(meta["fov"], meta["cluster"])

print("========== FOV cluster counts ==========")
print(table)

support = table[["4", "7"]].min(axis=1)
selected = support.idxmax()

assert support.loc[selected] >= 10

out = args.outdir
out.mkdir(parents=True, exist_ok=False)

meta.to_csv(out / "cell_fov.csv", index=False)

(out / "selected_fov.txt").write_text(
    str(selected) + "\n"
)

print("\nSelected FOV:", selected)
print("Cells:", int(table.loc[selected].sum()))
print(table.loc[selected])

adata.file.close()

print("\nSPATALK PROBE INPUT: PASS")
