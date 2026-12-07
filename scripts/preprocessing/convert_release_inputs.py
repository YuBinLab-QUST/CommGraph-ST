"""Reconstruct standardized inputs for CosMx TMA2 and HGSOC P5.

Input: files from datasets-v1.0 and a verified historical selection recipe.
Output: counts H5AD with IDs, Ensembl identifiers and spatial coordinates.
The recipe is a separate artifact derived from the archived experiment.
"""
import argparse
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread


def key(table):
    ids = table["fov"].astype("int64").astype(str) + "_" + table["cell_ID"].astype("int64").astype(str)
    if ids.duplicated().any():
        raise ValueError("Repeated (fov, cell_ID) key.")
    return ids


def ordered_ids(path):
    ids = pd.Index(path.read_text().splitlines())
    if len(ids) == 0 or not ids.is_unique or "" in ids:
        raise ValueError(f"Invalid observation order: {path}")
    return ids


def cosmx(args):
    genes = pd.read_csv(args.genes, dtype=str)
    if list(genes) != ["gene_symbol", "ensembl_id"] or len(genes) != 970:
        raise ValueError("Expected the archived 970-feature gene table.")
    if not genes.gene_symbol.is_unique or not genes.ensembl_id.str.fullmatch(r"ENSG\d+").fillna(False).all():
        raise ValueError("Invalid CosMx gene mapping.")
    expr = pd.read_csv(args.expression, usecols=["fov", "cell_ID", *genes.gene_symbol])
    obs = pd.read_csv(args.metadata)
    expr.index, obs.index = key(expr), key(obs)
    order = ordered_ids(args.order)
    if len(order) not in (39092, 39096):
        raise ValueError("Expected the formal CCC or pre-tokenization observation list.")
    obs = obs.loc[order].copy()
    coords = obs[["CenterX_global_px", "CenterY_global_px"]].to_numpy()
    values = expr.loc[order, genes.gene_symbol].to_numpy()
    if not np.isfinite(coords).all() or not np.isfinite(values).all() or (values < 0).any() or (values % 1).any():
        raise ValueError("Invalid CosMx counts or coordinates.")
    return ad.AnnData(
        sparse.csr_matrix(values.astype(np.float32)), obs=obs,
        var=genes.set_index("gene_symbol", drop=False),
        obsm={"spatial": coords},
    )


def hgsoc(args):
    barcodes = pd.Index(pd.read_csv(args.barcodes, sep="\t", header=None, dtype=str)[0])
    genes = pd.read_csv(args.features, sep="\t", header=None, names=["gene_ids", "gene_symbol", "feature_types"])
    with gzip.open(args.matrix) as handle:
        matrix = mmread(handle).T.tocsr()
    if matrix.shape != (len(barcodes), len(genes)) or not barcodes.is_unique:
        raise ValueError("P5 matrix, barcode and feature dimensions disagree.")
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any() or (matrix.data % 1).any():
        raise ValueError("Invalid P5 counts.")
    with ZipFile(args.spatial_zip) as archive:
        with archive.open("spatial/tissue_positions_list.csv") as handle:
            positions = pd.read_csv(handle, header=None, index_col=0, names=[
                "barcode", "in_tissue", "array_row", "array_col",
                "pxl_row_in_fullres", "pxl_col_in_fullres",
            ])
    if not positions.index.is_unique or not barcodes.isin(positions.index).all():
        raise ValueError("Invalid P5 tissue position or barcode mapping.")
    matrix.eliminate_zeros()
    # Apply the historical QC threshold after matching tissue positions.
    keep = (positions.loc[barcodes, "in_tissue"].to_numpy() == 1) & (matrix.getnnz(axis=1) >= 400)
    order = barcodes[keep]
    if len(order) != 2089:
        raise ValueError(f"Expected 2089 QC-passing spots, got {len(order)}.")
    obs = positions.loc[order].copy()
    obs.index.name = "barcode"
    genes["ensembl_id"] = genes["gene_ids"].str.split(".").str[0]
    result = ad.AnnData(
        matrix[keep].astype(np.float32), obs=obs, var=genes.set_index("gene_symbol", drop=False),
        obsm={"spatial": obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()},
    )
    result.var_names_make_unique()
    result.var.index.name = None
    result.obs["n_genes_by_counts"] = matrix.getnnz(axis=1)[keep]
    result.obs["total_counts"] = np.asarray(matrix.sum(axis=1)).ravel()[keep]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=["cosmx", "hgsoc"])
    parser.add_argument("--order", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expression", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--genes", type=Path)
    parser.add_argument("--barcodes", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--spatial-zip", type=Path)
    args = parser.parse_args()
    required = {
        "cosmx": ("expression", "metadata", "genes", "order"),
        "hgsoc": ("barcodes", "features", "matrix", "spatial_zip"),
    }
    missing = [name for name in required[args.sample] if getattr(args, name) is None]
    if missing:
        parser.error("Missing input arguments: " + ", ".join(missing))
    if args.output.exists():
        raise FileExistsError(args.output)
    result = {"cosmx": cosmx, "hgsoc": hgsoc}[args.sample](args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        staged = Path(temporary) / "converted.h5ad"
        result.write_h5ad(staged, compression="gzip")
        args.output.hardlink_to(staged)
    print(f"Wrote {args.output} with {result.n_obs} observations and {result.n_vars} features")


if __name__ == "__main__":
    main()
