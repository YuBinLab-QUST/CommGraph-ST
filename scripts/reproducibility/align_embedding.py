"""Build graph-input H5AD in an explicitly verified observation order.

Input: standardized counts, an embedding NPY and its genuine row IDs, and an
optional formal graph observation list. Output: aligned graph-input H5AD.
Prefer the audited corrected CosMx H5AD when starting from historical files.
"""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd


def read_ids(path):
    ids = pd.Index(path.read_text().splitlines())
    if not ids.is_unique or "" in ids or len(ids) == 0:
        raise ValueError(f"Invalid observation IDs in {path}")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--embedding", required=True, type=Path)
    parser.add_argument("--embedding-ids", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--graph-order", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    raw = ad.read_h5ad(args.raw, backed="r")
    try:
        source = read_ids(args.embedding_ids)
        order = read_ids(args.graph_order) if args.graph_order else source
        array = np.load(args.embedding, mmap_mode="r", allow_pickle=False)
        if array.shape != (len(source), 1152):
            raise ValueError("Expected one 1152-feature embedding vector per row ID.")
        if not raw.obs_names.is_unique:
            raise ValueError("Repeated raw observation ID.")
        rows = source.get_indexer(order)
        raw_rows = raw.obs_names.get_indexer(order)
        if (rows < 0).any() or (raw_rows < 0).any():
            raise ValueError("Graph observation absent in counts or embedding.")
        if len(order) != len(source):
            raise ValueError("Graph order must cover the same observations as the embedding.")
        coords = np.asarray(raw.obsm["spatial"])[raw_rows]
        values = array[rows]
        if coords.shape != (len(order), 2) or not np.isfinite(coords).all() or not np.isfinite(values).all():
            raise ValueError("Invalid coordinates or embedding values.")
        result = ad.AnnData(X=values, obs=raw.obs.loc[order].copy(), obsm={"spatial": coords})
        result.uns["geneformer"] = {"model_name": "Geneformer-V2-316M", "emb_layer": "second-to-last"}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.write_h5ad(args.output, compression="gzip")
        print(f"Wrote {args.output} with {len(order)} aligned observations")
    finally:
        raw.file.close()


if __name__ == "__main__":
    main()
