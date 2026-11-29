# -*- coding: utf-8 -*-
"""
Purpose
    Run COMMOT on spatial transcriptomics data and export cluster-level communication results for comparison.

Workflow
    1) Read an H5AD file containing gnn_cluster and spatial coordinates.
    2) Load the human LR pair table.
    3) Run spatial communication inference with COMMOT.
    4) Save the H5AD file with COMMOT results.
    5) Aggregate total COMMOT sender and receiver signals into a cluster-level matrix.

Inputs
    --h5ad: H5AD file with an expression matrix, obs['gnn_cluster'], and obsm['spatial']
    --lr_csv: LR pair table with at least the ligand and receptor columns
    --outdir: Output directory
    --cluster_key: Cluster label column, defaulting to gnn_cluster
    --dis_thr: COMMOT spatial distance threshold, defaulting to 200

Outputs
    1) commot_result.h5ad
    2) cluster_commot_sender_sum.csv
    3) cluster_commot_receiver_sum.csv
"""

import os
import numpy as np
import pandas as pd
import scanpy as sc
import commot as ct


def detect_lr_columns(df: pd.DataFrame):
    cols = [c.lower() for c in df.columns]
    candidates = [
        ("ligand", "receptor"),
        ("ligand_gene_symbol", "receptor_gene_symbol"),
        ("ligand_symbol", "receptor_symbol"),
        ("source", "target"),
        ("gene_a", "gene_b"),
    ]
    for lcol, rcol in candidates:
        if lcol in cols and rcol in cols:
            return df.columns[cols.index(lcol)], df.columns[cols.index(rcol)]
    return df.columns[0], df.columns[1]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--cluster_key", default="gnn_cluster")
    parser.add_argument("--dis_thr", type=float, default=200.0)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=== Load h5ad ===")
    adata = sc.read_h5ad(args.h5ad)

    if args.cluster_key not in adata.obs.columns:
        raise ValueError(f"{args.cluster_key} not found in adata.obs")
    if "spatial" not in adata.obsm:
        raise ValueError("obsm['spatial'] not found")

    adata.var_names_make_unique()

    print("=== Normalize and log-transform for COMMOT ===")

    sc.pp.normalize_total(
        adata,
        target_sum=1e4
    )

    sc.pp.log1p(adata)  

    print("=== Load LR pairs from COMMOT built-in CellChat DB ===")
    lr_df = ct.pp.ligand_receptor_database(database="CellChat", species="human")


    # Retain the first three columns and standardize their names.
    lr_df = lr_df.iloc[:, :3].copy()
    lr_df.columns = ["ligand", "receptor", "pathway"]

    lr_df["ligand"] = lr_df["ligand"].astype(str)
    lr_df["receptor"] = lr_df["receptor"].astype(str)
    lr_df["pathway"] = lr_df["pathway"].astype(str)
    # Validate the input.
    lr_genes = set(lr_df["ligand"]) | set(lr_df["receptor"])

    matched_genes = [
        g for g in lr_genes
        if g in adata.var_names
    ]

    print(
        "Matched LR genes:",
        len(matched_genes)
    )

    print(
        "Expression sum of LR genes:",
        adata[:, matched_genes].X.sum()
    )
    

    geneset = set(adata.var_names)
    lr_df = lr_df[
        lr_df["ligand"].isin(geneset) & lr_df["receptor"].isin(geneset)
    ].drop_duplicates().copy()

    print(f"Matched LR pairs in dataset: {len(lr_df)}")

    print("=== Run COMMOT spatial_communication ===")
    ct.tl.spatial_communication(
        adata,
        database_name="CellChat",
        df_ligrec=lr_df,
        dis_thr=args.dis_thr,
        heteromeric=False
    )
    from scipy import sparse

    print("=== Clean NaN in COMMOT outputs ===")

    # Clean obsm.
    for k in list(adata.obsm.keys()):
        if k.startswith("commot"):
            arr = np.asarray(adata.obsm[k], dtype=float)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            adata.obsm[k] = arr

    # Clean obsp.
    for k in list(adata.obsp.keys()):
        if k.startswith("commot"):
            M = adata.obsp[k]
            if sparse.issparse(M):
                M = M.copy()
                M.data = np.nan_to_num(M.data, nan=0.0, posinf=0.0, neginf=0.0)
                M.eliminate_zeros()
                adata.obsp[k] = M
            else:
                arr = np.asarray(M, dtype=float)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                adata.obsp[k] = arr

    out_h5ad = os.path.join(args.outdir, "commot_result.h5ad")
    adata.write(out_h5ad)
    print("Saved:", out_h5ad)

    print("=== Aggregate sender/receiver sums to cluster-level ===")
    commot_obsm_keys = [k for k in adata.obsm.keys() if k.startswith("commot")]
    print("Available COMMOT obsm keys:", commot_obsm_keys)

    sender_candidates = [k for k in commot_obsm_keys if k.endswith("sum-sender")]
    receiver_candidates = [k for k in commot_obsm_keys if k.endswith("sum-receiver")]

    if len(sender_candidates) == 0:
        raise ValueError(f"No COMMOT sender key found in adata.obsm. Available keys: {commot_obsm_keys}")
    if len(receiver_candidates) == 0:
        raise ValueError(f"No COMMOT receiver key found in adata.obsm. Available keys: {commot_obsm_keys}")

    sender_key = sender_candidates[0]
    receiver_key = receiver_candidates[0]

    print("Use sender_key =", sender_key)
    print("Use receiver_key =", receiver_key)

    sender_arr = np.asarray(adata.obsm[sender_key], dtype=float)
    receiver_arr = np.asarray(adata.obsm[receiver_key], dtype=float)

    sender_arr = np.nan_to_num(sender_arr, nan=0.0, posinf=0.0, neginf=0.0)
    receiver_arr = np.nan_to_num(receiver_arr, nan=0.0, posinf=0.0, neginf=0.0)

    sender_df = pd.DataFrame(sender_arr, index=adata.obs_names)
    receiver_df = pd.DataFrame(receiver_arr, index=adata.obs_names)

    clusters = adata.obs[args.cluster_key].astype(str)

    sender_cluster = sender_df.groupby(clusters).mean()
    receiver_cluster = receiver_df.groupby(clusters).mean()

    sender_cluster.to_csv(os.path.join(args.outdir, "cluster_commot_sender_sum.csv"))
    receiver_cluster.to_csv(os.path.join(args.outdir, "cluster_commot_receiver_sum.csv"))

    print("Saved:", os.path.join(args.outdir, "cluster_commot_sender_sum.csv"))
    print("Saved:", os.path.join(args.outdir, "cluster_commot_receiver_sum.csv"))
    print("✅ COMMOT baseline finished.")


if __name__ == "__main__":
    main()