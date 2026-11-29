# -*- coding: utf-8 -*-
"""
Purpose
-------
Align raw expression data to the GNN graph-node order,
transfer cluster labels, and identify cluster marker genes.

Inputs
------
--adata_raw
    Raw expression AnnData with unique observation IDs.

--adata_gnn
    Graph-aware AnnData containing cluster labels.

--cluster_key
    Cluster label column in the GNN AnnData.

--outdir
    Output directory.

--n_genes
    Number of marker genes reported per cluster.

Outputs
-------
*_raw_with_gnn_cluster.h5ad
    Graph-aligned raw counts with GNN cluster labels.

gnn_cluster_markers.csv
    Marker genes identified using the Wilcoxon test.

rank_genes_groups_gnn_cluster_top20.png
    Marker gene visualization.

Notes
-----
Raw and GNN observation IDs must be unique and have
identical sets. Raw observations are reordered to match
the GNN node order before saving.

Raw counts are saved before expression normalization.
Marker analysis uses library-size normalization to 10000
followed by log1p transformation.

This script does not construct graphs or assign biological
cell-type identities.
"""

import os
import argparse
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import scanpy as sc
import pandas as pd

def main(args):
    raw_path = args.adata_raw
    gnn_path = args.adata_gnn
    cluster_key = args.cluster_key
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    print("=== Step 1. Load raw expression data ===")
    adata_raw = sc.read_h5ad(raw_path)
    print(adata_raw)
    adata_raw.var_names_make_unique()

    print("\n=== Step 2. Load GNN output with cluster labels ===")
    adata_gnn = sc.read_h5ad(gnn_path)
    print(adata_gnn)

    # Use the GNN output and joint graph node order as the reference for spot alignment.

    print("\n=== Step 3. Align obs_names to GNN and graph node order ===")

    if not adata_raw.obs_names.is_unique:
        raise ValueError("Raw observation IDs are not unique.")

    if not adata_gnn.obs_names.is_unique:
        raise ValueError("GNN observation IDs are not unique.")

    raw_names = adata_raw.obs_names.astype(str)
    gnn_names = adata_gnn.obs_names.astype(str)

    print(f"Raw spot count = {len(raw_names)}")
    print(f"GNN spot count = {len(gnn_names)}")

    # ------------------------------------------------------------
    # IMPORTANT
    #
    # Joint graph node i corresponds to row i of adata_gnn.
    #
    # Row i of the raw AnnData used for CCC must therefore
    # have exactly the same barcode.
    #
    # Preserve the GNN row order.
    # Reorder the raw data to match the GNN and graph node order.
    #
    # Require identical barcode sets.
    # Abort CCC with this joint graph if the barcode sets differ.
    # ------------------------------------------------------------

    raw_set = set(raw_names)
    gnn_set = set(gnn_names)

    if raw_set != gnn_set:

        only_raw = raw_set - gnn_set
        only_gnn = gnn_set - raw_set

        raise ValueError(
            "\nRaw/GNN barcode sets are different!\n"
            f"Only in raw: {len(only_raw)}\n"
            f"Only in GNN: {len(only_gnn)}\n"
            "Do NOT continue CCC with this joint graph."
        )

    # ------------------------------------------------------------
    # Align raw expression rows to the graph nodes.
    # Reindex raw AnnData using the GNN and joint graph node order.
    # ------------------------------------------------------------

    adata_raw = adata_raw[adata_gnn.obs_names].copy()

    # Verify exact row order after alignment.
    if not adata_raw.obs_names.equals(adata_gnn.obs_names):

        raise ValueError(
            "ERROR: raw AnnData could not be aligned "
            "to GNN / joint graph node order."
        )

    print(
        "✅ Raw AnnData aligned to GNN / graph node order: "
        "exact_order=True"
    )

    # Copy GNN cluster labels to the raw data.
    if cluster_key not in adata_gnn.obs:
        raise KeyError(f"Missing cluster label column in GNN H5AD obs: {cluster_key}")

    if adata_gnn.obs[cluster_key].isna().any():
        raise ValueError("GNN cluster labels contain missing values.")

    adata_raw.obs["gnn_cluster"] = adata_gnn.obs[cluster_key].astype("category")
    print("Added obs['gnn_cluster']. Cluster levels:",
          adata_raw.obs["gnn_cluster"].cat.categories)

    # Save raw counts and cluster labels as an H5AD for downstream CellPhoneDB analysis.
    raw_name = os.path.basename(raw_path)

    if raw_name.endswith("_raw.h5ad"):
        output_name = raw_name.replace(
            "_raw.h5ad",
            "_raw_with_gnn_cluster.h5ad"
        )
    else:
        output_name = (
            os.path.splitext(raw_name)[0]
            + "_raw_with_gnn_cluster.h5ad"
        )

    raw_with_cluster_path = os.path.join(
        outdir, output_name
    )

    input_paths = {
        os.path.realpath(raw_path),
        os.path.realpath(gnn_path)
    }

    if os.path.realpath(raw_with_cluster_path) in input_paths:
        raise ValueError("Output would overwrite an input file.")
    # ------------------------------------------------------------
    # Final safety check before writing CCC input
    # ------------------------------------------------------------

    if not adata_raw.obs_names.equals(adata_gnn.obs_names):

        raise RuntimeError(
            "Final alignment check failed before writing h5ad."
        )

    print(
        "Final graph-order check:",
        adata_raw.obs_names.equals(adata_gnn.obs_names)
    )
    adata_raw.write(raw_with_cluster_path)
    print(f"\nSaved H5AD with raw counts and gnn_cluster to: {raw_with_cluster_path}")

    # Normalize and apply log1p before marker gene analysis.
    print("\n=== Step 4. Preprocess for marker analysis (normalize_total + log1p) ===")
    # Preserve raw counts in a separate layer.
    adata_raw.layers["counts"] = adata_raw.X.copy()

    sc.pp.normalize_total(adata_raw, target_sum=1e4)
    sc.pp.log1p(adata_raw)

    # Use all genes for marker analysis.
    # Uncomment the following lines to restrict analysis to highly variable genes.
    # sc.pp.highly_variable_genes(adata_raw, n_top_genes=4000, flavor="seurat_v3")
    # adata_raw = adata_raw[:, adata_raw.var["highly_variable"]].copy()

    # --- rank_genes_groups ---
    print("\n=== Step 5. Identify cluster markers with rank_genes_groups ===")
    sc.tl.rank_genes_groups(
        adata_raw,
        groupby="gnn_cluster",
        method="wilcoxon",
        n_genes=args.n_genes
    )

    # Save a plot of the top 20 genes per cluster.
    print("\n=== Step 6. Plot the marker gene summary ===")
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["font.serif"] = ["Times New Roman"]
    plt.rcParams["axes.unicode_minus"] = False

    sc.pl.rank_genes_groups(
        adata_raw,
        n_genes=20,
        sharey=False,
        show=False,
        save=None
    )
    fig_path = os.path.join(outdir, "rank_genes_groups_gnn_cluster_top20.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved the marker gene plot to: {fig_path}")

    # Export marker results for all clusters to one CSV.
    print("\n=== Step 7. Export marker results to CSV ===")
    result = adata_raw.uns["rank_genes_groups"]
    groups = result["names"].dtype.names  # Cluster names

    rows = []
    for g in groups:
        names = result["names"][g]
        scores = result["scores"][g]
        pvals = result["pvals"][g]
        pvals_adj = result["pvals_adj"][g]
        logfc = result["logfoldchanges"][g]

        for i in range(len(names)):
            rows.append({
                "cluster": g,
                "rank": i + 1,
                "gene": names[i],
                "logfoldchange": logfc[i],
                "score": scores[i],
                "pval": pvals[i],
                "pval_adj": pvals_adj[i],
            })

    df_markers = pd.DataFrame(rows)
    markers_csv = os.path.join(outdir, "gnn_cluster_markers.csv")
    df_markers.to_csv(markers_csv, index=False)
    print(f"Saved marker gene results to: {markers_csv}")

    print("\nMarker gene analysis complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adata_raw",
        type=str,
        required=True,
        help="H5AD with raw Visium expression"
    )
    parser.add_argument(
        "--adata_gnn",
        type=str,
        required=True,
        help="H5AD containing GNN embeddings and cluster labels (e.g., NYU_PDAC1_Vis_joint_alpha0.9.h5ad)"
    )
    parser.add_argument(
        "--cluster_key",
        type=str,
        default="leiden",
        help="Cluster label column in the GNN H5AD (default: 'leiden')"
    )
    parser.add_argument(
        "--outdir",
        type=str,
        required=True,
        help="Output directory"
    )
    parser.add_argument(
        "--n_genes",
        type=int,
        default=200,
        help="Number of marker genes to export per cluster"
    )

    args = parser.parse_args()
    main(args)
