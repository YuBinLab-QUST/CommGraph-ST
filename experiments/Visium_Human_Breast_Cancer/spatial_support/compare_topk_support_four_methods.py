# -*- coding: utf-8 -*-
"""
Purpose
    Compare V3, Squidpy, CellChat, and COMMOT on the breast cancer dataset
    by measuring spatial and graph support for their top-k cluster pairs.

Workflow
    1) Read the four cluster-by-cluster communication matrices.
    2) Align shared clusters.
    3) Extract the top-k directed cluster pairs from each method.
    4) Use the same gnn_cluster labels, spatial graph, and joint graph
       to compute support for each cluster pair:
         - spatial_edge_count
         - joint_edge_count
    5) Export:
         - Support details for the top-k pairs from each method
         - Mean support by method and k
         - Bar plot

Inputs
    --v3_matrix:
        V3 cluster-by-cluster communication matrix CSV
    --squidpy_matrix:
        Squidpy cluster-by-cluster communication matrix CSV
    --cellchat_matrix:
        CellChat cluster-by-cluster communication matrix CSV
    --commot_matrix:
        COMMOT cluster-by-cluster communication matrix CSV
    --adata_h5ad:
        Raw H5AD with gnn_cluster labels
    --spatial_edges:
        Spatial graph edge_index file (.npy) with shape (2, E), for example /path/to/graphs_visium/spatial_k8_edges.npy
    --joint_edges:
        Joint graph edge_index file (.npy) with shape (2, E)
    --outdir:
        Output directory
    --cluster_key:
        Cluster label column, defaulting to gnn_cluster
    --topk_abs:
        Absolute k values, defaulting to "3,5,10"

Outputs
    1) aligned_v3.csv
    2) aligned_squidpy.csv
    3) aligned_cellchat.csv
    4) aligned_commot.csv
    5) cluster_pair_support_table.csv
       Spatial and joint graph support counts for each cluster pair
    6) topk_support_details.csv
       Selected top pairs and their support by method and k
    7) topk_support_summary.csv
       Mean support by method and k
    8) barplot_avg_spatial_support.png
    9) barplot_avg_joint_support.png
"""

import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

# ==========================
# Global figure style
# ==========================
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def clean_label(x: str) -> str:
    x = str(x).strip().strip('"').strip("'")
    if x.startswith("C"):
        x = x[1:]
    return x


def load_square_matrix(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)

    df.index = [clean_label(i) for i in df.index]
    df.columns = [clean_label(c) for c in df.columns]

    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    if df.shape[0] != df.shape[1]:
        raise ValueError(f"Matrix is not square: {path}, shape={df.shape}")

    common = sorted(set(df.index).intersection(df.columns))
    if len(common) < 2:
        raise ValueError(f"Row/column labels do not match enough in {path}")
    df = df.loc[common, common]

    return df


def align_four_mats(v3, sq, cc, cm):
    common = sorted(
        set(v3.index).intersection(v3.columns)
        .intersection(sq.index).intersection(sq.columns)
        .intersection(cc.index).intersection(cc.columns)
        .intersection(cm.index).intersection(cm.columns)
    )

    if len(common) < 2:
        raise ValueError(
            "Common clusters are too few.\n"
            f"V3: {list(v3.index)}\n"
            f"Squidpy: {list(sq.index)}\n"
            f"CellChat: {list(cc.index)}\n"
            f"COMMOT: {list(cm.index)}"
        )

    v3 = v3.loc[common, common]
    sq = sq.loc[common, common]
    cc = cc.loc[common, common]
    cm = cm.loc[common, common]

    return v3, sq, cc, cm, common


def directed_pairs_from_matrix(mat: pd.DataFrame):
    """
    Return all directed off-diagonal pairs and their scores.
    """
    rows = []
    for i in mat.index:
        for j in mat.columns:
            if i == j:
                continue
            rows.append((i, j, float(mat.loc[i, j])))
    df = pd.DataFrame(rows, columns=["cluster_i", "cluster_j", "score"])
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    return df


def build_cluster_pair_support(
    adata,
    cluster_key,
    spatial_edges,
    joint_edges,
    joint_weights,
    weight_eps
):
    """
    Use the same cluster labels to compute support for every directed cluster pair:
    - spatial_edge_count
    - joint_edge_count
    """
    clusters = adata.obs[cluster_key].astype(str).values
    unique_clusters = sorted(np.unique(clusters).tolist())

    pair_support = {(ci, cj): {"spatial_edge_count": 0, "joint_edge_count": 0}
                    for ci in unique_clusters for cj in unique_clusters}

    # spatial edges
    for s, t in zip(spatial_edges[0], spatial_edges[1]):
        ci = str(clusters[int(s)])
        cj = str(clusters[int(t)])
        pair_support[(ci, cj)]["spatial_edge_count"] += 1

    # joint edges
    #
    # IMPORTANT:
    # Keep exactly the same effective-edge definition as
    # ccc_v3_graph_lr_inference_normalized_minimal.py:
    #
    #     if w <= weight_eps:
    #         continue
    #
    # Therefore joint_edge_count here is directly comparable
    # with n_edges in the formal CommGraph-ST CCC output.
    #
    for idx, (s, t) in enumerate(
        zip(joint_edges[0], joint_edges[1])
    ):

        w = float(joint_weights[idx])

        if w <= weight_eps:
            continue

        ci = str(clusters[int(s)])
        cj = str(clusters[int(t)])

        pair_support[(ci, cj)]["joint_edge_count"] += 1

    rows = []
    for (ci, cj), vals in pair_support.items():
        rows.append({
            "cluster_i": ci,
            "cluster_j": cj,
            "spatial_edge_count": vals["spatial_edge_count"],
            "joint_edge_count": vals["joint_edge_count"],
        })

    support_df = pd.DataFrame(rows)
    return support_df


def summarize_topk_support(method_name, pair_df, support_df, ks):
    """
    Join the method's top-k pairs with support_df and produce detail and summary tables.
    """
    details = []
    summary = []

    for k in ks:
        sub = pair_df.head(k).copy()
        sub["rank"] = np.arange(1, len(sub) + 1)
        sub["method"] = method_name
        sub["topk"] = k

        sub = sub.merge(
            support_df,
            on=["cluster_i", "cluster_j"],
            how="left"
        )

        sub["spatial_edge_count"] = sub["spatial_edge_count"].fillna(0).astype(int)
        sub["joint_edge_count"] = sub["joint_edge_count"].fillna(0).astype(int)

        details.append(sub)

        summary.append({
            "method": method_name,
            "topk": k,
            "avg_score": sub["score"].mean(),
            "avg_spatial_edge_count": sub["spatial_edge_count"].mean(),
            "avg_joint_edge_count": sub["joint_edge_count"].mean(),
            "sum_spatial_edge_count": sub["spatial_edge_count"].sum(),
            "sum_joint_edge_count": sub["joint_edge_count"].sum(),
        })

    details_df = pd.concat(details, axis=0, ignore_index=True)
    summary_df = pd.DataFrame(summary)
    return details_df, summary_df


def plot_bar(summary_df, value_col, title, outpath):
    methods = ["CommGraph-ST", "Squidpy", "CellChat", "COMMOT"]
    ks = sorted(summary_df["topk"].unique().tolist())

    x = np.arange(len(ks))
    width = 0.18

    plt.figure(figsize=(10, 5))

    for idx, method in enumerate(methods):
        sub = summary_df[summary_df["method"] == method].sort_values("topk")
        vals = [sub[sub["topk"] == k][value_col].values[0] if np.any(sub["topk"] == k) else 0 for k in ks]
        plt.bar(x + (idx - 1.5) * width, vals, width=width, label=method)

    plt.xticks(x, [f"Top {k}" for k in ks])
    plt.ylabel(value_col)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3_matrix", required=True)
    parser.add_argument("--squidpy_matrix", required=True)
    parser.add_argument("--cellchat_matrix", required=True)
    parser.add_argument("--commot_matrix", required=True)
    parser.add_argument("--adata_h5ad", required=True)
    parser.add_argument(
        "--graph_order_h5ad",
        default=None,
        help=(
            "Reference h5ad used to verify that adata row order "
            "matches graph node order."
        )
    )
    parser.add_argument("--spatial_edges", required=True)
    parser.add_argument("--joint_edges", required=True)
    parser.add_argument(
        "--joint_weights",
        required=True,
        help="Joint graph edge weights (.npy)"
    )
    parser.add_argument(
        "--weight_eps",
        type=float,
        default=1e-12,
        help=(
            "Ignore joint edges with weight <= this threshold. "
            "Default matches formal CommGraph-ST CCC."
        )
    )
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--cluster_key", default="gnn_cluster")
    parser.add_argument("--topk_abs", default="3,5,10,20")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=== Load matrices ===")
    v3 = load_square_matrix(args.v3_matrix)
    sq = load_square_matrix(args.squidpy_matrix)
    cc = load_square_matrix(args.cellchat_matrix)
    cm = load_square_matrix(args.commot_matrix)

    print("=== Align common clusters ===")
    v3, sq, cc, cm, common = align_four_mats(v3, sq, cc, cm)
    print(f"Common clusters ({len(common)}): {common}")

    print("=== Save aligned matrices ===")
    v3.to_csv(os.path.join(args.outdir, "aligned_v3.csv"))
    sq.to_csv(os.path.join(args.outdir, "aligned_squidpy.csv"))
    cc.to_csv(os.path.join(args.outdir, "aligned_cellchat.csv"))
    cm.to_csv(os.path.join(args.outdir, "aligned_commot.csv"))

    print("=== Load adata and graphs ===")
    adata = sc.read_h5ad(args.adata_h5ad)

    if args.cluster_key not in adata.obs.columns:
        raise ValueError(
            f"{args.cluster_key} not found in adata.obs"
        )

    # ========================================================
    # IMPORTANT:
    # graph node i must correspond exactly to AnnData row i.
    # ========================================================
    if args.graph_order_h5ad is not None:

        graph_ref = sc.read_h5ad(args.graph_order_h5ad)

        adata_names = adata.obs_names.astype(str).to_numpy()
        graph_names = graph_ref.obs_names.astype(str).to_numpy()

        if len(adata_names) != len(graph_names):
            raise ValueError(
                "Graph/AnnData alignment ERROR: "
                f"adata n_obs={len(adata_names)}, "
                f"graph reference n_obs={len(graph_names)}"
            )

        if set(adata_names) != set(graph_names):
            raise ValueError(
                "Graph/AnnData alignment ERROR: "
                "barcode sets are different."
            )

        if not np.array_equal(
            adata_names,
            graph_names
        ):

            mismatch = np.flatnonzero(
                adata_names != graph_names
            )

            i = int(mismatch[0])

            raise ValueError(
                "\nGraph/AnnData alignment ERROR!\n"
                "Barcode sets are identical but row order differs.\n"
                f"First mismatch index: {i}\n"
                f"adata barcode: {adata_names[i]}\n"
                f"graph barcode: {graph_names[i]}\n"
            )

        print(
            "✅ Graph/AnnData barcode order check passed: "
            "exact_order=True"
        )

    spatial_edges = np.load(args.spatial_edges)
    joint_edges = np.load(args.joint_edges)
    joint_weights = np.load(args.joint_weights).reshape(-1)

    # edge_index shape safety
    if spatial_edges.shape[0] != 2 and spatial_edges.shape[1] == 2:
        spatial_edges = spatial_edges.T

    if joint_edges.shape[0] != 2 and joint_edges.shape[1] == 2:
        joint_edges = joint_edges.T

    if spatial_edges.shape[0] != 2:
        raise ValueError(
            f"Invalid spatial_edges shape: {spatial_edges.shape}"
        )

    if joint_edges.shape[0] != 2:
        raise ValueError(
            f"Invalid joint_edges shape: {joint_edges.shape}"
        )

    if spatial_edges.max() >= adata.n_obs:
        raise ValueError(
            "spatial_edges contains node index >= adata.n_obs"
        )

    if joint_edges.max() >= adata.n_obs:
        raise ValueError(
            "joint_edges contains node index >= adata.n_obs"
        )

    print(
        f"Spatial edges: {spatial_edges.shape[1]}"
    )
    print(
        f"Joint edges: {joint_edges.shape[1]}"
    )

    if joint_edges.shape[0] != 2 and joint_edges.shape[1] == 2:
        joint_edges = joint_edges.T

    if joint_edges.shape[0] != 2:
        raise ValueError(
            f"Invalid joint_edges shape: {joint_edges.shape}"
        )

    if len(joint_weights) != joint_edges.shape[1]:
        raise ValueError(
            "joint_edges / joint_weights length mismatch: "
            f"{joint_edges.shape[1]} edges vs "
            f"{len(joint_weights)} weights"
        )

    n_filtered = int(
        np.sum(joint_weights <= args.weight_eps)
    )

    print(
        f"Joint edges total: {joint_edges.shape[1]}"
    )
    print(
        f"Joint edges filtered "
        f"(weight <= {args.weight_eps}): {n_filtered}"
    )
    print(
        f"Effective joint edges: "
        f"{joint_edges.shape[1] - n_filtered}"
    )

    print("=== Build cluster-pair support table ===")
    support_df = build_cluster_pair_support(
        adata=adata,
        cluster_key=args.cluster_key,
        spatial_edges=spatial_edges,
        joint_edges=joint_edges,
        joint_weights=joint_weights,
        weight_eps=args.weight_eps
    )

    # Retain clusters shared by all four methods.
    support_df = support_df[
        support_df["cluster_i"].isin(common) & support_df["cluster_j"].isin(common)
    ].copy()

    support_df.to_csv(os.path.join(args.outdir, "cluster_pair_support_table.csv"), index=False)
    print("Saved:", os.path.join(args.outdir, "cluster_pair_support_table.csv"))

    print("=== Extract directed top pairs from matrices ===")
    pair_v3 = directed_pairs_from_matrix(v3)
    pair_sq = directed_pairs_from_matrix(sq)
    pair_cc = directed_pairs_from_matrix(cc)
    pair_cm = directed_pairs_from_matrix(cm)

    ks = [int(x.strip()) for x in args.topk_abs.split(",") if x.strip()]

    print("=== Summarize support for each method ===")
    details_all = []
    summary_all = []

    for method_name, pair_df in [
        ("CommGraph-ST", pair_v3),
        ("Squidpy", pair_sq),
        ("CellChat", pair_cc),
        ("COMMOT", pair_cm),
    ]:
        details_df, summary_df = summarize_topk_support(
            method_name=method_name,
            pair_df=pair_df,
            support_df=support_df,
            ks=ks
        )
        details_all.append(details_df)
        summary_all.append(summary_df)

    details_all = pd.concat(details_all, axis=0, ignore_index=True)
    summary_all = pd.concat(summary_all, axis=0, ignore_index=True)

    details_path = os.path.join(args.outdir, "topk_support_details.csv")
    summary_path = os.path.join(args.outdir, "topk_support_summary.csv")

    details_all.to_csv(details_path, index=False)
    summary_all.to_csv(summary_path, index=False)

    print("Saved:", details_path)
    print("Saved:", summary_path)

    print("=== Plot support barplots ===")
    plot_bar(
        summary_df=summary_all,
        value_col="avg_spatial_edge_count",
        title="Average spatial edge support of Top-K pairs",
        outpath=os.path.join(args.outdir, "barplot_avg_spatial_support.png")
    )

    plot_bar(
        summary_df=summary_all,
        value_col="avg_joint_edge_count",
        title="Average joint graph support of Top-K pairs",
        outpath=os.path.join(args.outdir, "barplot_avg_joint_support.png")
    )

    print("✅ Top-K support comparison finished.")
    print("Outputs saved to:", args.outdir)


if __name__ == "__main__":
    main()