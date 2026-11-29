# -*- coding: utf-8 -*-
"""
Purpose
    Compare V3, Squidpy, CellChat, and COMMOT on the breast cancer dataset using a common workflow.
    Use V3 as the reference and report correlations, top-k overlap, scatter plots, and a four-method heatmap.

Workflow
    1) Read the four cluster-by-cluster communication matrices.
    2) Standardize cluster labels automatically, for example CellChat C0 -> 0.
    3) Align shared clusters.
    4) Restrict comparisons to off-diagonal entries.
    5) Export:
       - Correlation statistics
       - Top-k overlap for specified proportions
       - Top-k overlap for specified absolute counts
       - Three scatter plots comparing V3 with individual baselines
       - Combined heatmaps for all four methods
       - Aligned matrix files

Inputs
    --v3_matrix:
        V3 cluster-by-cluster communication matrix CSV
    --squidpy_matrix:
        Squidpy cluster-by-cluster communication matrix CSV
    --cellchat_matrix:
        CellChat cluster-by-cluster communication matrix CSV
    --commot_matrix:
        COMMOT cluster-by-cluster communication matrix CSV
    --outdir:
        Output directory
    --topk_fracs:
        Comma-separated proportions for top-k overlap
        Default: "0.01,0.05,0.10,0.20,0.25,0.30"
    --topk_abs:
        Comma-separated absolute k values for top-k overlap
        Default: "3,5,10"
    --log1p_heatmap:
        Whether to apply log1p to the heatmap display. Defaults to True.

Outputs
    1) aligned_v3.csv
    2) aligned_squidpy.csv
    3) aligned_cellchat.csv
    4) aligned_commot.csv
    5) correlation_summary.csv
    6) correlation_summary.txt
    7) overlap_frac_summary.csv
    8) overlap_frac_summary.txt
    9) overlap_abs_summary.csv
    10) overlap_abs_summary.txt
    11) scatter_v3_vs_squidpy.png
    12) scatter_v3_vs_cellchat.png
    13) scatter_v3_vs_commot.png
    14) heatmap_four_methods.png
"""

import os
import argparse
import numpy as np
import pandas as pd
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
from scipy.stats import spearmanr, pearsonr


def clean_label(x: str) -> str:
    """
    Standardize cluster labels:
    - Strip quotation marks.
    - Convert CellChat labels such as C0 to 0.
    """
    x = str(x).strip().strip('"').strip("'")
    if x.startswith("C"):
        x = x[1:]
    return x


def cluster_sort_key(x):
    """
    Cluster labels are sorted numerically when possible:
    0,1,2,...,9,10,11,12
    instead of
    0,1,10,11,12,2,...
    """
    x = str(x)

    try:
        return (0, int(x))
    except ValueError:
        return (1, x)


def load_square_matrix(path: str) -> pd.DataFrame:
    """
    Read a square cluster-by-cluster matrix and standardize its row and column labels.
    """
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
    """
    Align all four matrices on their shared clusters.
    """
    common = sorted(
        set(v3.index).intersection(v3.columns)
        .intersection(sq.index).intersection(sq.columns)
        .intersection(cc.index).intersection(cc.columns)
        .intersection(cm.index).intersection(cm.columns),
        key=cluster_sort_key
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


def offdiag_values(mat: pd.DataFrame):
    """
    Extract all off-diagonal entries from both triangles to preserve directionality.
    Use these entries for correlation analysis.
    """
    arr = mat.values.astype(float)
    mask = ~np.eye(arr.shape[0], dtype=bool)
    vals = arr[mask]
    return vals


def directed_offdiag_pairs(mat: pd.DataFrame):
    """
    Extract all directed off-diagonal cluster pairs.

    IMPORTANT:
    cluster_i -> cluster_j and cluster_j -> cluster_i
    are treated as two different communication directions.

    For K clusters, the total number of directed
    off-diagonal pairs is:

        K * (K - 1)
    """
    pairs = []
    vals = []

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):

            if i == j:
                continue

            pairs.append(
                (str(mat.index[i]), str(mat.columns[j]))
            )

            vals.append(
                float(mat.iloc[i, j])
            )

    return pairs, np.asarray(vals, dtype=float)



def compute_correlation(anchor: pd.DataFrame, other: pd.DataFrame):
    """
    Compute Spearman and Pearson correlations across off-diagonal entries.
    """
    x = offdiag_values(anchor)
    y = offdiag_values(other)

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    sp_r, sp_p = spearmanr(x, y)
    pe_r, pe_p = pearsonr(x, y)
    return {
        "n_values": len(x),
        "spearman_r": sp_r,
        "spearman_p": sp_p,
        "pearson_r": pe_r,
        "pearson_p": pe_p,
    }


def topk_overlap_frac(anchor: pd.DataFrame, other: pd.DataFrame, frac: float):
    """
    Compare the strongest directed off-diagonal communication pairs using proportional top-k overlap.
    """
    pairs_a, vals_a = directed_offdiag_pairs(anchor)
    pairs_b, vals_b = directed_offdiag_pairs(other)

    n = len(vals_a)
    k = max(1, int(n * frac))

    idx_a = np.argsort(vals_a)[::-1][:k]
    idx_b = np.argsort(vals_b)[::-1][:k]

    set_a = {pairs_a[i] for i in idx_a}
    set_b = {pairs_b[i] for i in idx_b}

    inter = len(set_a & set_b)
    union = len(set_a | set_b)

    return {
        "mode": "fraction",
        "frac": frac,
        "k": k,
        "total_directed_edges": n,
        "anchor_edges": len(set_a),
        "other_edges": len(set_b),
        "intersection": inter,
        "overlap_rate_inter_over_anchor": inter / len(set_a) if len(set_a) > 0 else 0.0,
        "jaccard": inter / union if union > 0 else 0.0,
    }


def topk_overlap_abs(anchor: pd.DataFrame, other: pd.DataFrame, k: int):
    """
    Compare the strongest directed off-diagonal communication pairs using absolute top-k overlap.
    """
    pairs_a, vals_a = directed_offdiag_pairs(anchor)
    pairs_b, vals_b = directed_offdiag_pairs(other)

    n = len(vals_a)
    k = min(max(1, int(k)), n)

    idx_a = np.argsort(vals_a)[::-1][:k]
    idx_b = np.argsort(vals_b)[::-1][:k]

    set_a = {pairs_a[i] for i in idx_a}
    set_b = {pairs_b[i] for i in idx_b}

    inter = len(set_a & set_b)
    union = len(set_a | set_b)

    return {
        "mode": "absolute",
        "k": k,
        "total_directed_edges": n,
        "anchor_edges": len(set_a),
        "other_edges": len(set_b),
        "intersection": inter,
        "overlap_rate_inter_over_anchor": inter / len(set_a) if len(set_a) > 0 else 0.0,
        "jaccard": inter / union if union > 0 else 0.0,
    }


def plot_scatter(anchor: pd.DataFrame, other: pd.DataFrame, title: str, outpath: str):
    """
    Plot the off-diagonal entries.
    """
    x = offdiag_values(anchor)
    y = offdiag_values(other)

    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    sp_r, _ = spearmanr(x, y)

    plt.figure(figsize=(6, 5))
    plt.scatter(x, y, alpha=0.7, s=18)
    plt.xlabel("CommGraph-ST scores")
    plt.ylabel(title)
    plt.title(f"CommGraph-ST vs {title} | Spearman={sp_r:.3f}")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300, bbox_inches="tight")
    plt.savefig(outpath.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close()


def _prepare_heatmap_array(mat, log1p_heatmap=True):
    """
    Prepare matrix values for heatmap visualization.

    Each method keeps its own color scale because absolute
    communication scores are not directly comparable across
    different inference methods.
    """

    arr = mat.values.astype(float)

    if log1p_heatmap:

        if np.any(arr < 0):
            raise ValueError(
                "Negative values detected. "
                "log1p heatmap requires non-negative scores."
            )

        arr = np.log1p(arr)

    return arr


def _style_heatmap_axis(ax, common):
    """
    Unified publication-style heatmap axis.
    """

    n = len(common)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    ax.set_xticklabels(
        common,
        rotation=0,
        fontsize=9
    )

    ax.set_yticklabels(
        common,
        fontsize=9
    )

    ax.set_xlabel(
        "Receiver cluster",
        fontsize=11
    )

    ax.set_ylabel(
        "Sender cluster",
        fontsize=11
    )

    ax.tick_params(
        axis="both",
        width=0.8,
        length=3
    )


def plot_four_heatmaps(
    v3,
    sq,
    cc,
    cm,
    common,
    outpath,
    log1p_heatmap=True
):
    """
    Plot four communication heatmaps in a 2 × 2 layout.

    IMPORTANT:
    Each method uses its own color scale because score
    magnitudes are method-specific and should not be compared
    directly across methods.
    """

    mats = [
        v3,
        sq,
        cc,
        cm
    ]

    titles = [
        "CommGraph-ST",
        "Squidpy",
        "CellChat",
        "COMMOT"
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(10.5, 9.2)
    )

    axes = axes.ravel()

    for ax, mat, title in zip(
        axes,
        mats,
        titles
    ):

        arr = _prepare_heatmap_array(
            mat,
            log1p_heatmap=log1p_heatmap
        )

        im = ax.imshow(
            arr,
            cmap="viridis",
            aspect="equal",
            interpolation="nearest"
        )

        ax.set_title(
            title,
            fontsize=13,
            pad=8
        )

        _style_heatmap_axis(
            ax,
            common
        )

        cbar = fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.04
        )

        cbar.set_label(
            (
                "Log1p communication score"
                if log1p_heatmap
                else
                "Communication score"
            ),
            fontsize=10
        )

        cbar.ax.tick_params(
            labelsize=8,
            width=0.8
        )

    fig.subplots_adjust(
        left=0.08,
        right=0.96,
        bottom=0.08,
        top=0.95,
        wspace=0.30,
        hspace=0.28
    )

    fig.savefig(
        outpath,
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        outpath.replace(".png", ".pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)


def plot_single_heatmap(
    mat,
    common,
    title,
    outpath,
    log1p_heatmap=True
):
    """
    Plot one publication-style cluster-to-cluster
    communication heatmap.
    """

    arr = _prepare_heatmap_array(
        mat,
        log1p_heatmap=log1p_heatmap
    )

    fig, ax = plt.subplots(
        figsize=(5.6, 5.0)
    )

    im = ax.imshow(
        arr,
        cmap="viridis",
        aspect="equal",
        interpolation="nearest"
    )

    # Only keep the method name in the title.
    # The transformation is described by the colorbar.
    ax.set_title(
        title,
        fontsize=13,
        pad=8
    )

    _style_heatmap_axis(
        ax,
        common
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    cbar.set_label(
        (
            "Log1p communication score"
            if log1p_heatmap
            else
            "Communication score"
        ),
        fontsize=10
    )

    cbar.ax.tick_params(
        labelsize=9,
        width=0.8
    )

    fig.tight_layout()

    fig.savefig(
        outpath,
        dpi=600,
        bbox_inches="tight"
    )

    fig.savefig(
        outpath.replace(".png", ".pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3_matrix", required=True)
    parser.add_argument("--squidpy_matrix", required=True)
    parser.add_argument("--cellchat_matrix", required=True)
    parser.add_argument("--commot_matrix", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--topk_fracs", default="0.01,0.05,0.10,0.20,0.25,0.30")
    parser.add_argument("--topk_abs", default="3,5,10,20")
    parser.add_argument("--log1p_heatmap", type=int, default=1)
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

    print("=== Correlation analysis (off-diagonal) ===")
    corr_rows = []

    comparisons = {
        "Squidpy": sq,
        "CellChat": cc,
        "COMMOT": cm,
    }

    for method_name, method_mat in comparisons.items():
        stats = compute_correlation(v3, method_mat)
        stats["method"] = method_name
        corr_rows.append(stats)

    corr_df = pd.DataFrame(corr_rows)[
        ["method", "n_values", "spearman_r", "spearman_p", "pearson_r", "pearson_p"]
    ]
    corr_df.to_csv(os.path.join(args.outdir, "correlation_summary.csv"), index=False)

    with open(os.path.join(args.outdir, "correlation_summary.txt"), "w") as f:
        f.write(f"Common clusters ({len(common)}): {common}\n\n")
        for _, row in corr_df.iterrows():
            f.write(f"=== CommGraph-ST vs {row['method']} ===\n")
            f.write(f"n_values   = {int(row['n_values'])}\n")
            f.write(f"Spearman r = {row['spearman_r']:.4f}, p = {row['spearman_p']:.4e}\n")
            f.write(f"Pearson  r = {row['pearson_r']:.4f}, p = {row['pearson_p']:.4e}\n\n")

    print("=== Fractional Top-K overlap ===")
    frac_list = [float(x.strip()) for x in args.topk_fracs.split(",") if x.strip()]
    overlap_frac_rows = []

    for method_name, method_mat in comparisons.items():
        for frac in frac_list:
            stats = topk_overlap_frac(v3, method_mat, frac)
            stats["method"] = method_name
            overlap_frac_rows.append(stats)

    overlap_frac_df = pd.DataFrame(overlap_frac_rows)[
        [
            "method", "mode", "frac", "k", "total_directed_edges",
            "anchor_edges", "other_edges", "intersection",
            "overlap_rate_inter_over_anchor", "jaccard"
        ]
    ]
    overlap_frac_df.to_csv(os.path.join(args.outdir, "overlap_frac_summary.csv"), index=False)

    with open(os.path.join(args.outdir, "overlap_frac_summary.txt"), "w") as f:
        f.write(f"Common clusters ({len(common)}): {common}\n\n")
        for method_name in ["Squidpy", "CellChat", "COMMOT"]:
            f.write(f"=== CommGraph-ST vs {method_name} ===\n")
            sub = overlap_frac_df[overlap_frac_df["method"] == method_name]
            for _, row in sub.iterrows():
                f.write(f"Top {int(row['frac']*100)}% edges:\n")
                f.write(f"  total_directed_edges = {int(row['total_directed_edges'])}\n")
                f.write(f"  k = {int(row['k'])}\n")
                f.write(f"  intersection = {int(row['intersection'])}\n")
                f.write(f"  overlap_rate(inter/CommGraph-ST) = {row['overlap_rate_inter_over_anchor']:.4f}\n")
                f.write(f"  jaccard = {row['jaccard']:.4f}\n")
            f.write("\n")

    print("=== Absolute Top-K overlap ===")
    abs_list = [int(x.strip()) for x in args.topk_abs.split(",") if x.strip()]
    overlap_abs_rows = []

    for method_name, method_mat in comparisons.items():
        for k in abs_list:
            stats = topk_overlap_abs(v3, method_mat, k)
            stats["method"] = method_name
            overlap_abs_rows.append(stats)

    overlap_abs_df = pd.DataFrame(overlap_abs_rows)[
        [
            "method", "mode", "k", "total_directed_edges",
            "anchor_edges", "other_edges", "intersection",
            "overlap_rate_inter_over_anchor", "jaccard"
        ]
    ]
    overlap_abs_df.to_csv(os.path.join(args.outdir, "overlap_abs_summary.csv"), index=False)

    with open(os.path.join(args.outdir, "overlap_abs_summary.txt"), "w") as f:
        f.write(f"Common clusters ({len(common)}): {common}\n\n")
        for method_name in ["Squidpy", "CellChat", "COMMOT"]:
            f.write(f"=== CommGraph-ST vs {method_name} ===\n")
            sub = overlap_abs_df[overlap_abs_df["method"] == method_name]
            for _, row in sub.iterrows():
                f.write(f"Top {int(row['k'])} edges:\n")
                f.write(f"  total_directed_edges = {int(row['total_directed_edges'])}\n")
                f.write(f"  intersection = {int(row['intersection'])}\n")
                f.write(f"  overlap_rate(inter/CommGraph-ST) = {row['overlap_rate_inter_over_anchor']:.4f}\n")
                f.write(f"  jaccard = {row['jaccard']:.4f}\n")
            f.write("\n")

    print("=== Plot scatter figures ===")
    plot_scatter(v3, sq, "Squidpy", os.path.join(args.outdir, "scatter_v3_vs_squidpy.png"))
    plot_scatter(v3, cc, "CellChat", os.path.join(args.outdir, "scatter_v3_vs_cellchat.png"))
    plot_scatter(v3, cm, "COMMOT", os.path.join(args.outdir, "scatter_v3_vs_commot.png"))

    print("=== Plot four-method heatmap ===")
    plot_four_heatmaps(
        v3, sq, cc, cm, common,
        os.path.join(args.outdir, "heatmap_four_methods.png"),
        log1p_heatmap=bool(args.log1p_heatmap)
    )

    print("=== Plot separate heatmaps ===")
    plot_single_heatmap(
        v3, common, "CommGraph-ST",
        os.path.join(args.outdir, "heatmap_commgraph_st.png"),
        log1p_heatmap=bool(args.log1p_heatmap)
    )
    plot_single_heatmap(
        sq, common, "Squidpy",
        os.path.join(args.outdir, "heatmap_squidpy.png"),
        log1p_heatmap=bool(args.log1p_heatmap)
    )
    plot_single_heatmap(
        cc, common, "CellChat",
        os.path.join(args.outdir, "heatmap_cellchat.png"),
        log1p_heatmap=bool(args.log1p_heatmap)
    )
    plot_single_heatmap(
        cm, common, "COMMOT",
        os.path.join(args.outdir, "heatmap_commot.png"),
        log1p_heatmap=bool(args.log1p_heatmap)
    )

    print("✅ Four-method comparison finished.")
    print("Outputs saved to:", args.outdir)


if __name__ == "__main__":
    main()