# -*- coding: utf-8 -*-
"""
Purpose
    Build a joint graph at a fixed alpha (default: 0.0)
    using the existing spatial and expression graphs.
    This workflow uses the supplied alpha and requires no GNN training.

Purpose
    1) Read the spatial graph edges and weights.
    2) Read the expression graph edges and weights.
    3) Combine graphs over their edge union:
           w_joint = alpha * w_spatial + (1 - alpha) * w_expr
    4) Save:
           joint_edges_alphaX.npy
           joint_weights_alphaX.npy
           joint_graph_stats_alphaX.txt
    5) Use the results in downstream V3 stability experiments.

Inputs
    --spatial_edges:
        Spatial graph edge file with shape (2, E1)
    --spatial_weights:
        Spatial graph weight file with shape (E1,)
    --expr_edges:
        Expression graph edge file with shape (2, E2)
    --expr_weights:
        Expression graph weight file with shape (E2,)
    --alpha:
        Weight of the spatial graph in the joint graph, defaulting to 0.0
    --outdir:
        Output directory

Outputs
    1) joint_edges_alpha0_0.npy
    2) joint_weights_alpha0_0.npy
    3) joint_graph_stats_alpha0_0.txt
"""

import os
import argparse
import numpy as np


def load_graph(edges_path, weights_path):
    edge_index = np.load(edges_path)
    edge_weight = np.load(weights_path)

    if edge_index.shape[0] != 2:
        raise ValueError(f"Expected edge_index with shape (2, E), got {edge_index.shape}")

    if edge_index.shape[1] != edge_weight.shape[0]:
        raise ValueError(
            f"Edge/weight size mismatch: edge_index={edge_index.shape}, edge_weight={edge_weight.shape}"
        )

    return edge_index, edge_weight


def normalize_weights(w):
    w = w.astype(np.float64)
    w_min = w.min()
    w_max = w.max()
    if np.isclose(w_max, w_min):
        return np.zeros_like(w, dtype=np.float32)
    w = (w - w_min) / (w_max - w_min + 1e-12)
    return w.astype(np.float32)


def build_edge_dict(edge_index, edge_weight):
    """
    key = (src, dst), value = weight
    For duplicate edges, retain the maximum weight.
    """
    edge_dict = {}
    for k in range(edge_index.shape[1]):
        src = int(edge_index[0, k])
        dst = int(edge_index[1, k])
        w = float(edge_weight[k])
        key = (src, dst)

        if key in edge_dict:
            if w > edge_dict[key]:
                edge_dict[key] = w
        else:
            edge_dict[key] = w
    return edge_dict


def build_joint_union_graph(edge_s, w_s, edge_e, w_e, alpha):
    """
    Build the joint graph over the union of edges:
        w_joint = alpha * w_spatial + (1 - alpha) * w_expr
    """
    spatial_dict = build_edge_dict(edge_s, w_s)
    expr_dict = build_edge_dict(edge_e, w_e)

    spatial_keys = set(spatial_dict.keys())
    expr_keys = set(expr_dict.keys())

    union_keys = spatial_keys | expr_keys
    shared_keys = spatial_keys & expr_keys
    spatial_only = spatial_keys - expr_keys
    expr_only = expr_keys - spatial_keys

    union_keys = sorted(union_keys)

    src_list = []
    dst_list = []
    joint_w_list = []

    for key in union_keys:
        ws = spatial_dict.get(key, 0.0)
        we = expr_dict.get(key, 0.0)
        wj = alpha * ws + (1.0 - alpha) * we

        src_list.append(key[0])
        dst_list.append(key[1])
        joint_w_list.append(wj)

    joint_edge_index = np.vstack([src_list, dst_list]).astype(np.int64)
    joint_weight = np.array(joint_w_list, dtype=np.float32)

    stats = {
        "n_spatial_edges_raw": int(edge_s.shape[1]),
        "n_expr_edges_raw": int(edge_e.shape[1]),
        "n_spatial_unique": len(spatial_keys),
        "n_expr_unique": len(expr_keys),
        "n_shared": len(shared_keys),
        "n_spatial_only": len(spatial_only),
        "n_expr_only": len(expr_only),
        "n_union": len(union_keys),
    }

    return joint_edge_index, joint_weight, stats


def write_stats(stats, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for k, v in stats.items():
            f.write(f"{k}\t{v}\n")


def alpha_to_str(alpha: float) -> str:
    return str(alpha).replace(".", "_")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spatial_edges", required=True)
    parser.add_argument("--spatial_weights", required=True)
    parser.add_argument("--expr_edges", required=True)
    parser.add_argument("--expr_weights", required=True)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=== Load spatial graph ===")
    edge_s, w_s = load_graph(args.spatial_edges, args.spatial_weights)
    w_s = normalize_weights(w_s)
    print("Spatial edges:", edge_s.shape, "weights:", w_s.shape)

    print("=== Load expression graph ===")
    edge_e, w_e = load_graph(args.expr_edges, args.expr_weights)
    w_e = normalize_weights(w_e)
    print("Expr edges:", edge_e.shape, "weights:", w_e.shape)

    print(f"=== Build joint graph with alpha={args.alpha} ===")
    joint_edge_index, joint_weight, stats = build_joint_union_graph(
        edge_s=edge_s,
        w_s=w_s,
        edge_e=edge_e,
        w_e=w_e,
        alpha=args.alpha
    )

    alpha_str = alpha_to_str(args.alpha)

    edge_path = os.path.join(args.outdir, f"joint_edges_alpha{alpha_str}.npy")
    weight_path = os.path.join(args.outdir, f"joint_weights_alpha{alpha_str}.npy")
    stats_path = os.path.join(args.outdir, f"joint_graph_stats_alpha{alpha_str}.txt")

    np.save(edge_path, joint_edge_index)
    np.save(weight_path, joint_weight)
    write_stats(stats, stats_path)

    print("Saved:", edge_path, joint_edge_index.shape)
    print("Saved:", weight_path, joint_weight.shape)
    print("Saved:", stats_path)
    print("✅ Joint graph fixed-alpha build finished.")


if __name__ == "__main__":
    main()