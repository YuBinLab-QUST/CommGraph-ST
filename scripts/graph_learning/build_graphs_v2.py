import numpy as np
import scanpy as sc
from sklearn.neighbors import NearestNeighbors
import argparse
import os


def load_anndata(adata_path):
    """Load AnnData and detect the embeddings and spatial coordinates."""
    print(f"\n=== Loading AnnData: {adata_path} ===")
    adata = sc.read_h5ad(adata_path)

    # --- extract embedding from adata.X ---
    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X)
    print(f"Embedding shape = {X.shape}")

    # --- extract spatial coords ---
    if "x" in adata.obs.columns and "y" in adata.obs.columns:
        coords = adata.obs[["x", "y"]].to_numpy()
        print("Found coords in obs['x'], obs['y']")
    elif "spatial" in adata.obsm.keys():
        coords = adata.obsm["spatial"][:, :2]
        print("Found coords in obsm['spatial']")
    else:
        raise ValueError("❌ No spatial coordinates in obs['x','y'] or obsm['spatial'].")

    print(f"Coords shape = {coords.shape}\n")

    return X, coords


def build_knn_graph(data, k, metric="euclidean"):
    """Construct a kNN graph with distance-based weights."""
    print(f"Building kNN graph: k={k}, metric={metric} ...")

    nbrs = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(data)
    dist, idx = nbrs.kneighbors(data)

    # remove self loop
    idx = idx[:, 1:]
    dist = dist[:, 1:]

    src = []
    dst = []
    weights = []

    for i in range(idx.shape[0]):
        for j, d in zip(idx[i], dist[i]):
            src.append(i)
            dst.append(j)
            weights.append(1.0 / (d + 1e-6))

            # undirected graph
            src.append(j)
            dst.append(i)
            weights.append(1.0 / (d + 1e-6))

    edge_index = np.vstack([src, dst])
    edge_weight = np.array(weights, dtype=np.float32)

    print(f"Graph edges = {edge_index.shape[1]}")
    return edge_index, edge_weight


def save_graph(edge_index, edge_weight, out_prefix):
    np.save(out_prefix + "_edges.npy", edge_index)
    np.save(out_prefix + "_weights.npy", edge_weight)
    print(f"Saved: {out_prefix}_edges.npy  ({edge_index.shape})")
    print(f"Saved: {out_prefix}_weights.npy  ({edge_weight.shape})\n")


def main(args):
    X, coords = load_anndata(args.adata)
    os.makedirs(args.outdir, exist_ok=True)

    # ----------------------
    # Spatial graph only
    # ----------------------
    if args.mode in ("spatial", "both"):
        print("=== Constructing spatial graph ===")
        ei_s, ew_s = build_knn_graph(coords, k=args.k_spatial, metric="euclidean")
        save_graph(ei_s, ew_s, os.path.join(args.outdir, f"spatial_k{args.k_spatial}"))

    # ----------------------
    # Expression graph only
    # ----------------------
    if args.mode in ("expr", "both"):
        print("=== Constructing expression graph ===")
        ei_e, ew_e = build_knn_graph(X, k=args.k_expr, metric="cosine")
        save_graph(ei_e, ew_e, os.path.join(args.outdir, f"expr_k{args.k_expr}"))

    print("=== Done ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--adata", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="graphs_v2")

    parser.add_argument("--mode", type=str, default="both",
                        choices=["expr", "spatial", "both"],
                        help="Graph type to build")

    parser.add_argument("--k_spatial", type=int, default=8)
    parser.add_argument("--k_expr", type=int, default=8)

    args = parser.parse_args()
    main(args)
