#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This workflow supports non-10x datasets.
File: 04_extract_geneformer_embedding_official.py

Purpose
-------
Use Geneformer's official EmbExtractor to extract an embedding per spot or cell from the tokenized dataset.
This script supersedes extract_layer12_embedding_visium_hvg.py.

Embedding extraction and output conventions:
- Write an .npy array with shape (n_spots, hidden_size).
- Mean-pool the contextual embeddings across tokens.
- Use Geneformer's official layer indexing.
- Default to emb_layer=-1, the penultimate layer.
- Set max_ncells=None to include all observations beyond the official default cap of 1,000.
- Save spot IDs in embedding row order.

Inputs
------
--dataset: <prefix>.dataset from step 03
--model_dir: Geneformer model directory
--outdir: Output directory
--prefix: Output prefix

Outputs
-------
<outdir>/<prefix>.csv                         Official EmbExtractor output
<outdir>/<prefix>_embedding.npy               CommGraph-ST embedding
<outdir>/<prefix>_barcodes.txt                IDs in embedding row order
<outdir>/<prefix>_embedding_info.json
"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument(
        "--model_dir",
        required=True,
        help="Path to the local Geneformer pretrained model directory.",
    )
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--model_version", default="V2", choices=["V1", "V2"])
    parser.add_argument(
        "--emb_layer",
        type=int,
        default=-1,
        help="Geneformer convention: -1=second-to-last, 0=last.",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu"],
        help="auto uses normal PyTorch device selection; cpu hides CUDA before import.",
    )
    parser.add_argument("--token_dictionary_file", default=None)
    args = parser.parse_args()

    # For explicit CPU mode, hide CUDA devices before importing Geneformer or PyTorch.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import numpy as np
    import pandas as pd
    from geneformer import EmbExtractor

    dataset_path = Path(args.dataset).resolve()
    model_dir = Path(args.model_dir).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)
    if not model_dir.exists():
        raise FileNotFoundError(model_dir)

    config_path = model_dir / "config.json"
    model_config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            model_config = json.load(f)

    print("======================================")
    print("Official Geneformer embedding extraction")
    print("Dataset      :", dataset_path)
    print("Model dir    :", model_dir)
    print("Outdir       :", outdir)
    print("Prefix       :", args.prefix)
    print("Model version:", args.model_version)
    print("emb_layer    :", args.emb_layer)
    print("Pooling      : cell / mean_pool")
    print("max_ncells   : None (all observations)")
    print("Batch size   :", args.batch_size)
    print("nproc        :", args.nproc)
    print("Device mode  :", args.device)
    if model_config:
        print("hidden_size  :", model_config.get("hidden_size"))
        print("num_layers   :", model_config.get("num_hidden_layers"))
        print("vocab_size   :", model_config.get("vocab_size"))
    print("======================================")

    kwargs = dict(
        model_type="Pretrained",
        emb_mode="cell",
        cell_emb_style="mean_pool",
        filter_data=None,
        max_ncells=None,
        emb_layer=args.emb_layer,
        emb_label=["spot_id"],
        labels_to_plot=None,
        forward_batch_size=args.batch_size,
        nproc=args.nproc,
        summary_stat=None,
        save_tdigest=False,
        model_version=args.model_version,
    )
    if args.token_dictionary_file:
        kwargs["token_dictionary_file"] = args.token_dictionary_file

    embex = EmbExtractor(**kwargs)

    try:
        embs_df = embex.extract_embs(
            model_directory=str(model_dir),
            input_data_file=str(dataset_path),
            output_directory=str(outdir),
            output_prefix=args.prefix,
            output_torch_embs=False,
        )
    except Exception as e:
        msg = str(e).lower()
        if "out of memory" in msg or ("cuda" in msg and "memory" in msg):
            print("\nGPU memory error detected.")
            print("Rerun this script with: --device cpu")
        raise

    if not isinstance(embs_df, pd.DataFrame):
        raise TypeError(f"EmbExtractor returned {type(embs_df)}, expected DataFrame.")
    from datasets import load_from_disk

    token_ds = load_from_disk(str(dataset_path))

    if "spot_id" not in token_ds.column_names:
        raise ValueError(
            "Tokenized dataset does not contain spot_id."
        )

    # Preserve the official EmbExtractor embedding row order.
    # Barcode order must match the embedding DataFrame exactly.
    if "spot_id" not in embs_df.columns:
        raise ValueError("EmbExtractor output is missing spot_id.")

    if embs_df["spot_id"].isna().any():
        raise ValueError("Missing spot_id in embedding output.")

    barcodes = embs_df["spot_id"].astype(str).tolist()
    token_ids = [str(x) for x in token_ds["spot_id"]]

    if len(token_ids) != len(set(token_ids)):
        raise ValueError("Duplicate spot_id in tokenized dataset.")

    if len(barcodes) != len(token_ids) or set(barcodes) != set(token_ids):
        raise ValueError(
            "Embedding spot IDs do not match tokenized dataset IDs."
        )

    print("Embedding/barcode alignment: PASS")
    print("Aligned observations:", len(barcodes))

    if len(barcodes) != len(embs_df):
        raise ValueError(
            f"Embedding rows {len(embs_df)} != barcode count {len(barcodes)}"
        )
    if len(barcodes) != len(set(barcodes)):
        raise ValueError("Duplicate spot_id values in embedding output.")

    embedding_cols = [c for c in embs_df.columns if c != "spot_id"]
    if not embedding_cols:
        raise ValueError("No embedding columns found.")
    embedding = embs_df[embedding_cols].to_numpy(dtype=np.float32, copy=True)

    hidden_size = model_config.get("hidden_size")
    if hidden_size is not None and embedding.shape[1] != int(hidden_size):
        raise ValueError(
            f"Embedding dim {embedding.shape[1]} != model hidden_size {hidden_size}."
        )

    embedding_path = outdir / f"{args.prefix}_embedding.npy"
    barcode_path = outdir / f"{args.prefix}_barcodes.txt"
    info_path = outdir / f"{args.prefix}_embedding_info.json"

    np.save(embedding_path, embedding)
    with open(barcode_path, "w", encoding="utf-8") as f:
        for bc in barcodes:
            f.write(bc + "\n")

    info = {
        "dataset": str(dataset_path),
        "model_dir": str(model_dir),
        "model_version": args.model_version,
        "emb_mode": "cell",
        "cell_emb_style": "mean_pool",
        "emb_layer": args.emb_layer,
        "n_observations": int(embedding.shape[0]),
        "embedding_dim": int(embedding.shape[1]),
        "max_ncells": None,
        "forward_batch_size": args.batch_size,
        "nproc": args.nproc,
        "device_mode": args.device,
    }
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("Final embedding shape:", embedding.shape)
    print("Saved embedding ->", embedding_path)
    print("Saved barcodes  ->", barcode_path)
    print("Saved info      ->", info_path)


if __name__ == "__main__":
    main()
