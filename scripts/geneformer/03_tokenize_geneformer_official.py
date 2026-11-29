#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
File: 03_tokenize_geneformer_official.py

Purpose
-------
Use Geneformer's official TranscriptomeTokenizer for rank-value encoding of spatial spots or cells.
The official tokenizer supersedes manual rank generation in generate_tokens_visium.py.

Convert one input H5AD to one tokenized dataset.
The official tokenizer handles token IDs, gene median scaling, Ensembl mapping, special tokens, and truncation.

Inputs
------
--input_h5ad: Raw-count H5AD from step 02
--outdir: Output directory for the tokenized dataset
--prefix: Output prefix

Outputs
-------
<outdir>/<prefix>.dataset
<outdir>/<prefix>.barcodes.txt
<outdir>/<prefix>.tokenizer_info.json
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
from datasets import load_from_disk
from geneformer import TranscriptomeTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_h5ad", "--input", dest="input_h5ad", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--model_version", default="V2", choices=["V1", "V2"])
    parser.add_argument("--nproc", type=int, default=8)
    parser.add_argument("--chunk_size", type=int, default=512)
    parser.add_argument("--gene_median_file", default=None)
    parser.add_argument("--token_dictionary_file", default=None)
    parser.add_argument("--gene_mapping_file", default=None)
    args = parser.parse_args()

    input_path = Path(args.input_h5ad).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if not input_path.exists():
        raise FileNotFoundError(input_path)

    model_input_size = 4096 if args.model_version == "V2" else 2048
    special_token = args.model_version == "V2"

    kwargs = dict(
        custom_attr_name_dict={"spot_id": "spot_id"},
        nproc=args.nproc,
        chunk_size=args.chunk_size,
        model_input_size=model_input_size,
        special_token=special_token,
        collapse_gene_ids=True,
        use_h5ad_index=False,
        keep_counts=False,
        model_version=args.model_version,
    )
    if args.gene_median_file:
        kwargs["gene_median_file"] = Path(args.gene_median_file)
    if args.token_dictionary_file:
        kwargs["token_dictionary_file"] = Path(args.token_dictionary_file)
    if args.gene_mapping_file:
        kwargs["gene_mapping_file"] = Path(args.gene_mapping_file)

    print("======================================")
    print("Official Geneformer tokenization")
    print("Input h5ad       :", input_path)
    print("Output directory :", outdir)
    print("Prefix           :", args.prefix)
    print("Model version    :", args.model_version)
    print("Model input size :", model_input_size)
    print("Special token    :", special_token)
    print("nproc            :", args.nproc)
    print("======================================")

    tk = TranscriptomeTokenizer(**kwargs)

    # tokenize_data accepts a directory, so isolate the input H5AD
    # in a temporary directory to avoid tokenizing other H5AD files.
    with tempfile.TemporaryDirectory(
        prefix=f".{args.prefix}_geneformer_input_", dir=str(outdir)
    ) as tmpdir:
        tmpdir = Path(tmpdir)
        staged = tmpdir / input_path.name
        try:
            os.symlink(input_path, staged)
        except OSError:
            import shutil
            print("Symlink unavailable; copying input h5ad to temporary directory.")
            shutil.copy2(input_path, staged)

        tk.tokenize_data(
            data_directory=tmpdir,
            output_directory=outdir,
            output_prefix=args.prefix,
            file_format="h5ad",
            input_identifier=input_path.stem,
            use_generator=False,
        )

    dataset_path = outdir / f"{args.prefix}.dataset"
    if not dataset_path.exists():
        raise FileNotFoundError(f"Expected dataset was not created: {dataset_path}")

    ds = load_from_disk(str(dataset_path))
    print("Tokenized dataset:", ds)
    print("Features:", ds.features)
    if "spot_id" not in ds.column_names:
        raise ValueError("Tokenized dataset does not contain spot_id.")

    barcodes = [str(x) for x in ds["spot_id"]]
    if len(barcodes) != len(set(barcodes)):
        raise ValueError("Duplicate spot_id values in tokenized dataset.")

    barcode_path = outdir / f"{args.prefix}.barcodes.txt"
    with open(barcode_path, "w", encoding="utf-8") as f:
        for bc in barcodes:
            f.write(bc + "\n")

    lengths = ds["length"] if "length" in ds.column_names else None
    info = {
        "input_h5ad": str(input_path),
        "dataset_path": str(dataset_path),
        "n_observations": len(ds),
        "model_version": args.model_version,
        "model_input_size": model_input_size,
        "special_token": special_token,
        "nproc": args.nproc,
    }
    if lengths is not None and len(lengths) > 0:
        info["token_length_min"] = int(min(lengths))
        info["token_length_max"] = int(max(lengths))
        info["token_length_mean"] = float(sum(lengths) / len(lengths))

    info_path = outdir / f"{args.prefix}.tokenizer_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print("Saved dataset  ->", dataset_path)
    print("Saved barcodes ->", barcode_path)
    print("Saved info     ->", info_path)


if __name__ == "__main__":
    main()
