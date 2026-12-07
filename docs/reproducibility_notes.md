# Reproducibility notes

The repository focuses on the core CommGraph-ST workflow and scientifically relevant experiments. Publication-specific plotting and table-formatting utilities are not included.

## Data acquisition and preparation

The study uses seven selected spatial transcriptomics datasets. Their source identifiers, prepared archive names, included file types, and suggested extraction directories are documented in [data/README.md](../data/README.md).

The selected input bundles are intended to be distributed as GitHub Release assets rather than as files committed to the Git history. Download the required ZIP archive from the repository's Releases section and extract it into the corresponding local `data/` directory before running the relevant workflow.

The bundles contain selected samples used in the study, not the complete collections from the original public studies. For the three 10x Genomics datasets, the exact original download release identifiers remain to be documented. GEO accession and GSM identifiers are recorded for PDAC1, HGSOC P5, and CosMx NSCLC TMA2.

Some bundles contain a nested spatial archive. Extract the nested archive when the relevant preprocessing script requires its individual spatial files. Keep the original downloaded ZIP files unchanged.

## Core environment

The Linux x86-64 environment was exported from the server's `geneformer_env` with `conda env export -n geneformer_env --no-builds`. The repository uses this snapshot for the core workflow and keeps the Geneformer package as an optional embedding dependency.

| Component | Recorded version |
| --- | --- |
| Python | 3.10.19 |
| PyTorch | 2.4.1+cu118 |
| Transformers | 4.56.0 |
| PyTorch Geometric | 2.7.0 |
| CUDA runtime | 11.8 (`nvidia-cuda-runtime-cu11` 11.8.89) |

GPU runs require a CUDA-capable NVIDIA GPU and a driver compatible with the CUDA 11.8 wheels. The recorded system used a GeForce RTX 3090 with 24 GiB of GPU memory and NVIDIA driver 535.230.02. Minimum VRAM depends on the dataset and workflow.

From the repository root:

```bash
conda env create -f environment.yml
conda activate geneformer_env
```

To run joint graph learning, start with a graph-learning AnnData or build one from a precomputed embedding array, its ordered barcodes, and raw AnnData using `scripts/geneformer/05_build_anndata_geneformer.py`. To run CCC inference directly, provide graph-aligned expression with cluster labels, graph edge and weight arrays, and an LR reference CSV.

A fresh installation of the core environment has not yet been verified. The recorded package versions describe the existing research environment and should not be interpreted as a guarantee that every platform will reproduce the same installation without adjustment.

## Optional Geneformer embedding preprocessing

Install the matching Geneformer 0.1.0 wheel only if you will run `scripts/geneformer/03_tokenize_geneformer_official.py` or `scripts/geneformer/04_extract_geneformer_embedding_official_v2.py`.

The study installed this version from local source and its upstream revision remains unconfirmed. If you have the matching wheel, install it from the activated environment:

```bash
python -m pip install --no-deps /path/to/geneformer-0.1.0-py3-none-any.whl
```

Replace the example path and filename with the actual wheel. The core environment retains the dependencies declared by the recorded build. For embedding extraction, also supply the matching Geneformer-V2-316M checkpoint and model configuration via the model directory argument. The study uses the second-to-last embedding layer.

## DLPFC

The alpha sensitivity metric is the mean, across the seven reference cortical layers, of the largest predicted-cluster fraction within each reference layer.

All 11 historical alpha values were numerically verified.

Final domain purity is a different metric. It is the mean of the dominant reference-layer fractions across predicted clusters.

The formal alpha of 0.9 was selected using reference-label diagnostics. The unsupervised selection was 0.4.

## SpaTalk

Native inference scripts are included. The original standalone cross-FOV aggregation source has not been recovered.

The historical aggregation uses directed cell-pair support-weighted LR scores across FOVs, with missing detections contributing zero to the numerator and eligible support retained in the denominator.

The LR weighted sums, total support, weighted-mean scores, 56 off-diagonal cluster-pair scores, and final communication matrix were numerically verified against the archived results.

This verification does not establish complete reproduction from the individual native FOV files.

## Other historical auxiliary analyses

Breast cancer spatial-support normalization and BH-FDR results were independently verified. The original random-set generation source was not recovered and the sampling was not rerun.

CRC core frontend and backend ablation implementations are included. The historical auxiliary aggregation source was not recovered.

COMMOT stability statistics were reproduced from archived matrices. Native stability inference was not rerun.

## Comparison methods

The export also records Python comparison packages present on the server. SpatialDM 0.3.1 was installed from [StatBiomed/SpatialDM at revision 9b0f559](https://github.com/StatBiomed/SpatialDM/tree/9b0f559dfd152c361fdd311b129cda84692349f3).

The R comparison method versions are recorded in [the R version table](../environments/r_versions.tsv). The R comparison methods use separate environments and are not installed by the core `environment.yml`.
