# Reproducibility notes

The repository focuses on the core CommGraph-ST workflow and scientifically relevant experiments. Publication-specific plotting and table-formatting utilities are not included.

## Data acquisition and preparation

The study uses seven selected spatial transcriptomics datasets. Their source identifiers, prepared archive names, included file types, and suggested extraction directories are documented in [data/README.md](../data/README.md).

Download the required sample archives from [datasets-v1.0](https://github.com/YuBinLab-QUST/CommGraph-ST/releases/tag/datasets-v1.0) and check them against the Release manifest before extraction.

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

Geneformer is needed for Route B. In an independently created and activated core environment, use the upstream Hugging Face repository through the pinned downloader.

```bash
python scripts/reproducibility/prepare_geneformer.py source --directory external/Geneformer-source
python -m pip install --no-deps --no-build-isolation ./external/Geneformer-source
python scripts/reproducibility/prepare_geneformer.py model --directory models
```

The original build came from local source. The installed tokenizer, embedding extractor and dictionaries match the fixed source revision `04c2b2e84da7c0f385c3f9ad8f3ec24bab6650e5`. Model files at `1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5` match the archived checkpoint. The [artifact lock](../configs/geneformer_artifacts.json) lists SHA256 values, including token, median, Ensembl mapping and gene-name dictionaries. Add `--verify-only` against a previously downloaded directory. The installation command uses the packaging tools already in the recorded environment. The existing environment passed a two-spot tokenizer check and a standalone CPU model forward pass. Installation from scratch in a fresh Python environment remains unverified. [Pinned source](https://huggingface.co/ctheodoris/Geneformer/tree/04c2b2e84da7c0f385c3f9ad8f3ec24bab6650e5) [Pinned checkpoint](https://huggingface.co/ctheodoris/Geneformer/tree/1f7fbae4e469a5f4f1af8c111a529cfe1b3829f5/Geneformer-V2-316M)

Use `models/Geneformer-V2-316M`, tokenizer model version V2, and `--emb_layer -1` with the supplied extractor. Geneformer interprets this as the penultimate layer. The expected width is 1152. Keep the extractor's per-row spot IDs with the embedding array.

The pinned official extractor requires a CUDA-capable NVIDIA GPU with a driver compatible with the recorded CUDA 11.8 runtime. The pinned Geneformer library allocates CUDA tensors during extraction, including when the wrapper receives `--device cpu`. Select `--device auto` with CUDA visible. The historical breast cancer extraction used `--batch_size 1`. Route A can run on CPU with a prepared H5AD pair.

## Historical ligand-receptor reference

Use a separate Linux environment with R 4.3.3, Matrix 1.6-5, a working C++ toolchain, and the dependencies in the pinned CellChat DESCRIPTION. The clean environment used NMF 0.28, Biobase 2.62.0 and BiocManager 1.30.26. CellChat requires NMF 0.23.0 or later. Install these dependencies before building CellChat.

Use the fixed GitHub source archive and rebuild its native code on Linux. The archive includes Mach-O build artifacts, so pass `--preclean`. The direct archive URL also works around GitHub API rate limits. Run these commands from the repository root in the activated R environment. They use a separate writable R library and preserve the commit metadata required by the reconstruction script.

```bash
CELLCHAT_REV=e4f68625b074247d619c2e488d33970cc531e17c
CELLCHAT_STAGE="$PWD/external/cellchat-lr"
export R_LIBS_USER="$CELLCHAT_STAGE/library"
mkdir -p "$R_LIBS_USER"
ARCHIVE="$CELLCHAT_STAGE/CellChat-$CELLCHAT_REV.tar.gz"
curl --fail --location --output "$ARCHIVE" \
  "https://codeload.github.com/sqjin/CellChat/tar.gz/$CELLCHAT_REV" || exit 1
printf '%s  %s\n' c4ba472f86b08ba2857c1b997d6dc8edd2e7a9d67ca00814eb95a60ea23b8e7f "$ARCHIVE" | sha256sum -c - || exit 1
tar -xzf "$ARCHIVE" -C "$CELLCHAT_STAGE" || exit 1
CELLCHAT_SRC="$CELLCHAT_STAGE/CellChat-$CELLCHAT_REV"
sed -i '/^$/d' "$CELLCHAT_SRC/DESCRIPTION"
printf 'RemoteType: github\nRemoteHost: api.github.com\nRemoteRepo: CellChat\nRemoteUsername: sqjin\nRemoteRef: %s\nRemoteSha: %s\n' \
  "$CELLCHAT_REV" "$CELLCHAT_REV" >> "$CELLCHAT_SRC/DESCRIPTION"
R CMD INSTALL --preclean --library="$R_LIBS_USER" "$CELLCHAT_SRC" || exit 1
Rscript --vanilla scripts/reproducibility/rebuild_lr_reference.R data/references/lr_pairs_human.csv
```

The reconstruction script checks the installed revision, selects `ligand,receptor` from `CellChatDB.human$interaction`, and removes duplicate pairs in original source order. It verifies 1,938 records, 35,776 bytes, and SHA256 `1a079f8a6092beaa85eba2a8c2b6fab8a3c474a9fae0c989137e51691ea188c5` before saving. It requires `sha256sum` and a filesystem supporting hard links. A fresh R environment and the existing R environment both reproduced the historical CSV byte for byte.

The package at that revision declares GPL-3. Redistribution terms for the derivative CSV and its component data require confirmation. The reconstructed CSV is generated locally. Cite Jin et al., *Inference and analysis of cell-cell communication using CellChat* (2021). [Article](https://doi.org/10.1038/s41467-021-21246-9) [CellChat source](https://github.com/sqjin/CellChat/tree/e4f68625b074247d619c2e488d33970cc531e17c)

## Independent runtime verification

The breast cancer Route A completed on CPU using the recorded core environment and formal parameters. Observation IDs, coordinates, aligned counts, and spatial, expression and joint graph edges and weights matched the archived results exactly. GNN embeddings, Leiden labels and the communication matrix failed the numerical acceptance criteria. After label alignment, ARI was 0.7003, NMI was 0.8264 and CCC Pearson correlation was 0.8425.

HGSOC and corrected CosMx conversion outputs were checked against formal inputs. The CosMx FOV filtering check retained 468,417 edges and zero cross-FOV edges using the archived joint graph as input. Verification for the other six datasets covers selected entry points and intermediate outputs. Fresh Python installation, the full raw-data Route B and the complete comparison experiments remain unverified.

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
