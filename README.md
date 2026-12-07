# CommGraph-ST

CommGraph-ST is a joint spatial-expression graph framework for interpretable cell-cell communication inference in spatial transcriptomics.

The framework integrates pretrained transcriptomic representations, spatial adjacency, and expression similarity to characterize communication patterns supported by local tissue organization.

## Overview

CommGraph-ST consists of four major components.

1. Spatial transcriptomics preprocessing and Geneformer-based transcriptomic representation extraction.
2. Spatial and expression graph construction followed by weighted graph fusion.
3. Graph neural network representation learning and spatial domain identification.
4. Graph-constrained ligand-receptor communication inference and biological interpretation.

The graph fusion parameter `alpha` controls the relative contribution of spatial information to the joint graph. Communication scores are calculated using quantitative gene expression and ligand-receptor interactions supported by weighted graph edges.

## Repository structure

```text
CommGraph-ST/
├── scripts/
│   ├── preprocessing/
│   ├── geneformer/
│   ├── graph_learning/
│   ├── communication/
│   └── analysis/
├── experiments/
│   ├── Visium_Human_Breast_Cancer/
│   ├── NYU_PDAC1_Vis/
│   ├── GSE211956_P5/
│   ├── V1_Human_Lymph_Node/
│   ├── CosMx_NSCLC_TMA2/
│   └── CRC_Visium/
├── configs/
├── environments/
├── data/
│   └── README.md
├── examples/
├── docs/
├── environment.yml
└── requirements.txt
```

DLPFC uses the shared graph-learning workflow with reference-label diagnostics.

## Installation

The core Python environment was exported from the Linux x86-64 `geneformer_env` environment.

```bash
conda env create -f environment.yml
conda activate geneformer_env
```

The core workflow uses precomputed embeddings or graph artifacts. The environment above is intended for the core graph-learning and communication-inference entry points once the required inputs have been prepared.

Geneformer is an optional dependency for users who need to generate transcriptomic embeddings from raw expression data. If required, install Geneformer 0.1.0 from the pinned upstream source after creating and activating the environment. Embedding extraction with the fixed Geneformer-V2-316M checkpoint requires a CUDA-capable NVIDIA GPU with a compatible driver. See the [optional Geneformer setup](docs/reproducibility_notes.md#optional-geneformer-embedding-preprocessing).

The R comparison methods use separate R environments and are not installed by `environment.yml`. Their recorded versions are listed in [environments/r_versions.tsv](environments/r_versions.tsv).

## Datasets

Seven publicly available spatial transcriptomics datasets were used in the study.

| Dataset | Platform | Formal alpha |
| --- | --- | ---: |
| Human breast cancer | Visium | 0.8 |
| DLPFC 151507 | Visium | 0.9 |
| PDAC1 | Visium | 0.3 |
| HGSOC P5 | Visium | 0.7 |
| Human lymph node | Visium | 0.7 |
| CosMx NSCLC TMA2 | CosMx | 0.7 |
| Human colorectal cancer | Visium | 0.5 |

The dataset-specific parameters are provided in [configs/dataset_parameters.csv](configs/dataset_parameters.csv). The DLPFC formal configuration uses reference-label diagnostics. Its unsupervised alpha selection is recorded separately in [configs/DLPFC_evaluation.json](configs/DLPFC_evaluation.json).

Selected sample-level input bundles have been prepared for distribution as GitHub Release assets rather than being committed to the Git history. The seven archive names, sample identifiers, source information, and extraction instructions are documented in [data/README.md](data/README.md). Download the archives, manifest and checksums from [datasets-v1.0](https://github.com/YuBinLab-QUST/CommGraph-ST/releases/tag/datasets-v1.0).

## Usage

- [Route A](examples/README.md#route-a-precomputed-inputs) starts with the graph-learning H5AD and its matching quantitative expression H5AD. This route requires access to the historical artifacts or equivalent verified inputs. The raw-data Release contains seven raw bundles.
- [Route B](examples/README.md#route-b-release-inputs) starts with those bundles and uses pinned Geneformer source and model revisions. Historical CosMx selection files are still pending distribution clearance.
- Both routes use the [historical LR reconstruction](docs/reproducibility_notes.md#historical-ligand-receptor-reference).

The breast cancer core workflow ran on CPU from precomputed inputs through communication inference. Graph construction matched the historical outputs exactly, while the GNN, clustering and communication results failed numerical acceptance. The historical LR reference was rebuilt byte for byte. Fresh Python installation and the full raw-data workflow remain unverified.

The main workflow follows the order below.

```text
Raw spatial expression
        |
        v
Geneformer input preparation
        |
        v
Official Geneformer tokenization and embedding extraction
        |
        v
Spatial and expression graph construction
        |
        v
Joint graph learning and clustering
        |
        v
Graph-aligned quantitative expression
        |
        v
Ligand-receptor communication inference
```

The joint graph and clustering entry point is [scripts/graph_learning/search_alpha_visium_joint_union.py](scripts/graph_learning/search_alpha_visium_joint_union.py).

For graph-constrained communication inference, use:

```bash
python scripts/communication/run_commgraphst_allLR.py --help
```

See [examples/README.md](examples/README.md) for the main commands, required inputs, and output locations.

For new datasets, supply raw quantitative expression, spatial coordinates, compatible Ensembl identifiers, and a ligand-receptor interaction reference.

## Experiments

| Analysis | Location |
| --- | --- |
| Breast cancer comparison and stability | `experiments/Visium_Human_Breast_Cancer` |
| PDAC1 communication tracing | `experiments/NYU_PDAC1_Vis` |
| HGSOC biological validation | `experiments/GSE211956_P5` |
| Lymph node interpretation and SpatialDM validation | `experiments/V1_Human_Lymph_Node` |
| CosMx comparison and spatial support | `experiments/CosMx_NSCLC_TMA2` |
| CRC component ablation | `experiments/CRC_Visium` |

The repository includes the core algorithms and selected scientifically relevant experimental implementations. Publication-specific figure assembly and table-formatting utilities are not included.

## Reproducibility

The repository contains the core workflow and selected experimental implementations. The scope of completed numerical verification, unrecovered historical auxiliary scripts, and remaining installation limitations is described in [docs/reproducibility_notes.md](docs/reproducibility_notes.md).

The selected raw input bundles are distributed separately as Release assets. Full original study collections, pretrained model weights, and complete intermediate results are not included.

## Code availability

The source code for CommGraph-ST is maintained in this repository. The repository URL should be cited in the manuscript's Code availability statement after the public repository and data release are available.

## Citation

The formal bibliographic citation will be added when the associated manuscript has publication information.

## License

The final source-code license will be specified before public release. Third-party software, pretrained models, and reference databases retain their respective licenses.
