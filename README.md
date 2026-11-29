# CommGraph-ST

CommGraph-ST is a joint spatial-expression graph framework for
interpretable cell-cell communication inference in spatial
transcriptomics.

The framework integrates pretrained transcriptomic representations,
spatial adjacency, and expression similarity to characterize
communication patterns supported by local tissue organization.

## Overview

CommGraph-ST consists of four major components.

1. Spatial transcriptomics preprocessing and Geneformer-based
   transcriptomic representation extraction.
2. Spatial and expression graph construction followed by weighted
   graph fusion.
3. Graph neural network representation learning and spatial
   domain identification.
4. Graph-constrained ligand-receptor communication inference
   and biological interpretation.

The graph fusion parameter alpha controls the relative contribution
of spatial information to the joint graph.

Communication scores are calculated using quantitative gene
expression and ligand-receptor interactions supported by
weighted graph edges.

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
├── examples/
├── docs/
├── environment.yml
└── requirements.txt
```

DLPFC uses the shared graph-learning workflow with reference-label
diagnostics.

## Installation

Use the exported Linux x86-64 environment from the repository root.

```bash
conda env create -f environment.yml
conda activate geneformer_env
```

The core workflow uses precomputed embeddings or graph artifacts. The
environment above is sufficient for the core entry points once the inputs
are prepared.

If you need to generate embeddings from raw data, install the matching
Geneformer 0.1.0 wheel after creating and activating the environment.
This step and the Geneformer-V2-316M checkpoint are needed for tokenization
and embedding extraction. See the
[optional embedding setup](docs/reproducibility_notes.md#optional-geneformer-embedding-preprocessing)
for the wheel, checkpoint, and recorded GPU requirements.

### R environments

The R comparison methods use separate environments.

| Method | R | Package | Matrix |
| --- | --- | --- | --- |
| CellChat | 4.3.3 | 1.6.1 | 1.6.5 |
| SpaTalk | 4.3.3 | 1.0 | 1.6.5 |
| Giotto | 4.5.3 | 4.2.3 | 1.7.6 |

See [environments/r_versions.tsv](environments/r_versions.tsv).

## Datasets

Seven publicly available spatial transcriptomics datasets
were used in the study.

| Dataset | Platform | Formal alpha |
| --- | --- | --- |
| Human breast cancer | Visium | 0.8 |
| DLPFC 151507 | Visium | 0.9 |
| PDAC1 | Visium | 0.3 |
| HGSOC P5 | Visium | 0.7 |
| Human lymph node | Visium | 0.7 |
| CosMx NSCLC TMA2 | CosMx | 0.7 |
| Human colorectal cancer | Visium | 0.5 |

The dataset-specific parameters are provided in
[configs/dataset_parameters.csv](configs/dataset_parameters.csv).

Data sources and input requirements are described in
[data/README.md](data/README.md).

The DLPFC formal configuration uses reference-label diagnostics.
Its unsupervised alpha selection is recorded separately in
[configs/DLPFC_evaluation.json](configs/DLPFC_evaluation.json).

## Usage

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

The joint graph and clustering entry point is
[scripts/graph_learning/search_alpha_visium_joint_union.py](scripts/graph_learning/search_alpha_visium_joint_union.py).
For graph-constrained communication inference, use:

```bash
python scripts/communication/run_commgraphst_allLR.py --help
```

See [the full workflow example](examples/README.md) for both commands
with their inputs and output paths.

For new datasets, supply the raw quantitative expression,
spatial coordinates, compatible Ensembl identifiers,
and a ligand-receptor interaction reference.

## Experiments

| Analysis | Location |
| --- | --- |
| Breast cancer comparison and stability | experiments/Visium_Human_Breast_Cancer |
| PDAC1 communication tracing | experiments/NYU_PDAC1_Vis |
| HGSOC biological validation | experiments/GSE211956_P5 |
| Lymph node interpretation and SpatialDM validation | experiments/V1_Human_Lymph_Node |
| CosMx comparison and spatial support | experiments/CosMx_NSCLC_TMA2 |
| CRC component ablation | experiments/CRC_Visium |

The repository includes the core algorithms and selected
scientifically relevant experimental implementations.

Publication-specific figure assembly and table-formatting
utilities are not included.

## Reproducibility

The repository contains verified implementations of the main
workflow and key experimental analyses.

The scope of completed numerical verification, unrecovered
historical auxiliary scripts, and remaining installation
limitations is described in
[docs/reproducibility_notes.md](docs/reproducibility_notes.md).

Large expression matrices, pretrained model weights,
and complete intermediate results are not distributed here.

## Citation

The formal bibliographic citation will be added when the
associated manuscript has publication information.

## License

The final source-code license will be specified before
public release. Third-party software, pretrained models,
and reference databases retain their respective licenses.
