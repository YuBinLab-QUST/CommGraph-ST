# Data preparation

Raw datasets and large intermediate files are not stored
in the repository.

## Public spatial transcriptomics datasets

| Dataset | Source | Sample identifier |
| --- | --- | --- |
| Human breast cancer | [10x Genomics](https://www.10xgenomics.com/datasets) | Visium human breast cancer |
| Human colorectal cancer | [10x Genomics](https://www.10xgenomics.com/datasets) | Visium human colorectal cancer |
| Human lymph node | [10x Genomics](https://www.10xgenomics.com/datasets) | V1 Human Lymph Node |
| DLPFC | spatialLIBD | 151507 |
| PDAC1 | [GSE203612](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE203612) | GSM6177618 |
| HGSOC P5 | [GSE211956](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE211956) | GSM6506114 |
| CosMx NSCLC TMA2 | [GSE299786](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299786) | GSM9046089 |

The exact download release identifiers for the three 10x datasets
remain to be documented.

## Input requirements

The preprocessing workflow accepts a 10x HDF5 count matrix
or an existing AnnData H5AD file.

For 10x datasets, provide the expression count matrix and
the corresponding spatial coordinate file.

For existing H5AD files, provide quantitative expression
and valid spatial coordinates in `obsm["spatial"]`.

The input must contain unique observation identifiers.

Geneformer requires compatible Ensembl gene identifiers
in `var["ensembl_id"]`. A gene-symbol-to-Ensembl mapping
CSV may be supplied when necessary.

Raw expression and pretrained embeddings must be aligned
using observation identifiers rather than assumed row order.

The CosMx workflow additionally requires field-of-view
identifiers for within-FOV communication inference.

The corrected CosMx experiment uses 39092 cells and
970 expression features for the formal communication analysis.

## Suggested local organization

```text
data/
├── Visium_Human_Breast_Cancer/
├── CRC_Visium/
├── V1_Human_Lymph_Node/
├── DLPFC_151507/
├── NYU_PDAC1_Vis/
├── GSE211956_P5/
├── CosMx_NSCLC_TMA2/
└── references/
```

The directories are suggestions. Actual input paths are supplied
through the command-line arguments.

Dataset-specific conversion steps may be required before
the shared preprocessing workflow, particularly for the
original CosMx expression and metadata files.

## Ligand-receptor reference

The core communication scripts require a CSV file containing
the following two columns.

```csv
ligand,receptor
GENE_A,GENE_B
```

The example above demonstrates the input format only.

The historical reference file is named `lr_pairs_human.csv`.

It contains 1938 data records and has the following SHA256
checksum.

```text
1a079f8a6092beaa85eba2a8c2b6fab8a3c474a9fae0c989137e51691ea188c5
```

The original database source and redistribution terms
remain to be confirmed. Consequently, the historical
reference file is not yet distributed in this repository.

Using a different ligand-receptor database may change
the inferred communication scores and rankings.

A compatible reference should be placed in
`data/references/lr_pairs_human.csv`, or supplied through
the `--lr_csv` argument.
