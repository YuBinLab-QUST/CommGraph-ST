# Data preparation

This directory contains data documentation. The selected raw input bundles are prepared for distribution as GitHub Release assets so that large data files do not need to be committed to the source-code history. They should be uploaded as release assets when the data release is created.

## Public spatial transcriptomics datasets

The study uses seven selected samples or sample collections. The Release bundles contain the files required for the corresponding analyses, rather than every sample available in the original public study.

| Dataset | Source | Sample identifier | Release archive | Archive size |
| --- | --- | --- | --- | ---: |
| Human breast cancer | 10x Genomics | Visium human breast cancer | `Breast_cancer.zip` | 27.59 MiB |
| Human colorectal cancer | 10x Genomics | Visium human colorectal cancer | `CRC_Visium.zip` | 22.75 MiB |
| Human lymph node | 10x Genomics | V1 Human Lymph Node | `Human_lymph_node.zip` | 36.86 MiB |
| DLPFC | spatialLIBD | 151507 | `DLPFC_151507.zip` | 25.10 MiB |
| PDAC1 | [GSE203612](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE203612) | GSM6177618 | `PDAC1.zip` | 16.38 MiB |
| HGSOC P5 | [GSE211956](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE211956) | GSM6506114 | `HGSOC_P5.zip` | 30.02 MiB |
| CosMx NSCLC TMA2 | [GSE299786](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE299786) | GSM9046089 | `CosMx_NSCLC_TMA2.zip` | 24.86 MiB |

The seven prepared archives have a combined size of approximately 183.57 MiB. The archive integrity check supplied with the preparation record reported `OK` for all seven archives.

The exact download release identifiers for the three 10x Genomics datasets should be added when the original download records have been confirmed. The DLPFC sample is identified as 151507 in spatialLIBD. The GEO accession and GSM identifiers are provided for PDAC1, HGSOC P5, and CosMx NSCLC TMA2.

## Archive contents

| Archive | Included files |
| --- | --- |
| `Breast_cancer.zip` | Visium HDF5 filtered feature-barcode matrix and spatial archive |
| `CRC_Visium.zip` | Visium HDF5 filtered feature-barcode matrix and spatial archive |
| `Human_lymph_node.zip` | Visium HDF5 filtered feature-barcode matrix and spatial archive |
| `DLPFC_151507.zip` | `151507.h5ad` |
| `PDAC1.zip` | GSM6177618 HDF5 count matrix and associated spatial images, scale factors, and tissue-position metadata |
| `HGSOC_P5.zip` | GSM6506114 Matrix Market count matrix, feature and barcode files, and spatial archive |
| `CosMx_NSCLC_TMA2.zip` | GSM9046089 expression matrix, FOV positions, metadata, polygons, and transcript table |

The CosMx bundle corresponds to TMA2 lung adenocarcinoma sample GSM9046089. It does not include the other CosMx samples listed in the original series.

## Download and extraction

Download the seven ZIP files from the Releases section of this repository after the data release has been published. Extract each archive into its corresponding directory under `data/`.

Suggested local organization:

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

Example extraction commands, run from the repository root:

```bash
mkdir -p data/Visium_Human_Breast_Cancer
unzip Breast_cancer.zip -d data/Visium_Human_Breast_Cancer

mkdir -p data/CRC_Visium
unzip CRC_Visium.zip -d data/CRC_Visium

mkdir -p data/V1_Human_Lymph_Node
unzip Human_lymph_node.zip -d data/V1_Human_Lymph_Node

mkdir -p data/DLPFC_151507
unzip DLPFC_151507.zip -d data/DLPFC_151507

mkdir -p data/NYU_PDAC1_Vis
unzip PDAC1.zip -d data/NYU_PDAC1_Vis

mkdir -p data/GSE211956_P5
unzip HGSOC_P5.zip -d data/GSE211956_P5

mkdir -p data/CosMx_NSCLC_TMA2
unzip CosMx_NSCLC_TMA2.zip -d data/CosMx_NSCLC_TMA2
```

Some ZIP bundles contain a nested spatial `.tar.gz` or `.zip` archive. Extract that nested archive when the corresponding preprocessing script requires the individual spatial files. Keep the original downloaded ZIP files unchanged. Compressed CosMx `.csv.gz` files can remain compressed when the selected reader supports gzip input.

The directories above are suggested locations. Actual input paths are supplied through command-line arguments or dataset-specific configuration files.

## Input requirements

The preprocessing workflow accepts the following input forms.

- 10x Genomics HDF5 filtered feature-barcode matrices.
- Matrix Market count matrices with matching feature and barcode files.
- Existing AnnData H5AD files.
- CosMx expression and metadata tables.

For Visium datasets, provide the expression matrix and the corresponding spatial coordinate and image metadata files. For an existing H5AD file, provide quantitative expression and valid spatial coordinates in `obsm["spatial"]`.

The input must contain unique observation identifiers. Geneformer requires compatible Ensembl gene identifiers in `var["ensembl_id"]`. A gene-symbol-to-Ensembl mapping CSV may be supplied when necessary.

Raw expression and pretrained embeddings must be aligned using observation identifiers rather than assumed row order. The CosMx workflow additionally requires field-of-view identifiers for within-FOV communication inference. The corrected CosMx experiment uses 39092 cells and 970 expression features for the formal communication analysis.

Dataset-specific conversion steps may be required before the shared preprocessing workflow, particularly for the original CosMx expression and metadata files.

## Ligand-receptor reference

The core communication scripts require a CSV file containing the following two columns.

```csv
ligand,receptor
GENE_A,GENE_B
```

The example above demonstrates the input format only.

The historical reference file is named `lr_pairs_human.csv`. It contains 1938 data records and has the following SHA256 checksum.

```text
1a079f8a6092beaa85eba2a8c2b6fab8a3c474a9fae0c989137e51691ea188c5
```

The original database source and redistribution terms remain to be confirmed. Consequently, the historical reference file is not yet distributed in this repository.

Using a different ligand-receptor database may change the inferred communication scores and rankings.

A compatible reference should be placed in `data/references/lr_pairs_human.csv`, or supplied through the `--lr_csv` argument.
