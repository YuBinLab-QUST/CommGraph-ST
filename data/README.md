# Data preparation

The seven selected raw sample bundles are available in [datasets-v1.0](https://github.com/YuBinLab-QUST/CommGraph-ST/releases/tag/datasets-v1.0).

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

Download the desired ZIP files and both metadata assets from [datasets-v1.0](https://github.com/YuBinLab-QUST/CommGraph-ST/releases/tag/datasets-v1.0) into `downloads/datasets-v1.0/`.

```bash
mkdir -p downloads/datasets-v1.0
RELEASE_ASSETS=https://github.com/YuBinLab-QUST/CommGraph-ST/releases/download/datasets-v1.0
for file in Breast_cancer.zip SHA256SUMS.txt dataset_manifest.csv; do
  curl --fail --location --output "downloads/datasets-v1.0/$file" "$RELEASE_ASSETS/$file" || exit 1
done
python scripts/reproducibility/extract_release.py --archive-dir downloads/datasets-v1.0 --archive Breast_cancer.zip --output-dir data
```

The example downloads and extracts the breast cancer bundle. Substitute another archive name or repeat `--archive` to select several downloaded bundles. Add `--verify-only` to check archives without extraction. The script checks both archive and member SHA256 values. Each ZIP already carries its sample directory. These are the actual paths relative to the repository root.

| Sample | Matrix or tables | Space metadata |
| --- | --- | --- |
| Breast | `data/Breast_cancer/Visium_Human_Breast_Cancer_filtered_feature_bc_matrix.h5` | `data/Breast_cancer/Visium_Human_Breast_Cancer_spatial.tar.gz` |
| CRC | `data/CRC_Visium/Parent_Visium_Human_ColorectalCancer_filtered_feature_bc_matrix.h5` | `data/CRC_Visium/Parent_Visium_Human_ColorectalCancer_spatial.tar.gz` |
| Lymph node | `data/Human_lymph_node/filtered_feature_bc_matrix.h5` | `data/Human_lymph_node/V1_Human_Lymph_Node_spatial.tar.gz` |
| DLPFC | `data/DLPFC_151507/151507.h5ad` | `obsm["spatial"]` and `obs["sce.layer_guess"]` inside H5AD |
| PDAC1 | `data/PDAC1/GSM6177618_NYU_PDAC1_Vis_processed_filtered_feature_bc_matrix.h5` | `data/PDAC1/GSM6177618_NYU_PDAC1_Vis_processed_spatial_tissue_positions_list.csv.gz` |
| HGSOC P5 | `data/HGSOC_P5/GSM6506114_SP5_{matrix.mtx,features.tsv,barcodes.tsv}.gz` | `data/HGSOC_P5/GSM6506114_SP5_spatial.zip` |
| CosMx TMA2 | `data/CosMx_NSCLC_TMA2/GSM9046089_Lung_Adenocarcinoma_TMA2_CosMx_*_file.csv.gz` | Use expression and metadata joined by `(fov, cell_ID)` and global pixel coordinates |

For the three Visium tarballs, extract the inner archive under its existing sample directory. For PDAC1 decompress only the positions CSV as shown in the example. The two sample-specific converters read the HGSOC and CosMx compressed inputs directly. Keep the original archives for checksum verification.

The precomputed H5AD pairs and historical CosMx selection recipe are candidate materials awaiting redistribution clearance. The current Release contains the raw data bundles. Generate a matching graph and quantitative-expression H5AD pair locally using the [raw-data workflow](../examples/README.md#route-b-release-inputs) and the relevant dataset-specific steps. To regenerate the historical CosMx inputs, first obtain the documented mapping and row-order recipe from the project authors, subject to clearance.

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

The historical source is the human database bundled with the pinned CellChat 1.6.1 revision. Redistribution terms for the exported CSV are still being confirmed. Generate the file locally using the reconstruction instructions below.

Using a different ligand-receptor database may change the inferred communication scores and rankings.

Use the [verified historical LR reconstruction](../docs/reproducibility_notes.md#historical-ligand-receptor-reference) to generate `data/references/lr_pairs_human.csv`, or pass the verified file through `--lr_csv`.
