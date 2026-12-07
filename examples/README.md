# Running CommGraph-ST

This example demonstrates the main workflow using
the human breast cancer dataset.

The recorded-environment CPU run completed Route A for this sample. Graph construction matched the archived results, while the GNN, clustering and communication results failed numerical acceptance. The complete raw-data workflow and fresh Python installation remain unverified.

Use the recorded Linux environment from `environment.yml`. Run the commands from the repository root after preparing the input data
and ligand-receptor reference. The [optional Geneformer setup](../docs/reproducibility_notes.md#optional-geneformer-embedding-preprocessing)
and checkpoint are needed when running steps 4 and 5. If you already
have an embedding array and its ordered barcodes, you can skip steps
3–5 and point step 6 at those files.

## Route A. Precomputed inputs

Use a matching graph-learning H5AD and raw counts H5AD for the same sample. The graph-learning H5AD contains the 1152-dimensional embedding as X, spatial coordinates in `obsm["spatial"]`, and the authoritative node IDs in obs. The counts H5AD contains matching IDs and coordinates, quantitative expression and gene IDs. Use the **alignment_fix** graph input and **970-feature** raw expression for CosMx. Keep the DLPFC reference labels in both inputs. Candidate precomputed files await distribution clearance.

After obtaining the pair locally, configure these paths, reconstruct the LR reference using the [R instructions](../docs/reproducibility_notes.md#historical-ligand-receptor-reference) and run steps 7–10. Route A does not require Geneformer installation. The destination paths below illustrate the breast sample.

```bash
DATASET=Visium_Human_Breast_Cancer
OUT="results/$DATASET"
LR=data/references/lr_pairs_human.csv
GRAPH_INPUT="data/precomputed/$DATASET/graph_input.h5ad"
RAW="data/precomputed/$DATASET/raw_counts.h5ad"
mkdir -p "$OUT"
```

## Route B. Release inputs

Download the raw ZIPs, manifest and checksums from [datasets-v1.0](https://github.com/YuBinLab-QUST/CommGraph-ST/releases/tag/datasets-v1.0). Follow the [Geneformer setup](../docs/reproducibility_notes.md#optional-geneformer-embedding-preprocessing) and [LR setup](../docs/reproducibility_notes.md#historical-ligand-receptor-reference). Follow steps 1–10. For CRC, lymph node, PDAC1, DLPFC, HGSOC and CosMx, substitute the dataset-specific steps below in place of breast standardization.

## 1. Configure local paths (breast example)

```bash
DATASET="Visium_Human_Breast_Cancer"

python scripts/reproducibility/extract_release.py --archive-dir downloads/datasets-v1.0 --archive Breast_cancer.zip --output-dir data
tar -xzf data/Breast_cancer/Visium_Human_Breast_Cancer_spatial.tar.gz -C data/Breast_cancer

INPUT="data/Breast_cancer/Visium_Human_Breast_Cancer_filtered_feature_bc_matrix.h5"
POSITIONS="data/Breast_cancer/spatial/tissue_positions_list.csv"

MODEL="models/Geneformer-V2-316M"
LR="data/references/lr_pairs_human.csv"

OUT="results/$DATASET"

mkdir -p "$OUT"/{01_standardized,02_geneformer_input,03_tokenized,04_embeddings,05_backend_input,06_graphs,07_joint_gnn,08_markers,09_ccc}
```

For Route B, use the following shared path variables after setting `DATASET` and `OUT`. For Route A, retain the paths configured above.

```bash
RAW="$OUT/01_standardized/${DATASET}_raw.h5ad"
GRAPH_INPUT="$OUT/05_backend_input/${DATASET}_geneformer.h5ad"
```

## 2. Standardize raw spatial expression

```bash
python scripts/preprocessing/01_build_raw_spatial_h5ad.py \
  --input "$INPUT" \
  --input_type 10x_h5 \
  --positions "$POSITIONS" \
  --positions_format 10x \
  --output "$RAW"
```

If Ensembl identifiers are unavailable, provide a compatible
gene mapping file using `--gene_mapping_csv`.

## 3. Prepare Geneformer input

```bash
python scripts/preprocessing/02_prepare_geneformer_input.py \
  --input "$RAW" \
  --output "$OUT/02_geneformer_input/${DATASET}_geneformer_input.h5ad"
```

## 4. Official Geneformer tokenization

```bash
python scripts/geneformer/03_tokenize_geneformer_official.py \
  --input_h5ad "$OUT/02_geneformer_input/${DATASET}_geneformer_input.h5ad" \
  --outdir "$OUT/03_tokenized" \
  --prefix "$DATASET" \
  --model_version V2 \
  --nproc 8 \
  --chunk_size 512
```

## 5. Extract pretrained representations

Use the pinned official extractor with a CUDA-capable NVIDIA GPU and a driver compatible with CUDA 11.8. The pinned library allocates CUDA tensors even with `--device cpu`. The breast cancer example uses the historical extraction batch size of 1.

```bash
python scripts/geneformer/04_extract_geneformer_embedding_official_v2.py \
  --dataset "$OUT/03_tokenized/${DATASET}.dataset" \
  --model_dir "$MODEL" \
  --outdir "$OUT/04_embeddings" \
  --prefix "$DATASET" \
  --model_version V2 \
  --emb_layer -1 \
  --batch_size 1 \
  --nproc 4
```

The script follows the Geneformer embedding-layer convention,
where `-1` denotes the second-to-last layer.

Check the generated embedding and observation identifier files
before continuing.

## 6. Build graph-learning AnnData

```bash
python scripts/geneformer/05_build_anndata_geneformer.py \
  --raw "$RAW" \
  --embedding "$OUT/04_embeddings/${DATASET}_embedding.npy" \
  --barcodes "$OUT/04_embeddings/${DATASET}_barcodes.txt" \
  --output "$GRAPH_INPUT" \
  --model_name Geneformer-V2-316M \
  --emb_layer second-to-last
```

## 7. Construct spatial and expression graphs

```bash
python scripts/graph_learning/build_graphs_v2.py \
  --adata "$GRAPH_INPUT" \
  --mode both \
  --k_spatial 8 \
  --k_expr 8 \
  --outdir "$OUT/06_graphs"
```

## 8. Joint graph learning

The breast cancer experiment uses 300 epochs, a hidden
dimension of 256, a learning rate of 0.0002, and seed 0.

```bash
python scripts/graph_learning/search_alpha_visium_joint_union.py \
  --adata "$GRAPH_INPUT" \
  --spatial_edges "$OUT/06_graphs/spatial_k8_edges.npy" \
  --spatial_weights "$OUT/06_graphs/spatial_k8_weights.npy" \
  --expr_edges "$OUT/06_graphs/expr_k8_edges.npy" \
  --expr_weights "$OUT/06_graphs/expr_k8_weights.npy" \
  --alphas 0.0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 \
  --outdir "$OUT/07_joint_gnn" \
  --prefix "$DATASET" \
  --epochs 300 \
  --hidden_dim 256 \
  --lr 2e-4 \
  --seed 0
```

The formal breast cancer configuration uses alpha 0.8.

```bash
ALPHA="0.8"
TAG="0_8"
```

## 9. Graph-aligned expression and marker analysis

```bash
python scripts/analysis/run_markers_from_gnn.py \
  --adata_raw "$RAW" \
  --adata_gnn "$OUT/07_joint_gnn/alpha_${TAG}/${DATASET}_joint_alpha${ALPHA}.h5ad" \
  --cluster_key leiden \
  --n_genes 200 \
  --outdir "$OUT/08_markers"
```

The output filename uses the basename of the input raw file. Set `ALIGNED` to the generated file. The breast Route B path appears below. For Route A with a file named `raw_counts.h5ad`, use `$OUT/08_markers/raw_counts_raw_with_gnn_cluster.h5ad`.

```bash
ALIGNED="$OUT/08_markers/${DATASET}_raw_with_gnn_cluster.h5ad"
```

The resulting raw-expression AnnData must retain
quantitative counts and graph-aligned observation order.

## 10. Graph-constrained communication inference

```bash
python scripts/communication/run_commgraphst_allLR.py \
  --adata_h5ad "$ALIGNED" \
  --graph_adata "$GRAPH_INPUT" \
  --lr_csv "$LR" \
  --edges_path "$OUT/07_joint_gnn/graphs/joint_edges_alpha${TAG}.npy" \
  --weights_path "$OUT/07_joint_gnn/graphs/joint_weights_alpha${TAG}.npy" \
  --cluster_key gnn_cluster \
  --target_sum 10000 \
  --min_gene_mean 0.01 \
  --min_edges_per_pair 50 \
  --topk_lr_per_pair 20 \
  --topk_global_lr 50 \
  --weight_eps 1e-12 \
  --outdir "$OUT/09_ccc"
```

The communication backend verifies observation order against
the AnnData used for graph construction.

The main outputs include cluster-level communication
matrices, communication pair statistics, and ranked
ligand-receptor interactions.

## Dataset-specific workflows

Use the corresponding name from [dataset_parameters.csv](../configs/dataset_parameters.csv) as `DATASET`. Set the formal alpha and underscore tag before steps 9–10. Graph variants and expected cluster counts are recorded in that table. The three standard Visium samples, DLPFC, PDAC1 and HGSOC use spatial and expression k=8. The corrected CosMx retry-02 workflow also uses k=8 for both input graphs. CosMx uses 128 hidden features, 300 epochs, learning rate 0.0002 and seed 0. The breast example records its own settings. The shared graph CLI supplies the remaining defaults. Recorded parameters and output conventions are distinct from independent numerical reproduction.

### CRC and lymph node

Extract the corresponding Release ZIP as explained in [the data guide](../data/README.md), then expand the inner spatial tarball and run step 2 with the correct `INPUT` and `POSITIONS`.

```bash
tar -xzf data/CRC_Visium/Parent_Visium_Human_ColorectalCancer_spatial.tar.gz -C data/CRC_Visium
tar -xzf data/Human_lymph_node/V1_Human_Lymph_Node_spatial.tar.gz -C data/Human_lymph_node
```

Use the HDF5 names from the data table, with the corresponding `spatial/tissue_positions_list.csv` or `spatial/tissue_positions.csv` member. Use the CRC alpha 0.5 or lymph node alpha 0.7.

### PDAC1

```bash
P=data/PDAC1/GSM6177618_NYU_PDAC1_Vis_processed
gzip -dc "${P}_spatial_tissue_positions_list.csv.gz" > "$OUT/01_standardized/positions.csv"
python scripts/preprocessing/01_build_raw_spatial_h5ad.py --input "${P}_filtered_feature_bc_matrix.h5" --input_type 10x_h5 --positions "$OUT/01_standardized/positions.csv" --positions_format 10x --output "$RAW"
```

Use alpha 0.3.

### HGSOC P5

```bash
P=data/HGSOC_P5/GSM6506114_SP5
python scripts/preprocessing/convert_release_inputs.py hgsoc --matrix "${P}_matrix.mtx.gz" --features "${P}_features.tsv.gz" --barcodes "${P}_barcodes.tsv.gz" --spatial-zip "${P}_spatial.zip" --output "$RAW"
```

This reconstructed converter retains quantitative counts, joins tissue positions by barcode, and applies the historical threshold of at least 400 detected genes. The formal count is 2089 spots. Continue with step 3 and use alpha 0.7.

### DLPFC

```bash
python scripts/preprocessing/01_build_raw_spatial_h5ad.py --input data/DLPFC_151507/151507.h5ad --input_type h5ad --output "$RAW"
```

Use `search_alpha_visium_joint_union_label_eval_minimal.py`
instead of the standard graph-learning script and supply

```bash
--label_key sce.layer_guess
```

The formal alpha is 0.9, while the unsupervised selection
is 0.4.

Reference labels are used for diagnostic evaluation,
not as graph neural network training targets.

The alpha sensitivity metric is calculated by normalizing
each reference-layer row of the layer-by-cluster contingency
table, obtaining its maximum predicted-cluster fraction,
and averaging over the seven reference layers.

Only Layer1 to Layer6 and WM are included.

### CosMx NSCLC TMA2

Use the reconstructed converter with the archived CosMx recipe. The recipe contains `genes.csv` (970 symbols and Ensembl IDs in order), `token_input_order.txt` (39096 pre-tokenization IDs) and `graph_order.txt` (39092 formal IDs). These recipe files are still pending clearance. The previous cell ordering and Ensembl assignments cannot be recovered from a generic live symbol lookup with identical guarantees.

```bash
P=data/CosMx_NSCLC_TMA2/GSM9046089_Lung_Adenocarcinoma_TMA2_CosMx
RECIPE=data/cosmx_recipe
TOKEN_RAW="$OUT/01_standardized/CosMx_token_source.h5ad"
python scripts/preprocessing/convert_release_inputs.py cosmx --expression "${P}_exprMat_file.csv.gz" --metadata "${P}_metadata_file.csv.gz" --genes "$RECIPE/genes.csv" --order "$RECIPE/token_input_order.txt" --output "$TOKEN_RAW"
python scripts/preprocessing/convert_release_inputs.py cosmx --expression "${P}_exprMat_file.csv.gz" --metadata "${P}_metadata_file.csv.gz" --genes "$RECIPE/genes.csv" --order "$RECIPE/graph_order.txt" --output "$RAW"
```

Use `$TOKEN_RAW` as step 3 input, keeping `$RAW` for alignment and communication. After steps 4–5, use the IDs written by the same extractor execution. The old barcode TXT paired with the old CosMx NPY has an incompatible row order. Route A starts from the corrected graph-input H5AD directly.

```bash
python scripts/reproducibility/align_embedding.py --raw "$RAW" --embedding "$OUT/04_embeddings/${DATASET}_embedding.npy" --embedding-ids "$OUT/04_embeddings/${DATASET}_barcodes.txt" --graph-order "$RECIPE/graph_order.txt" --output "$GRAPH_INPUT"
```

In step 8 use `search_alpha_visium_joint_union_sparse.py` and `--hidden_dim 128`. Set `ALPHA=0.7` and `TAG=0_7`. After step 9 apply the FOV filter to the 970-feature clustered counts H5AD.

```bash
python scripts/communication/filter_cosmx_graph_by_fov.py --adata "$ALIGNED" --gnn "$OUT/07_joint_gnn/alpha_0_7/${DATASET}_joint_alpha0.7.h5ad" --edges_path "$OUT/07_joint_gnn/graphs/joint_edges_alpha0_7.npy" --weights_path "$OUT/07_joint_gnn/graphs/joint_weights_alpha0_7.npy" --outdir "$OUT/07_joint_gnn/graphs_fov"
```

In step 10 pass the resulting `joint_edges_alpha0_7_fov.npy` and `joint_weights_alpha0_7_fov.npy` from that directory and add `--fov_key fov`. The archived formal FOV graph has 468417 retained edges and no cross-FOV edges. The filtration keeps edge weights unchanged.

### Additional experiments

The experiment-specific directories contain implementations
for method comparison, stability evaluation, graph support,
biological interpretation, and component ablation.

Inspect the script-specific options using `--help` for
scripts that provide an argparse command-line interface.

The recorded reproducibility limitations are described
in `docs/reproducibility_notes.md`.
