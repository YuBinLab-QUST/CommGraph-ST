# Running CommGraph-ST

This example demonstrates the main workflow using
the human breast cancer dataset.

The command-line arguments follow the repository implementations.
The complete example has not yet been executed end to end
in a newly installed environment.

Run the commands from the repository root after preparing the input data
and ligand-receptor reference. The [optional Geneformer setup](../docs/reproducibility_notes.md#optional-geneformer-embedding-preprocessing)
and checkpoint are needed when running steps 4 and 5. If you already
have an embedding array and its ordered barcodes, you can skip steps
3–5 and point step 6 at those files.

## 1. Configure local paths

```bash
DATASET="Visium_Human_Breast_Cancer"

INPUT="data/$DATASET/filtered_feature_bc_matrix.h5"
POSITIONS="data/$DATASET/spatial/tissue_positions_list.csv"

MODEL="models/Geneformer-V2-316M"
LR="data/references/lr_pairs_human.csv"

OUT="results/$DATASET"

mkdir -p "$OUT"/{01_standardized,02_geneformer_input,03_tokenized,04_embeddings,05_backend_input,06_graphs,07_joint_gnn,08_markers,09_ccc}
```

Adjust the filenames to match the downloaded dataset release.

## 2. Standardize raw spatial expression

```bash
python scripts/preprocessing/01_build_raw_spatial_h5ad.py \
  --input "$INPUT" \
  --input_type 10x_h5 \
  --positions "$POSITIONS" \
  --positions_format 10x \
  --output "$OUT/01_standardized/${DATASET}_raw.h5ad"
```

If Ensembl identifiers are unavailable, provide a compatible
gene mapping file using `--gene_mapping_csv`.

## 3. Prepare Geneformer input

```bash
python scripts/preprocessing/02_prepare_geneformer_input.py \
  --input "$OUT/01_standardized/${DATASET}_raw.h5ad" \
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

```bash
python scripts/geneformer/04_extract_geneformer_embedding_official_v2.py \
  --dataset "$OUT/03_tokenized/${DATASET}.dataset" \
  --model_dir "$MODEL" \
  --outdir "$OUT/04_embeddings" \
  --prefix "$DATASET" \
  --model_version V2 \
  --emb_layer -1 \
  --batch_size 8 \
  --nproc 4
```

The script follows the Geneformer embedding-layer convention,
where `-1` denotes the second-to-last layer.

Check the generated embedding and observation identifier files
before continuing.

## 6. Build graph-learning AnnData

```bash
python scripts/geneformer/05_build_anndata_geneformer.py \
  --raw "$OUT/01_standardized/${DATASET}_raw.h5ad" \
  --embedding "$OUT/04_embeddings/${DATASET}_embedding.npy" \
  --barcodes "$OUT/04_embeddings/${DATASET}_barcodes.txt" \
  --output "$OUT/05_backend_input/${DATASET}_geneformer.h5ad" \
  --model_name Geneformer-V2-316M \
  --emb_layer second-to-last
```

## 7. Construct spatial and expression graphs

```bash
python scripts/graph_learning/build_graphs_v2.py \
  --adata "$OUT/05_backend_input/${DATASET}_geneformer.h5ad" \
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
  --adata "$OUT/05_backend_input/${DATASET}_geneformer.h5ad" \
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
  --adata_raw "$OUT/01_standardized/${DATASET}_raw.h5ad" \
  --adata_gnn "$OUT/07_joint_gnn/alpha_${TAG}/${DATASET}_joint_alpha${ALPHA}.h5ad" \
  --cluster_key leiden \
  --n_genes 200 \
  --outdir "$OUT/08_markers"
```

The resulting raw-expression AnnData must retain
quantitative counts and graph-aligned observation order.

## 10. Graph-constrained communication inference

```bash
python scripts/communication/run_commgraphst_allLR.py \
  --adata_h5ad "$OUT/08_markers/${DATASET}_raw_with_gnn_cluster.h5ad" \
  --graph_adata "$OUT/05_backend_input/${DATASET}_geneformer.h5ad" \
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

### DLPFC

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

Use `search_alpha_visium_joint_union_sparse.py` for the
large cell-level graph-learning experiment.

The formal configuration uses alpha 0.7 and a hidden
dimension of 128.

The corrected communication analysis restricts graph edges
to cells within the same field of view.

The graph filtering entry point is

```bash
python scripts/communication/filter_cosmx_graph_by_fov.py --help
```

Use the resulting filtered graph for communication inference
and enable the appropriate `--fov_key` validation argument.

### Additional experiments

The experiment-specific directories contain implementations
for method comparison, stability evaluation, graph support,
biological interpretation, and component ablation.

Inspect the script-specific options using `--help` for
scripts that provide an argparse command-line interface.

The recorded reproducibility limitations are described
in `docs/reproducibility_notes.md`.
