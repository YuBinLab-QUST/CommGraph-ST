#!/usr/bin/env Rscript
# Purpose:
# Reproduce CellChat inference for breast cancer.
#
# Inputs:
# 1. Normalized expression CSV (spot x gene).
# 2. Metadata CSV containing gnn_cluster.
# 3. Output directory.
#
# Outputs:
# 1. cellchat_cluster_matrix.csv
# 2. cellchat.rds
#
# Original inference and aggregation are preserved.


suppressPackageStartupMessages({
  library(CellChat)
  library(Matrix)
  library(dplyr)
})

args <- commandArgs(trailingOnly = TRUE)

if (length(args) != 3) {
    stop(
        "Usage: Rscript run_cellchat_cluster_matrix.R ",
        "<expression_csv> <metadata_csv> <output_dir>"
    )
}

expr_path <- args[1]
meta_path <- args[2]
out_dir <- args[3]

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("=== Load expression (cell x gene) ===\n")
expr <- read.csv(expr_path, row.names = 1, check.names = FALSE)
expr <- as.matrix(expr)

cat("=== Transpose to gene x cell ===\n")
data.input <- t(expr)  # gene x cell

cat("=== Load metadata ===\n")
meta <- read.csv(meta_path, row.names = 1, check.names = FALSE)

# Align meta row names exactly with data.input column names.
common <- intersect(colnames(data.input), rownames(meta))
if (length(common) < 10) stop("Too few common cell IDs between expr and meta. Check rownames/colnames.")

data.input <- data.input[, common, drop = FALSE]
meta <- meta[common, , drop = FALSE]

if (!("gnn_cluster" %in% colnames(meta))) stop("meta missing column: gnn_cluster")

# Adapt cluster labels to CellChat's restriction on the label "0".
meta$gnn_cluster <- as.character(meta$gnn_cluster)

# Validate input alignment.
if (any(is.na(meta$gnn_cluster)) || any(meta$gnn_cluster == "")) {
  stop("meta$gnn_cluster contains NA or empty values")
}

# Prefix cluster labels, for example 0 -> C0 and 10 -> C10.
meta$gnn_cluster <- paste0("C", meta$gnn_cluster)
meta$gnn_cluster <- factor(meta$gnn_cluster)

cat("Cluster labels after fix:\n")
print(head(levels(meta$gnn_cluster)))
# ==========================================================

cat("=== Create CellChat (matrix + meta) ===\n")
cellchat <- createCellChat(object = data.input, meta = meta, group.by = "gnn_cluster")

cat("=== Set DB ===\n")
data(CellChatDB.human)
cellchat@DB <- CellChatDB.human

cat("=== Preprocess & infer communication ===\n")
cellchat <- subsetData(cellchat)
cellchat <- identifyOverExpressedGenes(cellchat)
cellchat <- identifyOverExpressedInteractions(cellchat)
cellchat <- computeCommunProb(cellchat)
cellchat <- filterCommunication(cellchat, min.cells = 10)

cat("=== Aggregate network ===\n")
cellchat <- computeCommunProbPathway(cellchat)
cellchat <- aggregateNet(cellchat)

# Extract the cluster-by-cluster communication weight matrix.
mat <- cellchat@net$weight
write.csv(mat, file = file.path(out_dir, "cellchat_cluster_matrix.csv"))

saveRDS(cellchat, file = file.path(out_dir, "cellchat.rds"))

cat("✅ Saved:\n")
cat("  - ", file.path(out_dir, "cellchat_cluster_matrix.csv"), "\n")
cat("  - ", file.path(out_dir, "cellchat.rds"), "\n")
