# Purpose:
# Reproduce the original native SpaTalk inference
# for the corrected CosMx NSCLC TMA2 dataset.
#
# Inputs:
# 1. SpaTalk experiment base directory.
# 2. FOV identifier or "all".
#
# Outputs:
# Native LR and TF results, cell mappings,
# neighborhood support, RDS objects and QC reports.
#
# The original inference algorithm and all formal
# experimental parameters are preserved.

# ============================================================
# Purpose
# Run native SpaTalk communication inference on CosMx NSCLC TMA2.
#
# Inputs
# Raw expression matrix for 39,092 cells and 970 genes,
# original spatial coordinates, updated GNN cluster labels, and FOV assignments.
#
# Outputs
# Native LR results, TF results, and SpaTalk objects for each FOV,
# cell ID mappings, spatial adjacency support counts, and QC reports.
#
# Use individual cells and original spatial distances.
# Use the existing clusters and the native SpaTalk scoring procedure.
# ============================================================

suppressPackageStartupMessages({
    library(Matrix)
    library(SpaTalk)
    library(jsonlite)
})

cli_args <- commandArgs(trailingOnly = TRUE)

stopifnot(length(cli_args) == 2)

base <- cli_args[1]

input <- file.path(base, "spatalk_input")
probe <- file.path(base, "native_probe")
formal <- file.path(base, "native_formal_fov")

args <- cli_args[2]

stopifnot(length(args) == 1)

message("========== Loading input ==========")

expr <- as(
    readMM(gzfile(file.path(
        input, "counts_gene_by_cell.mtx.gz"
    ))),
    "CsparseMatrix"
)

genes <- read.delim(
    gzfile(file.path(input, "genes.tsv.gz")),
    stringsAsFactors = FALSE
)

cells <- read.delim(
    gzfile(file.path(input, "cells.tsv.gz")),
    colClasses = "character"
)

types <- read.delim(
    gzfile(file.path(input, "celltypes.tsv.gz")),
    colClasses = "character"
)

coords <- read.csv(
    file.path(input, "spatial_meta.csv"),
    stringsAsFactors = FALSE
)

fov <- read.csv(
    file.path(probe, "cell_fov.csv"),
    colClasses = "character"
)

stopifnot(
    nrow(expr) == 970,
    ncol(expr) == 39092,
    identical(cells$cell, coords$cell),
    identical(cells$cell, types$cell),
    identical(cells$cell, fov$cell),
    identical(types$celltype, fov$cluster),
    !anyDuplicated(cells$cell),
    !anyDuplicated(genes$gene_symbol),
    length(unique(fov$fov)) == 38,
    sum(expr) == 22820331
)

rownames(expr) <- genes$gene_symbol
colnames(expr) <- cells$cell

all_fovs <- as.character(
    sort(as.integer(unique(fov$fov)))
)

selected_fovs <- if (args[1] == "all") {
    all_fovs
} else {
    args[1]
}

stopifnot(all(selected_fovs %in% all_fovs))

data("lrpairs", package = "SpaTalk")
data("pathways", package = "SpaTalk")

message("SpaTalk version: ", packageVersion("SpaTalk"))

message("FORMAL INPUT VALIDATION: PASS")

run_one_fov <- function(selected) {

    start_time <- Sys.time()

    out <- file.path(
        formal,
        paste0("fov_", selected)
    )

    done_file <- file.path(out, "SUCCESS")

    if (file.exists(done_file)) {

        message("Skipping completed FOV: ", selected)

        return(invisible(NULL))
    }

    if (dir.exists(out)) {
        stop(
            "Incomplete FOV directory exists: ",
            out
        )
    }

    dir.create(out, recursive = TRUE)

    set.seed(1000 + as.integer(selected))

    message("\n====================================")
    message("Running FOV: ", selected)
    message("====================================")

    idx <- which(fov$fov == selected)

    x <- expr[, idx, drop = FALSE]

    xy <- coords[idx, c("cell", "x", "y")]

    labels <- as.character(types$celltype[idx])

    original_ids <- colnames(x)

    safe_ids <- sprintf("C%06d", idx)

    stopifnot(
        identical(original_ids, xy$cell),
        !anyDuplicated(safe_ids)
    )

    write.csv(
        data.frame(
            original_cell = original_ids,
            spatalk_cell = safe_ids,
            cluster = labels,
            fov = selected
        ),
        file.path(out, "cell_id_mapping.csv"),
        row.names = FALSE
    )

    colnames(x) <- safe_ids
    xy$cell <- safe_ids

    message("Cells: ", ncol(x))
    message("Genes: ", nrow(x))

    print(table(labels))

    obj <- createSpaTalk(
        st_data = x,
        st_meta = xy,
        species = "Human",
        if_st_is_sc = TRUE,
        spot_max_cell = 1,
        celltype = labels
    )

    stopifnot(
        identical(
            as.character(obj@meta$rawmeta$celltype),
            labels
        )
    )

    # Record the cells and genes SpaTalk used for inference.
    actual_meta <- getFromNamespace(
        ".get_st_meta", "SpaTalk"
    )(obj)

    actual_data <- getFromNamespace(
        ".get_st_data", "SpaTalk"
    )(obj)

    message("Effective cells: ", ncol(actual_data))
    message("Effective genes: ", nrow(actual_data))

    write.csv(
        actual_meta,
        file.path(out, "effective_cell_metadata.csv"),
        row.names = FALSE
    )

    message("========== Filter LR pathways ==========")

    obj <- find_lr_path(
        object = obj,
        lrpairs = lrpairs,
        pathways = pathways,
        if_doParallel = FALSE,
        use_n_cores = 1
    )

    candidate_lr <- obj@lr_path$lrpairs

    message("Candidate LR pairs: ", nrow(candidate_lr))

    write.csv(
        candidate_lr,
        file.path(out, "candidate_LR.csv"),
        row.names = FALSE
    )

    message("========== Native SpaTalk inference ==========")

    obj <- dec_cci_all(
        object = obj,
        n_neighbor = 10,
        min_pairs = 5,
        per_num = 1000,
        pvalue = 0.05,
        co_exp_ratio = 0.1,
        if_doParallel = FALSE,
        use_n_cores = 1
    )

    lr <- obj@lrpair
    tf <- obj@tf

    if (nrow(lr) > 0) {

        stopifnot(
            all(c(
                "ligand",
                "receptor",
                "celltype_sender",
                "celltype_receiver",
                "score"
            ) %in% colnames(lr)),
            all(is.finite(lr$score)),
            all(lr$score >= 0),
            all(lr$celltype_sender %in% labels),
            all(lr$celltype_receiver %in% labels),
            all(
                lr$celltype_sender !=
                lr$celltype_receiver
            )
        )
    }

    message("========== Export native results ==========")

    write.csv(
        lr,
        file.path(out, "SpaTalk_native_LR.csv"),
        row.names = FALSE
    )

    write.csv(
        tf,
        file.path(out, "SpaTalk_native_TF.csv"),
        row.names = FALSE
    )

    # Save support counts from native adjacent cell pairs.
    support <- data.frame(
        cluster_pair = names(obj@cellpair),
        n_cell_pairs = vapply(
            obj@cellpair,
            nrow,
            integer(1)
        )
    )

    write.csv(
        support,
        file.path(out, "native_cellpair_support.csv"),
        row.names = FALSE
    )

    saveRDS(
        obj,
        file.path(out, "SpaTalk_native.rds")
    )

    elapsed <- as.numeric(
        difftime(
            Sys.time(),
            start_time,
            units = "secs"
        )
    )

    qc <- list(
        fov = selected,
        n_input_cells = ncol(x),
        n_input_genes = nrow(x),
        n_effective_cells = ncol(actual_data),
        n_effective_genes = nrow(actual_data),
        n_clusters = length(unique(labels)),
        cluster_labels = sort(unique(labels)),
        n_candidate_lr = nrow(candidate_lr),
        n_native_lr = nrow(lr),
        n_native_tf = nrow(tf),
        n_neighbor = 10,
        min_pairs = 5,
        per_num = 1000,
        pvalue = 0.05,
        co_exp_ratio = 0.1,
        seed = 1000 + as.integer(selected),
        spatalk_version = as.character(
            packageVersion("SpaTalk")
        ),
        elapsed_seconds = elapsed,
        completed = TRUE
    )

    write_json(
        qc,
        file.path(out, "result_qc.json"),
        pretty = TRUE,
        auto_unbox = TRUE
    )

    print(qc)

    writeLines("PASS", done_file)

    message(
        "FOV ", selected,
        " FORMAL SPATALK COMPLETED"
    )

    invisible(NULL)
}

for (selected in selected_fovs) {

    run_one_fov(selected)

    gc()
}

message("\nREQUESTED FOV RUNS COMPLETED")
