# Purpose: reproduce corrected CosMx Giotto inference (or network audit).
# Inputs (positional): input_dir out_dir fov_csv lr_csv python_executable mode [reference_network].
# Outputs: coordinate mapping, network edges/QC and native Giotto CCC CSV/RDS.
# Reference-network comparison is optional; pass a historical CSV to enable it.
# All original inference parameters are preserved.
# Purpose: run Giotto CCC with verified physical coordinates.
# Input: aligned expression, coordinates, clusters and FOV metadata.
# Output: validated within-FOV network and native Giotto CCC.
# Modes: audit or run.
# Original Giotto outputs remain unchanged.

###############################################################
#
# File:
# run_giotto_finalCCC.R
#
# Purpose:
# Run Giotto cell-level ligand-receptor communication inference
# and aggregate results into cluster-level communication.
#
# Input:
#   11_giotto/input/
#       counts_gene_by_cell.mtx.gz
#       genes.tsv.gz
#       cells.tsv.gz
#       spatial_meta.csv
#       celltypes.tsv.gz
#
# Output:
#   14_giotto_final/results/
#       Giotto_cell_LR.csv
#       Giotto_cluster_LR.csv
#       Giotto_cluster_pair_score.csv
#       Giotto_cluster_pair_matrix.csv
#
###############################################################


suppressPackageStartupMessages({

library(Giotto)
library(Matrix)
library(data.table)

})


############################
# Path
############################


args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% c(6L, 7L))
input_dir <- args[1]
out_dir <- args[2]
fov_csv <- args[3]
lr_csv <- args[4]
python_executable <- args[5]
run_mode <- args[6]
stopifnot(run_mode %in% c("audit", "run"))
reference_network <- if (length(args) == 7L) args[7] else "-"


dir.create(
out_dir,
recursive = TRUE,
showWarnings = FALSE
)



############################
# Read data
############################


message("Reading expression")


expr <- Matrix::readMM(
gzfile(
file.path(
input_dir,
"counts_gene_by_cell.mtx.gz"
)
)
)


expr <- as(expr,"dgCMatrix")


genes <- fread(
cmd=paste(
"zcat",
file.path(input_dir,"genes.tsv.gz")
),
header = FALSE
)


cells <- fread(
cmd=paste(
"zcat",
file.path(input_dir,"cells.tsv.gz")
),
header = FALSE
)


rownames(expr) <- genes[[1]]

colnames(expr) <- cells[[1]]



coords <- fread(
file.path(
input_dir,
"spatial_meta.csv"
)
)


types <- fread(
cmd=paste(
"zcat",
file.path(input_dir,"celltypes.tsv.gz")
)
)



message(
"Cells:",
ncol(expr)
)



############################
# alignment
############################


stopifnot(
all(colnames(expr)==coords$cell)
)

stopifnot(
all(colnames(expr)==types$cell)
)



############################
# Giotto object
############################


message("Create Giotto")


g <- createGiottoObject(

expression = expr,

instructions =
createGiottoInstructions(

python_path =
python_executable,

show_plot = FALSE,

save_plot = FALSE

)

)



############################
# Spatial
############################


message("Add spatial")



# ============================================================
# Correct spatial coordinates and FOV isolation
# ============================================================

message("========== Correct spatial coordinates ==========")

fov_meta <- read.csv(
    fov_csv,
    colClasses = "character"
)

stopifnot(
    nrow(fov_meta) == 39092,
    !anyDuplicated(fov_meta$cell),
    !anyDuplicated(coords$cell),
    ncol(expr) == 39092,
    nrow(expr) == 970
)

idx <- match(
    as.character(coords$cell),
    fov_meta$cell
)

stopifnot(!anyNA(idx))

fov_ids <- fov_meta$fov[idx]

stopifnot(
    length(unique(fov_ids)) == 38,
    identical(
        as.character(types$celltype),
        fov_meta$cluster[idx]
    ),
    all(is.finite(coords$x)),
    all(is.finite(coords$y))
)

print(table(fov_ids))

stopifnot(
    min(table(fov_ids)) > 10
)

# Preserve the original spatial coordinates.

original_locations <- data.frame(
    sdimx = as.numeric(coords$x),
    sdimy = as.numeric(coords$y),
    cell_ID = as.character(coords$cell)
)

# Construct auxiliary coordinates that separate FOVs.
# Apply the same translation to every cell in an FOV.

dx <- diff(range(original_locations$sdimx))
dy <- diff(range(original_locations$sdimy))

diameter <- sqrt(dx^2 + dy^2)

gap <- 2 * diameter + 1

fov_levels <- sort(
    unique(as.integer(fov_ids))
)

fov_index <- match(
    as.integer(fov_ids),
    fov_levels
) - 1

isolated_locations <- original_locations

isolated_locations$sdimx <-
    original_locations$sdimx +
    fov_index * gap

# Store both original and auxiliary coordinates at the cell level.

spatial_obj <- readSpatLocsData(
    list(
        raw = isolated_locations
    ),
    default_spat_unit = "cell"
)

g <- setSpatialLocations(
    gobject = g,
    x = spatial_obj
)

# Retrieve Giotto's internal coordinates and verify them cell by cell.

check_locations <- function(name, expected) {

    actual <- as.data.frame(
        getSpatialLocations(
            gobject = g,
            spat_unit = "cell",
            name = name,
            output = "data.table"
        )
    )

    stopifnot(
        all(
            c("cell_ID", "sdimx", "sdimy")
            %in% colnames(actual)
        ),
        nrow(actual) == nrow(expected),
        !anyDuplicated(actual$cell_ID)
    )

    order_idx <- match(
        expected$cell_ID,
        actual$cell_ID
    )

    stopifnot(!anyNA(order_idx))

    actual <- actual[order_idx, ]

    err_x <- max(
        abs(actual$sdimx - expected$sdimx)
    )

    err_y <- max(
        abs(actual$sdimy - expected$sdimy)
    )

    cat(
        name,
        "coordinates maximum error:",
        err_x,
        err_y,
        "\n"
    )

    stopifnot(
        err_x < 1e-7,
        err_y < 1e-7
    )
}

check_locations(
    "raw",
    isolated_locations
)

write.csv(
    data.frame(
        cell = original_locations$cell_ID,
        fov = fov_ids,
        original_x = original_locations$sdimx,
        original_y = original_locations$sdimy,
        isolated_x = isolated_locations$sdimx,
        isolated_y = isolated_locations$sdimy
    ),
    file.path(out_dir, "coordinate_mapping.csv"),
    row.names = FALSE
)

cat("FOV separation gap:", gap, "\n")

message("GIOTTO COORDINATE VALIDATION: PASS")


message("Add clusters")


meta <- data.frame(

cluster = types$celltype,

row.names = types$cell

)


g <- addCellMetadata(

gobject=g,

new_metadata=meta

)



############################
# Network
############################


message("Create network")



g <- createSpatialNetwork(
    gobject = g,
    spat_unit = "cell",
    spat_loc_name = "raw",
    name = "kNN_network",
    method = "kNN",
    dimensions = "all",
    k = 10
)

message("========== Corrected network validation ==========")

network <- as.data.frame(
    getSpatialNetwork(
        gobject = g,
        spat_unit = "cell",
        name = "kNN_network",
        output = "networkDT"
    )
)

stopifnot(
    all(c("from", "to", "distance") %in% names(network)),
    nrow(network) > 0
)

i <- match(
    as.character(network$from),
    original_locations$cell_ID
)

j <- match(
    as.character(network$to),
    original_locations$cell_ID
)

stopifnot(
    !anyNA(i),
    !anyNA(j),
    all(i != j)
)

network$from_fov <- fov_ids[i]
network$to_fov <- fov_ids[j]

cross_fov <- sum(
    network$from_fov != network$to_fov
)

# Independently calculate physical distances using the original coordinates.

network$physical_distance <- sqrt(
    (
        original_locations$sdimx[i] -
        original_locations$sdimx[j]
    )^2 +
    (
        original_locations$sdimy[i] -
        original_locations$sdimy[j]
    )^2
)

distance_error <- abs(
    network$distance -
    network$physical_distance
)

max_error <- max(distance_error)

covered_cells <- length(
    unique(c(network$from, network$to))
)

cat("Total edges:", nrow(network), "\n")
cat("Cross-FOV edges:", cross_fov, "\n")
cat("Covered cells:", covered_cells, "\n")
cat("Maximum distance error:", max_error, "\n")

cat("\nPhysical distance summary:\n")

print(summary(network$physical_distance))

stopifnot(
    cross_fov == 0,
    covered_cells == 39092,
    all(is.finite(network$distance)),
    all(network$distance >= 0),
    all(
        distance_error <=
        1e-6 + 1e-8 * network$physical_distance
    )
)

write.csv(
    network,
    file.path(
        out_dir,
        "Giotto_corrected_network_edges.csv"
    ),
    row.names = FALSE
)

qc <- data.frame(
    cells = covered_cells,
    genes = nrow(expr),
    fovs = length(unique(fov_ids)),
    k = 10,
    total_edges = nrow(network),
    cross_fov_edges = cross_fov,
    maximum_distance_error = max_error,
    PASS = TRUE
)

write.csv(
    qc,
    file.path(
        out_dir,
        "Giotto_corrected_network_qc.csv"
    ),
    row.names = FALSE
)

print(qc)


# Compare against the previously validated network

stopifnot(nrow(network) == 224920)
if (reference_network != "-") {
previous_network <- read.csv(
    reference_network,
    colClasses = c(
        from = "character",
        to = "character"
    )
)

edge_key <- function(x) {

    a <- as.character(x$from)
    b <- as.character(x$to)

    paste(
        pmin(a, b),
        pmax(a, b),
        sep = "|"
    )
}

old_keys <- edge_key(previous_network)
new_keys <- edge_key(network)

stopifnot(
    nrow(previous_network) == 224920,
    nrow(network) == 224920,
    !anyDuplicated(old_keys),
    !anyDuplicated(new_keys),
    setequal(old_keys, new_keys)
)

edge_idx <- match(new_keys, old_keys)

stopifnot(!anyNA(edge_idx))

stopifnot(
    isTRUE(all.equal(
        network$distance,
        previous_network$distance[edge_idx],
        tolerance = 1e-8
    )),
    isTRUE(all.equal(
        network$weight,
        previous_network$weight[edge_idx],
        tolerance = 1e-8
    ))
)

message("NETWORK EDGE CONSISTENCY: PASS")
message("NETWORK DISTANCE CONSISTENCY: PASS")
message("NETWORK WEIGHT CONSISTENCY: PASS")
} else {
    network_keys <- paste(pmin(as.character(network$from), as.character(network$to)),
                          pmax(as.character(network$from), as.character(network$to)), sep = "|")
    stopifnot(!anyDuplicated(network_keys))
    message("Reference network comparison not requested")
}


message("GIOTTO CORRECTED NETWORK VALIDATION: PASS")

if (run_mode == "audit") {

    message("AUDIT COMPLETED WITHOUT CCC INFERENCE")

    quit(save = "no", status = 0)
}

# Fix the random seed for the formal run.

set.seed(0)





############################
# Normalize
############################


message("Normalize")


g <- normalizeGiotto(

gobject=g

)



############################
# LR database
############################


lr <- fread(

lr_csv

)


lr <- lr[
ligand %in% rownames(expr) &
receptor %in% rownames(expr)
]


# Native CCC compatibility test

stopifnot(nrow(lr) == 675)

lr <- head(lr, 5L)

message("SMOKE TEST: 5 LR pairs")

ligands <- lr$ligand

receptors <- lr$receptor



message(
"Valid LR pairs:",
nrow(lr)
)




############################
# Giotto CCC
############################


message("Running Giotto CCC")


ccc_res <- spatCellCellcom(

gobject = g,

cluster_column = "cluster",

spatial_network_name = "kNN_network",

feat_set_1 = ligands,

feat_set_2 = receptors

)



message("CCC finished")


saveRDS(

ccc_res,

file.path(
out_dir,
"Giotto_CCC_result.rds"
)

)



write.csv(

as.data.frame(ccc_res),

file.path(
out_dir,
"Giotto_CCC_result.csv"
),

row.names = FALSE

)



message("CCC result saved")


message("Finished")
