# Purpose: verify consistency between native RDS and CSV results.
# Input: Giotto_CCC_result.rds and Giotto_CCC_result.csv.
# Output: consistency verification marker.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
fix <- args[1]
marker_dir <- args[2]
dir.create(marker_dir, recursive = TRUE, showWarnings = FALSE)

rds <- as.data.frame(
    readRDS(file.path(
        fix, "results", "Giotto_CCC_result.rds"
    ))
)

csv <- read.csv(
    file.path(
        fix, "results", "Giotto_CCC_result.csv"
    ),
    check.names = FALSE
)

stopifnot(
    identical(dim(rds), dim(csv)),
    identical(names(rds), names(csv)),
    nrow(rds) == 43200
)

for (nm in names(rds)) {

    if (is.numeric(rds[[nm]]) &&
        is.numeric(csv[[nm]])) {

        stopifnot(isTRUE(all.equal(
            as.numeric(rds[[nm]]),
            as.numeric(csv[[nm]]),
            tolerance = 1e-10
        )))

    } else {

        stopifnot(identical(
            as.character(rds[[nm]]),
            as.character(csv[[nm]])
        ))
    }
}

writeLines(
    "PASS",
    file.path(
        marker_dir,
        "RDS_CSV_CONSISTENCY_SUCCESS"
    )
)

cat("RDS records:", nrow(rds), "\n")
cat("CSV records:", nrow(csv), "\n")
cat("GIOTTO RDS CSV CONSISTENCY: PASS\n")

