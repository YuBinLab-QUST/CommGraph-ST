# Rebuild the historical human ligand-receptor CSV.
# Input: CellChat 1.6.1 at the pinned upstream revision.
# Output: a verified CSV at the caller's path (default data/references).
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 1 || any(args %in% c("-h", "--help"))) {
  cat("Usage: Rscript scripts/reproducibility/rebuild_lr_reference.R [output.csv]\n")
  quit(status = if (length(args) > 1) 2 else 0)
}
main <- function(output) {
  revision <- "e4f68625b074247d619c2e488d33970cc531e17c"
  expected <- "1a079f8a6092beaa85eba2a8c2b6fab8a3c474a9fae0c989137e51691ea188c5"
  pkg <- utils::packageDescription("CellChat")
  if (!identical(pkg$Version, "1.6.1") ||
      !revision %in% c(pkg$RemoteSha, pkg$GithubSHA1)) {
    stop("Install CellChat 1.6.1 using the pinned GitHub revision in the documentation.")
  }
  if (!nzchar(Sys.which("sha256sum"))) stop("sha256sum is required.")
  if (file.exists(output)) stop("Refusing to overwrite output: ", output)
  env <- new.env()
  utils::data("CellChatDB.human", package = "CellChat", envir = env)
  columns <- c("ligand", "receptor")
  interactions <- env$CellChatDB.human$interaction
  if (!all(columns %in% names(interactions))) stop("Missing required LR columns.")
  pairs <- unique(interactions[, columns, drop = FALSE])
  if (!identical(names(pairs), columns) || nrow(pairs) != 1938L) {
    stop("Unexpected columns or row count.")
  }
  dir.create(dirname(output), recursive = TRUE, showWarnings = FALSE)
  tmp <- tempfile(".lr-reference-", tmpdir = dirname(output))
  on.exit(unlink(tmp), add = TRUE)
  utils::write.csv(pairs, file = tmp, row.names = FALSE)
  digest <- strsplit(system2("sha256sum", shQuote(tmp), stdout = TRUE)[1], " +")[[1]][1]
  if (!identical(digest, expected) || file.size(tmp) != 35776L) stop("Historical file identity check failed.")
  if (!file.link(tmp, output)) stop("Could not write output: ", output)
  cat("LR RECONSTRUCTION PASS\n", output, "\n1938 records; 35776 bytes; SHA256 ", digest, "\n", sep = "")
}
main(if (length(args)) args[[1]] else "data/references/lr_pairs_human.csv")
