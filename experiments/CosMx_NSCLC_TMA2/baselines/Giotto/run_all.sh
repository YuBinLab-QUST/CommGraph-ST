#!/bin/bash

# ============================================================
# Purpose
# Run the Giotto compatibility test before launching the formal experiment.
#
# Inputs
# 1. R script for the small-scale compatibility test
# 2. R script for formal Giotto communication inference
#
# Outputs
# 1. Small-scale test results and logs
# 2. Formal CCC results and logs
# 3. SMOKE_SUCCESS and SUCCESS completion markers
# ============================================================

set -euo pipefail

# Inputs: Giotto input directory, FOV CSV, LR CSV, output root, conda R environment,
# and optional reference network CSV. Outputs: smoke_results, results, logs and markers.
if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
    echo "Usage: bash run_all.sh INPUT_DIR FOV_CSV LR_CSV OUT_ROOT R_ENV [REFERENCE_NETWORK]" >&2
    exit 2
fi
INPUT_DIR="$1"
FOV_CSV="$2"
LR_CSV="$3"
FIX="$4"
R_ENV="$5"
REF_NETWORK="${6:--}"
CONDA="${CONDA_EXE:-conda}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$FIX"

exec 9>"$FIX/run.lock"

flock -n 9 || {
    echo "ERROR: Task already running"
    exit 1
}

test ! -e "$FIX/results/Giotto_CCC_result.csv"
test ! -e "$FIX/results/Giotto_CCC_result.rds"

export CUDA_VISIBLE_DEVICES=""

echo "========== Smoke test =========="
date

"$CONDA" run --no-capture-output \
    -p "$R_ENV" \
    Rscript --vanilla \
    "$SCRIPT_DIR/run_giotto_smoke_test.R" \
    "$INPUT_DIR" "$FIX/smoke_results" "$FOV_CSV" "$LR_CSV" "$R_ENV/bin/python" run "$REF_NETWORK" \
    2>&1 | tee "$FIX/smoke_test.log"

test -s "$FIX/smoke_results/Giotto_CCC_result.csv"
test -s "$FIX/smoke_results/Giotto_CCC_result.rds"

python3 - "$FIX/smoke_results/Giotto_CCC_result.csv" <<'PY'
import csv
import math
import sys

with open(sys.argv[1], newline="") as f:

    reader = csv.DictReader(f)

    required = {
        "lig_cell_type",
        "rec_cell_type",
        "ligand",
        "receptor",
        "LR_expr",
    }

    assert required.issubset(reader.fieldnames)

    rows = list(reader)

    assert len(rows) > 0

    valid = 0

    for row in rows:

        try:
            valid += int(
                math.isfinite(float(row["LR_expr"]))
            )
        except (ValueError, TypeError):
            pass

    assert valid > 0

    print("Smoke test records:", len(rows))
    print("Finite LR scores:", valid)

print("GIOTTO SMOKE TEST: PASS")
PY

echo "PASS" > "$FIX/SMOKE_SUCCESS"

echo "========== Formal Giotto experiment =========="
date

"$CONDA" run --no-capture-output \
    -p "$R_ENV" \
    Rscript --vanilla \
    "$SCRIPT_DIR/run_giotto_retry02.R" \
    "$INPUT_DIR" "$FIX/results" "$FOV_CSV" "$LR_CSV" "$R_ENV/bin/python" run "$REF_NETWORK" \
    2>&1 | tee "$FIX/giotto_formal_run.log"

test -s "$FIX/results/Giotto_CCC_result.csv"
test -s "$FIX/results/Giotto_CCC_result.rds"

echo "PASS" > "$FIX/SUCCESS"

echo "GIOTTO FORMAL RUN COMPLETED"
date
