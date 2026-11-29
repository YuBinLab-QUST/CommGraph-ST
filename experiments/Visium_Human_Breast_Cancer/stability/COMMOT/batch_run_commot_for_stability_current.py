# -*- coding: utf-8 -*-

"""
Batch-run stability experiments using the corrected primary COMMOT workflow.

Reuse the following components:
1. run_commot_baseline.py
2. export_commot_cluster_matrix.py

Use the same settings as the primary breast cancer experiment:
- run_commot_baseline.py applies normalize_total(1e4) and log1p.
- dis_thr = 800
- cluster_key = gnn_cluster
- Construct the cluster matrix using the sender and receiver
  aggregation procedure in export_commot_cluster_matrix.py.

Inputs
    stability/
        subsample_60/subsample_60_rep1.h5ad
        ...
        subsample_90/subsample_90_rep3.h5ad

Outputs
    stability_commot_current/
        subsample_60/
            rep1/
            rep2/
            rep3/
        ...
"""

import os
import sys
import argparse
import subprocess
import pandas as pd


def run_command(cmd):
    print("\n" + "=" * 70)
    print("RUN:")
    print(" ".join(cmd))
    print("=" * 70)

    subprocess.run(cmd, check=True)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stability_root",
        required=True,
        help="Directory containing subsample_60/70/80/90"
    )

    parser.add_argument(
        "--out_root",
        required=True,
        help="Output directory for COMMOT stability results"
    )

    parser.add_argument(
        "--cluster_key",
        default="gnn_cluster"
    )

    parser.add_argument(
        "--dis_thr",
        type=float,
        default=800.0
    )

    parser.add_argument(
        "--topk_lr",
        type=int,
        default=10
    )

    args = parser.parse_args()

    os.makedirs(args.out_root, exist_ok=True)

    fractions = [60, 70, 80, 90]
    reps = [1, 2, 3]

    summary_rows = []

    for frac in fractions:

        for rep in reps:

            input_h5ad = os.path.join(
                args.stability_root,
                f"subsample_{frac}",
                f"subsample_{frac}_rep{rep}.h5ad"
            )

            if not os.path.exists(input_h5ad):
                raise FileNotFoundError(
                    f"Input not found: {input_h5ad}"
                )

            rep_outdir = os.path.join(
                args.out_root,
                f"subsample_{frac}",
                f"rep{rep}"
            )

            os.makedirs(rep_outdir, exist_ok=True)

            print("\n\n")
            print("#" * 70)
            print(
                f"COMMOT stability: "
                f"{frac}% - rep{rep}"
            )
            print("#" * 70)

            # -------------------------------------------------
            # Step 1
            # Use the COMMOT script from the primary experiment.
            # -------------------------------------------------

            cmd_run = [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "baselines", "run_commot_baseline.py"),

                "--h5ad",
                input_h5ad,

                "--cluster_key",
                args.cluster_key,

                "--outdir",
                rep_outdir,

                "--dis_thr",
                str(args.dis_thr)
            ]

            run_command(cmd_run)

            commot_h5ad = os.path.join(
                rep_outdir,
                "commot_result.h5ad"
            )

            if not os.path.exists(commot_h5ad):
                raise FileNotFoundError(
                    f"COMMOT output not found: {commot_h5ad}"
                )

            # -------------------------------------------------
            # Step 2
            # Use the sender and receiver exporter from the primary experiment.
            # -------------------------------------------------

            cmd_export = [
                sys.executable,
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "baselines", "export_commot_cluster_matrix.py"),

                "--commot_h5ad",
                commot_h5ad,

                "--cluster_key",
                args.cluster_key,

                "--outdir",
                rep_outdir,

                "--topk_lr",
                str(args.topk_lr)
            ]

            run_command(cmd_export)

            matrix_path = os.path.join(
                rep_outdir,
                "cluster_commot_matrix.csv"
            )

            pairs_path = os.path.join(
                rep_outdir,
                "cluster_commot_pairs.csv"
            )

            if not os.path.exists(matrix_path):
                raise FileNotFoundError(
                    f"Matrix not generated: {matrix_path}"
                )

            summary_rows.append({
                "fraction": frac,
                "rep": rep,
                "input_h5ad": input_h5ad,
                "commot_h5ad": commot_h5ad,
                "cluster_matrix": matrix_path,
                "cluster_pairs": pairs_path,
                "dis_thr": args.dis_thr,
                "cluster_key": args.cluster_key
            })

    summary_df = pd.DataFrame(summary_rows)

    summary_path = os.path.join(
        args.out_root,
        "run_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("✅ Current COMMOT stability pipeline finished.")
    print("Total runs:", len(summary_df))
    print("Summary:", summary_path)
    print("=" * 70)


if __name__ == "__main__":
    main()