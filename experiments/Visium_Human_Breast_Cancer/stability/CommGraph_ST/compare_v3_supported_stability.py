# -*- coding: utf-8 -*-

"""
Purpose

    Compare V3 inference results between the full dataset and subsamples to evaluate stability.

Purpose

    Evaluate whether CommGraph-ST cell-to-cell communication inference
    remains consistent across different spot retention fractions.


Inputs

    --full_pairs:

        V3 outputs for the full dataset:

        cluster_lr_graph_pairs.csv


    --sub_pairs:

        V3 outputs for the subsamples:

        cluster_lr_graph_pairs.csv


Outputs

    stability_summary.csv

    Includes:

        score_spearman
        score_pearson

        Top-K recall
        Top-K jaccard

        n_edges correlation


Evaluation metrics:

    1. Agreement between cluster-pair communication scores

    2. Top-K interaction recovery

    3. Stability of spatial edge support (n_edges)


"""


import os
import argparse

import numpy as np
import pandas as pd

from scipy.stats import spearmanr, pearsonr



def load_pairs(path):

    df = pd.read_csv(path)

    required = [
        "cluster_i",
        "cluster_j",
        "n_edges",
        "mean_score"
    ]

    for c in required:

        if c not in df.columns:
            raise ValueError(
                f"{c} not found in {path}"
            )


    df["cluster_i"] = df["cluster_i"].astype(str)
    df["cluster_j"] = df["cluster_j"].astype(str)


    return df



def make_pair_key(df):

    return (
        df["cluster_i"]
        +
        "_"
        +
        df["cluster_j"]
    )



def align_pairs(full, sub):

    full = full.copy()
    sub = sub.copy()


    full["pair"] = make_pair_key(full)
    sub["pair"] = make_pair_key(sub)


    common = sorted(
        set(full["pair"])
        &
        set(sub["pair"])
    )


    full = (
        full[full["pair"].isin(common)]
        .sort_values("pair")
        .reset_index(drop=True)
    )

    sub = (
        sub[sub["pair"].isin(common)]
        .sort_values("pair")
        .reset_index(drop=True)
    )


    return full, sub



def safe_corr(x,y):

    x=np.asarray(x,dtype=float)
    y=np.asarray(y,dtype=float)


    sp = spearmanr(x,y)

    pe = pearsonr(x,y)


    return (
        sp.statistic,
        pe.statistic
    )



def topk_pairs(df,k):

    """

    Exclude cluster self-loops.

    """

    tmp=df.copy()

    tmp=tmp[
        tmp.cluster_i != tmp.cluster_j
    ]


    tmp=(
        tmp
        .sort_values(
            "mean_score",
            ascending=False
        )
        .head(k)
    )


    return set(
        tmp["pair"]
    )



def topk_metrics(full,sub,k):


    full_top = topk_pairs(
        full,
        k
    )

    sub_top = topk_pairs(
        sub,
        k
    )


    inter=len(
        full_top & sub_top
    )


    union=len(
        full_top | sub_top
    )


    return {

        "topk":k,

        "intersection":inter,

        "recall":
            inter /
            len(full_top)
            if len(full_top)>0
            else 0,


        "jaccard":
            inter /
            union
            if union>0
            else 0

    }



def main():


    parser=argparse.ArgumentParser()


    parser.add_argument(
        "--full_pairs",
        required=True
    )


    parser.add_argument(
        "--sub_pairs",
        required=True
    )


    parser.add_argument(
        "--outdir",
        required=True
    )


    args=parser.parse_args()



    os.makedirs(
        args.outdir,
        exist_ok=True
    )



    print("=== Load pair tables ===")


    full=load_pairs(
        args.full_pairs
    )


    sub=load_pairs(
        args.sub_pairs
    )


    print(
        "Full pairs:",
        full.shape
    )


    print(
        "Sub pairs:",
        sub.shape
    )



    full,sub=align_pairs(
        full,
        sub
    )


    print(
        "Aligned pairs:",
        full.shape
    )



    print(
        "=== Correlation ==="
    )


    score_sp,score_pe=safe_corr(
        full["mean_score"],
        sub["mean_score"]
    )


    edge_sp,edge_pe=safe_corr(
        full["n_edges"],
        sub["n_edges"]
    )



    rows=[]


    for k in [10,20,30]:


        m=topk_metrics(
            full,
            sub,
            k
        )


        row={

            "score_spearman":
                score_sp,


            "score_pearson":
                score_pe,


            "edge_spearman":
                edge_sp,


            "edge_pearson":
                edge_pe,


            "topk":
                k,


            "intersection":
                m["intersection"],


            "topk_recall":
                m["recall"],


            "jaccard":
                m["jaccard"],


            "n_pairs":
                len(full)

        }


        rows.append(row)



    out=pd.DataFrame(rows)



    csv_path=os.path.join(
        args.outdir,
        "stability_summary.csv"
    )


    out.to_csv(
        csv_path,
        index=False
    )



    txt_path=os.path.join(
        args.outdir,
        "stability_summary.txt"
    )


    with open(txt_path,"w") as f:


        f.write(
            "=== V3 supported stability ===\n\n"
        )


        f.write(
            f"score Spearman = {score_sp:.4f}\n"
        )


        f.write(
            f"score Pearson = {score_pe:.4f}\n"
        )


        f.write(
            f"edge Spearman = {edge_sp:.4f}\n"
        )


        f.write(
            f"edge Pearson = {edge_pe:.4f}\n\n"
        )


        for _,r in out.iterrows():

            f.write(
                f"Top {int(r.topk)}\n"
            )

            f.write(
                f"Recall={r.topk_recall:.4f}\n"
            )

            f.write(
                f"Jaccard={r.jaccard:.4f}\n\n"
            )



    print(
        "✅ V3 supported stability finished."
    )


    print(
        "Saved:",
        csv_path
    )



if __name__=="__main__":

    main()