"""Aggregate stat-test CSVs across temporal CV folds."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.pipeline_utils import (
    DATASET_MOVIELENS_1M,
    DATASET_MUSIC4ALL_ONION_2019,
    archive_existing_results_file,
    get_results_dir,
)
from experiments.run_stat_tests import fixed_pair_filename_stem


def main():
    ap = argparse.ArgumentParser(description="Aggregate Wilcoxon tables across cv_fold_* directories.")
    ap.add_argument("--dataset", type=str, default=DATASET_MOVIELENS_1M, choices=[DATASET_MOVIELENS_1M, DATASET_MUSIC4ALL_ONION_2019])
    ap.add_argument("--attribute", type=str, default="popularity")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lambda", dest="lambda_val", type=float, default=1.0)
    ap.add_argument("--cv-folds", type=int, default=5, help="Number of folds (0 .. cv-folds-1).")
    ap.add_argument(
        "--mode",
        type=str,
        default="sens-ins-grid",
        choices=["sens-ins-grid", "champion", "fixed-pair"],
        help="Which stat_tests output filename to load.",
    )
    ap.add_argument("--pair-sens", type=str, default="mw_l1", help="With --mode fixed-pair, must match run_stat_tests.")
    ap.add_argument("--pair-ins", type=str, default="hellinger", help="With --mode fixed-pair, must match run_stat_tests.")
    ap.add_argument(
        "--pair-value",
        type=str,
        default="ndcg",
        choices=["ndcg", "kl", "js"],
        help="With --mode fixed-pair, must match run_stat_tests --pair-value.",
    )
    ap.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold applied to raw wilcoxon_p when summarizing folds.",
    )
    args = ap.parse_args()

    lam = str(args.lambda_val).replace(".", "p")
    if args.mode == "champion":
        stem = f"stat_tests__ord_vs_nonord__attr={args.attribute}__lambda={lam}__k={args.k}"
    elif args.mode == "sens-ins-grid":
        stem = f"stat_tests__sens_ins_grid__attr={args.attribute}__lambda={lam}__k={args.k}"
    else:
        stem = fixed_pair_filename_stem(
            attribute=args.attribute,
            lam_token=lam,
            k=args.k,
            pair_value=args.pair_value,
            sens_metric=str(args.pair_sens).strip(),
            ins_metric=str(args.pair_ins).strip(),
        )

    dfs = []
    for k in range(args.cv_folds):
        p = get_results_dir(args.dataset, cv_fold=k) / f"{stem}.csv"
        if not p.exists():
            print(f"Warning: missing {p}", file=sys.stderr)
            continue
        df = pd.read_csv(p)
        df["cv_fold"] = k
        dfs.append(df)

    if not dfs:
        print("No CSVs found. Run run_stat_tests.py with matching --cv-fold for each fold.")
        sys.exit(1)

    all_df = pd.concat(dfs, ignore_index=True)
    all_df["_sig_raw"] = (all_df["wilcoxon_p"].astype(float) < args.alpha).astype(float)

    key_cols = ["dataset", "attribute", "model", "sens_metric", "insens_metric", "k", "lambda"]
    key_cols = [c for c in key_cols if c in all_df.columns]
    if "pair_value" in all_df.columns:
        key_cols = key_cols + ["pair_value"]

    summary = (
        all_df.groupby(key_cols, dropna=False)
        .agg(
            n_folds=("cv_fold", "count"),
            frac_p_lt_alpha=("_sig_raw", "mean"),
            median_wilcoxon_p=("wilcoxon_p", "median"),
            median_mean_diff=("mean_diff(sens-ins)", "median"),
            median_median_diff=("median_diff(sens-ins)", "median"),
        )
        .reset_index()
    )
    pos = (
        all_df.groupby(key_cols, dropna=False)["mean_diff(sens-ins)"]
        .apply(lambda s: float((s.astype(float) > 0).mean()))
        .reset_index(name="frac_mean_diff_positive")
    )
    summary = summary.merge(pos, on=key_cols)
    out_dir = get_results_dir(args.dataset, cv_fold=None)
    out_path = out_dir / f"{stem}__cv_aggregate__folds={args.cv_folds}.csv"
    archive_existing_results_file(out_path)
    summary.to_csv(out_path, index=False)
    print(f"Saved: {out_path} ({len(summary)} rows)")


if __name__ == "__main__":
    main()
