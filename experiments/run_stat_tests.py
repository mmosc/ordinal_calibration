"""Paired Wilcoxon tests on per-user Step 2 outputs (order-sensitive vs insensitive)."""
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
from calibration.metrics import ORDER_INSENSITIVE as _ORDER_INSENSITIVE_DEF
from calibration.metrics import ORDER_SENSITIVE as _ORDER_SENSITIVE_DEF
from evaluation.stat_tests import paired_wilcoxon_with_ci

ORDER_SENSITIVE_LIST = list(_ORDER_SENSITIVE_DEF)
ORDER_INSENSITIVE_LIST = list(_ORDER_INSENSITIVE_DEF)
ORDER_SENSITIVE = set(ORDER_SENSITIVE_LIST)
ORDER_INSENSITIVE = set(ORDER_INSENSITIVE_LIST)

DEFAULT_FIXED_PAIR_SENS = "mw_l1"
DEFAULT_FIXED_PAIR_INS = "js"
PAIR_VALUE_CHOICES = ("ndcg", "kl", "js", "mw_l1")


def _pair_value_column(pair_value: str, k: int) -> str:
    if pair_value == "ndcg":
        return f"ndcg@{k}"
    if pair_value in ("kl", "js", "mw_l1"):
        return pair_value
    raise ValueError(f"pair_value must be one of {PAIR_VALUE_CHOICES}, got {pair_value!r}")


def fixed_pair_filename_stem(
    *,
    attribute: str,
    lam_token: str,
    k: int,
    pair_value: str,
    sens_metric: str,
    ins_metric: str,
) -> str:
    return (
        f"stat_tests__fixed_pair__sens={sens_metric}__ins={ins_metric}__value={pair_value}"
        f"__attr={attribute}__lambda={lam_token}__k={k}"
    )


def _load_summary(results_dir: Path, model: str, attribute: str) -> pd.DataFrame:
    from experiments.pipeline_utils import experiment_results_csv_path

    path = experiment_results_csv_path(results_dir, model, attribute)
    if not path.is_file():
        path = results_dir / f"experiment_results_{model}_{attribute}.csv"
    return pd.read_csv(path)


def _pick_best_metric(df: pd.DataFrame, *, metric_set: set[str], k_col: str, lambda_val: float) -> str:
    d = df.copy()
    d.columns = [c.strip() for c in d.columns]
    d["metric"] = d["metric"].astype(str).str.strip()
    d = d[(d["lambda"] == lambda_val) & (d["metric"].isin(metric_set))]
    if d.empty:
        raise ValueError("No rows for requested metric set / lambda.")
    return str(d.loc[d[k_col].astype(float).idxmax(), "metric"])


def _per_user_path(results_dir: Path, attribute: str, model: str, metric: str, lambda_val: float) -> Path:
    from experiments.results_layout import per_user_metric_path

    return per_user_metric_path(results_dir, attribute, model, metric, lambda_val)


def _paired_column_test(
    results_dir: Path,
    attribute: str,
    model: str,
    lambda_val: float,
    value_col: str,
    sens_metric: str,
    insens_metric: str,
    *,
    dataset: str,
    k: int,
    pair_value: str | None = None,
) -> dict:
    p_sens = _per_user_path(results_dir, attribute, model, sens_metric, lambda_val)
    p_ins = _per_user_path(results_dir, attribute, model, insens_metric, lambda_val)
    if not p_sens.exists() or not p_ins.exists():
        raise FileNotFoundError(
            f"Missing per-user files for {model} ({sens_metric} vs {insens_metric}). Expected:\n"
            f"  {p_sens}\n  {p_ins}\nRe-run Step 2 with --save-per-user."
        )
    df_a = pd.read_csv(p_sens)
    df_b = pd.read_csv(p_ins)
    df_a.columns = [c.strip() for c in df_a.columns]
    df_b.columns = [c.strip() for c in df_b.columns]
    vc = value_col.strip()
    if vc not in df_a.columns:
        raise FileNotFoundError(
            f"Column `{vc}` missing in per-user file for {model} ({sens_metric}): {p_sens}"
        )
    if vc not in df_b.columns:
        raise FileNotFoundError(
            f"Column `{vc}` missing in per-user file for {model} ({insens_metric}): {p_ins}"
        )
    merged = df_a[["user_id", vc]].merge(
        df_b[["user_id", vc]], on="user_id", how="inner", suffixes=("_sens", "_ins")
    )
    res = paired_wilcoxon_with_ci(merged[f"{vc}_sens"], merged[f"{vc}_ins"])
    row: dict = {
        "dataset": dataset,
        "attribute": attribute,
        "model": model,
        "k": k,
        "lambda": lambda_val,
        "sens_metric": sens_metric,
        "insens_metric": insens_metric,
        "n_users": res.n,
        "mean_diff(sens-ins)": res.mean_diff,
        "median_diff(sens-ins)": res.median_diff,
        "wilcoxon_p": res.wilcoxon_p,
        "ci_low_mean_diff": res.ci_low,
        "ci_high_mean_diff": res.ci_high,
    }
    if pair_value is not None:
        row["pair_value"] = pair_value
    return row


def run_champion(
    results_dir: Path,
    *,
    attribute: str,
    dataset: str,
    k: int,
    lambda_val: float,
    models: list[str],
) -> pd.DataFrame:
    k_col = f"ndcg@{k}"
    rows = []
    for model in models:
        try:
            summ = _load_summary(results_dir, model, attribute)
        except FileNotFoundError:
            continue
        best_sens = _pick_best_metric(summ, metric_set=ORDER_SENSITIVE, k_col=k_col, lambda_val=lambda_val)
        best_ins = _pick_best_metric(summ, metric_set=ORDER_INSENSITIVE, k_col=k_col, lambda_val=lambda_val)
        rows.append(
            _paired_column_test(
                results_dir,
                attribute,
                model,
                lambda_val,
                k_col,
                best_sens,
                best_ins,
                dataset=dataset,
                k=k,
            )
        )
    return pd.DataFrame(rows)


def run_sens_ins_grid(
    results_dir: Path,
    *,
    attribute: str,
    dataset: str,
    k: int,
    lambda_val: float,
    models: list[str],
) -> pd.DataFrame:
    k_col = f"ndcg@{k}"
    rows = []
    for model in models:
        try:
            _load_summary(results_dir, model, attribute)
        except FileNotFoundError:
            continue
        for sens in ORDER_SENSITIVE_LIST:
            for ins in ORDER_INSENSITIVE_LIST:
                rows.append(
                    _paired_column_test(
                        results_dir,
                        attribute,
                        model,
                        lambda_val,
                        k_col,
                        sens,
                        ins,
                        dataset=dataset,
                        k=k,
                    )
                )
    return pd.DataFrame(rows)


def run_fixed_pair(
    results_dir: Path,
    *,
    attribute: str,
    dataset: str,
    k: int,
    lambda_val: float,
    models: list[str],
    pair_value: str,
    sens_metric: str,
    ins_metric: str,
) -> pd.DataFrame:
    value_col = _pair_value_column(pair_value, k)
    rows: list[dict] = []
    for model in models:
        try:
            _load_summary(results_dir, model, attribute)
        except FileNotFoundError:
            continue
        try:
            rows.append(
                _paired_column_test(
                    results_dir,
                    attribute,
                    model,
                    lambda_val,
                    value_col,
                    sens_metric,
                    ins_metric,
                    dataset=dataset,
                    k=k,
                    pair_value=pair_value,
                )
            )
        except FileNotFoundError:
            continue
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Paired Wilcoxon tests on per-user NDCG@K (Step 2 --save-per-user).")
    ap.add_argument(
        "--mode",
        type=str,
        default="champion",
        choices=["champion", "sens-ins-grid", "fixed-pair"],
        help="champion: best sens vs best ins by mean NDCG; sens-ins-grid: all 3×3 sens×ins pairs per model; "
        "fixed-pair: same sens/ins metrics for every model (see --pair-*).",
    )
    ap.add_argument(
        "--pair-sens",
        type=str,
        default=DEFAULT_FIXED_PAIR_SENS,
        help="Step-2 training metric name for the order-sensitive side (fixed-pair mode).",
    )
    ap.add_argument(
        "--pair-ins",
        type=str,
        default=DEFAULT_FIXED_PAIR_INS,
        help="Step-2 training metric name for the order-insensitive side (fixed-pair mode).",
    )
    ap.add_argument(
        "--pair-value",
        type=str,
        default="ndcg",
        choices=list(PAIR_VALUE_CHOICES),
        help="Per-user outcome: ndcg@K, or calibration-on-list kl / js (fixed-pair mode).",
    )
    ap.add_argument("--attribute", type=str, default="popularity")
    ap.add_argument(
        "--dataset",
        type=str,
        default=DATASET_MOVIELENS_1M,
        choices=[DATASET_MOVIELENS_1M, DATASET_MUSIC4ALL_ONION_2019],
    )
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lambda", dest="lambda_val", type=float, default=1.0)
    ap.add_argument("--models", nargs="*", default=["BPR", "ALS", "ItemKNN", "DeepMF"])
    ap.add_argument(
        "--cv-fold",
        type=int,
        default=None,
        metavar="K",
        help="Read results from cv_fold_<K>/ (must match Step 1/2 --cv-fold). Omit for default results root.",
    )
    args = ap.parse_args()

    results_dir = get_results_dir(args.dataset, cv_fold=args.cv_fold)

    lam = str(args.lambda_val).replace(".", "p")

    if args.mode == "champion":
        out = run_champion(
            results_dir,
            attribute=args.attribute,
            dataset=args.dataset,
            k=args.k,
            lambda_val=args.lambda_val,
            models=list(args.models),
        )
        filename_stem = f"stat_tests__ord_vs_nonord__attr={args.attribute}__lambda={lam}__k={args.k}"
    elif args.mode == "sens-ins-grid":
        out = run_sens_ins_grid(
            results_dir,
            attribute=args.attribute,
            dataset=args.dataset,
            k=args.k,
            lambda_val=args.lambda_val,
            models=list(args.models),
        )
        filename_stem = f"stat_tests__sens_ins_grid__attr={args.attribute}__lambda={lam}__k={args.k}"
    else:
        out = run_fixed_pair(
            results_dir,
            attribute=args.attribute,
            dataset=args.dataset,
            k=args.k,
            lambda_val=args.lambda_val,
            models=list(args.models),
            pair_value=args.pair_value,
            sens_metric=str(args.pair_sens).strip(),
            ins_metric=str(args.pair_ins).strip(),
        )
        filename_stem = fixed_pair_filename_stem(
            attribute=args.attribute,
            lam_token=lam,
            k=args.k,
            pair_value=args.pair_value,
            sens_metric=str(args.pair_sens).strip(),
            ins_metric=str(args.pair_ins).strip(),
        )

    if out.empty:
        print("No models found / no results.")
        return

    out_path = results_dir / f"{filename_stem}.csv"
    archive_existing_results_file(out_path)
    out.to_csv(out_path, index=False)
    print(f"Saved: {out_path} ({len(out)} rows)")


if __name__ == "__main__":
    main()
