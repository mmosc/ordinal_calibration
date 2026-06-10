"""Steck calibration over metrics and lambdas; write summary and per-user CSVs."""
import sys
import argparse
import pickle
from pathlib import Path

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.load_music4all import normalize_music4all_month_filter

from experiments.pipeline_utils import (
    CALIBRATION_METRICS,
    DATASET_MOVIELENS_1M,
    DATASET_MUSIC4ALL_ONION_2019,
    ATTRIBUTE_CHOICES,
    ATTRIBUTE_CHOICES_MUSIC4ALL,
    DEFAULT_PIPELINE_SEED,
    archive_existing_results_file,
    get_baselines_dir,
    get_results_dir,
    LAMBDA_VALUES,
    prepare_experiment_data,
    set_global_seed,
)
from calibration.steck_calibration import SteckCalibration
from calibration.metrics import METRICS
from evaluation.relevance_metrics import evaluate_recommendations, evaluate_recommendations_per_user
from evaluation.calibration_metrics_eval import evaluate_calibration, evaluate_calibration_per_user


def canonical_evaluation_calibration_metrics() -> list[str]:
    return [m for m in CALIBRATION_METRICS if m in METRICS]


def merge_registered_metrics_into_artifact(artifact, metric_names: list[str] | None) -> None:
    # Backfill metrics missing from older Step 1 pickles
    if not metric_names:
        return
    existing = list(artifact.get("calibration_metrics") or [])
    have = set(existing)
    extra = [m for m in metric_names if m in METRICS and m not in have]
    if extra:
        artifact["calibration_metrics"] = existing + extra


def _per_user_out_path(*, out_csv_path: Path, attribute: str, model: str, metric: str, lambda_val: float) -> Path:
    attr_root = out_csv_path.parent
    root = attr_root / "per_user" / str(model)
    root.mkdir(parents=True, exist_ok=True)
    safe_metric = str(metric).strip()
    safe_lambda = str(lambda_val).replace(".", "p")
    return root / f"per_user__metric={safe_metric}__lambda={safe_lambda}.csv.gz"


def _music4all_max_users_compatible(artifact_cap: int | None, step2_cap: int | None) -> bool:
    if step2_cap is None:
        return True
    if artifact_cap is None:
        return step2_cap == -1
    return int(artifact_cap) == int(step2_cap)


def load_baseline_artifact(model_name, baselines_dir=None, attribute="popularity"):
    if baselines_dir is None:
        baselines_dir = get_baselines_dir(attribute, DATASET_MOVIELENS_1M, cv_fold=None)
    path = baselines_dir / model_name / "baseline_data.pkl"
    if not path.exists():
        alt_dir = get_baselines_dir(attribute, DATASET_MOVIELENS_1M, cv_fold=None)
        alt_path = alt_dir / model_name / "baseline_data.pkl"
        if alt_path.exists():
            path = alt_path
        else:
            raise FileNotFoundError(
                f"Baseline not found: {path}\n"
                f"Run Step 1 first:  python experiments/step1_generate_baseline.py --model {model_name}"
            )
    with open(path, 'rb') as f:
        return pickle.load(f)


def get_attribute_data_for_artifact(
    artifact,
    attribute,
    *,
    training_metrics: list[str] | None = None,
    music4all_csv_path=None,
    music4all_max_users=None,
    music4all_k_core_min_user=None,
    music4all_k_core_min_item=None,
    music4all_month=None,
):
    merge_registered_metrics_into_artifact(artifact, training_metrics)
    merge_registered_metrics_into_artifact(artifact, CALIBRATION_METRICS)
    eval_metric_names = canonical_evaluation_calibration_metrics()
    if (
        artifact.get("attribute") == attribute
        and "item_buckets" in artifact
        and "target_distributions" in artifact
    ):
        metrics_list = eval_metric_names
        base_cal = dict(artifact.get("baseline_calibration") or {})
        if any(m not in base_cal for m in metrics_list):
            baseline_calibration, _ = evaluate_calibration(
                artifact["baseline_recs"],
                artifact["target_distributions"],
                artifact["item_buckets"],
                metrics=metrics_list,
                n_buckets=artifact["n_buckets"],
            )
            artifact["baseline_calibration"] = baseline_calibration
        else:
            baseline_calibration = base_cal
        return {
            "item_buckets": artifact["item_buckets"],
            "target_distributions": artifact["target_distributions"],
            "n_buckets": artifact["n_buckets"],
            "baseline_calibration": baseline_calibration,
            "attribute": attribute,
        }
    ds = artifact.get("dataset", DATASET_MOVIELENS_1M)
    m4u = music4all_max_users
    if m4u is None and ds == DATASET_MUSIC4ALL_ONION_2019:
        m4u = artifact.get("music4all_max_users", 15_000)
    kcu = music4all_k_core_min_user
    kci = music4all_k_core_min_item
    if ds == DATASET_MUSIC4ALL_ONION_2019:
        if kcu is None:
            kcu = artifact.get("music4all_k_core_min_user")
        if kci is None:
            kci = artifact.get("music4all_k_core_min_item")
    if music4all_month is not None:
        m4m = normalize_music4all_month_filter(music4all_month)
    elif ds == DATASET_MUSIC4ALL_ONION_2019:
        m4m = normalize_music4all_month_filter(artifact.get("music4all_month"))
    else:
        m4m = None
    data = prepare_experiment_data(
        attribute=attribute,
        dataset=ds,
        music4all_csv_path=music4all_csv_path,
        music4all_max_users=m4u,
        music4all_k_core_min_user=kcu,
        music4all_k_core_min_item=kci,
        music4all_month=m4m,
        cv_fold=artifact.get("cv_fold"),
        cv_folds=int(artifact.get("cv_folds", 5)),
        test_ratio=artifact.get("test_ratio"),
    )
    baseline_recs = artifact["baseline_recs"]
    baseline_calibration, _ = evaluate_calibration(
        baseline_recs,
        data["target_distributions"],
        data["item_buckets"],
        metrics=canonical_evaluation_calibration_metrics(),
        n_buckets=data["n_buckets"],
    )
    return {
        "item_buckets": data["item_buckets"],
        "target_distributions": data["target_distributions"],
        "n_buckets": data["n_buckets"],
        "baseline_calibration": baseline_calibration,
        "attribute": attribute,
    }


def run_calibration_for_model(
    model_name,
    artifact,
    attr_data,
    out_csv_path,
    *,
    save_per_user: bool = False,
    lambda_values: list[float],
    training_metrics: list[str] | None = None,
):
    merge_registered_metrics_into_artifact(artifact, training_metrics)
    merge_registered_metrics_into_artifact(artifact, CALIBRATION_METRICS)
    evaluation_calibration_metrics = canonical_evaluation_calibration_metrics()
    candidate_recs = artifact['candidate_recs']
    target_distributions = attr_data['target_distributions']
    item_buckets = attr_data['item_buckets']
    ground_truth = artifact['ground_truth']
    n_buckets = attr_data['n_buckets']
    n_recommendations = artifact['n_recommendations']
    allowed = [m for m in artifact['calibration_metrics'] if m in METRICS]
    if training_metrics is not None:
        training_loop_metrics = []
        for m in training_metrics:
            if m not in METRICS:
                raise ValueError(
                    f"Unknown --training-metrics entry {m!r}. Registered: {sorted(METRICS.keys())}"
                )
            if m not in allowed:
                raise ValueError(
                    f"Metric {m!r} not in merged calibration_metrics for this artifact: {allowed!r}."
                )
            training_loop_metrics.append(m)
        if not training_loop_metrics:
            raise ValueError("--training-metrics resolved to an empty list after validation.")
    else:
        training_loop_metrics = [m for m in CALIBRATION_METRICS if m in allowed]
    baseline_relevance = artifact['baseline_relevance']
    baseline_calibration = attr_data['baseline_calibration']

    results_summary = []
    total = len(training_loop_metrics) * len(lambda_values)
    pbar = tqdm(total=total, desc=f"  {model_name}", unit="config", ncols=100)

    for metric_name in training_loop_metrics:
        for lambda_val in lambda_values:
            pbar.set_description(f"  {model_name}: {metric_name} λ={lambda_val}")
            try:
                calibrator = SteckCalibration(metric=metric_name, lambda_reg=lambda_val)
            except Exception as e:
                pbar.write(f"  Skip {metric_name}: {e}")
                pbar.update(1)
                continue
            try:
                calibrated_all = calibrator.calibrate_batch(
                    candidate_recs, target_distributions, item_buckets, n_buckets=n_buckets
                )
                calibrated_recs = {
                    uid: recs[:n_recommendations]
                    for uid, recs in calibrated_all.items()
                }
                k_eval = n_recommendations
                cal_relevance, _ = evaluate_recommendations(
                    calibrated_recs, ground_truth, k_values=[k_eval]
                )
                cal_calibration, _ = evaluate_calibration(
                    calibrated_recs, target_distributions, item_buckets,
                    metrics=evaluation_calibration_metrics, n_buckets=n_buckets
                )
                if save_per_user:
                    k_eval = n_recommendations
                    rel_df = evaluate_recommendations_per_user(calibrated_recs, ground_truth, k=k_eval)
                    cal_df = evaluate_calibration_per_user(
                        calibrated_recs,
                        target_distributions,
                        item_buckets,
                        metrics=evaluation_calibration_metrics,
                        n_buckets=n_buckets,
                    )
                    per_user = rel_df.merge(cal_df, on="user_id", how="inner")
                    per_user.insert(0, "dataset", str(artifact.get("dataset", DATASET_MOVIELENS_1M)))
                    per_user.insert(1, "attribute", str(attr_data.get("attribute", "unknown")))
                    per_user.insert(2, "model", str(model_name))
                    per_user.insert(3, "metric", str(metric_name))
                    per_user.insert(4, "lambda", float(lambda_val))
                    out_path = _per_user_out_path(
                        out_csv_path=out_csv_path,
                        attribute=str(attr_data.get("attribute", "unknown")),
                        model=str(model_name),
                        metric=str(metric_name),
                        lambda_val=float(lambda_val),
                    )
                    archive_existing_results_file(out_path)
                    per_user.to_csv(out_path, index=False, compression="gzip")
                result = {
                    'dataset': artifact.get("dataset", DATASET_MOVIELENS_1M),
                    'model': model_name,
                    'metric': metric_name,
                    'lambda': lambda_val,
                    f'ndcg@{k_eval}': cal_relevance.get(f'ndcg@{k_eval}', 0),
                    f'precision@{k_eval}': cal_relevance.get(f'precision@{k_eval}', 0),
                    f'recall@{k_eval}': cal_relevance.get(f'recall@{k_eval}', 0),
                    f'hr@{k_eval}': cal_relevance.get(f'hr@{k_eval}', 0),
                    f'mrr@{k_eval}': cal_relevance.get(f'mrr@{k_eval}', 0),
                    f'baseline_ndcg@{k_eval}': baseline_relevance.get(f'ndcg@{k_eval}', 0),
                    f'baseline_hr@{k_eval}': baseline_relevance.get(f'hr@{k_eval}', 0),
                    f'baseline_mrr@{k_eval}': baseline_relevance.get(f'mrr@{k_eval}', 0),
                }
                for m in evaluation_calibration_metrics:
                    if m in cal_calibration:
                        result[f'calibration_{m}'] = cal_calibration[m]
                        result[f'baseline_{m}'] = baseline_calibration.get(m, 0)
                results_summary.append(result)
            except Exception as e:
                pbar.write(f"  Error {metric_name} λ={lambda_val}: {e}")
            pbar.update(1)
    pbar.close()

    if results_summary:
        df = pd.DataFrame(results_summary)
        archive_existing_results_file(out_csv_path)
        df.to_csv(out_csv_path, index=False)
        print(f"  Saved: {out_csv_path} ({len(results_summary)} rows)")
    return results_summary


def main():
    parser = argparse.ArgumentParser(description="Step 2: Calibrate recommendations and evaluate")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["BPR", "ALS", "ItemKNN", "DeepMF"],
        help="Calibrate a single model (omit --all). Must match Step 1 model name and --dataset.",
    )
    parser.add_argument("--all", action="store_true",
                        help="Run for all models that have a saved baseline")
    parser.add_argument("--baselines-dir", type=str, default=None,
                        help="Directory containing model subdirs (default: from --attribute)")
    _attr_all = sorted(set(ATTRIBUTE_CHOICES) | set(ATTRIBUTE_CHOICES_MUSIC4ALL))
    parser.add_argument("--attribute", type=str, default="popularity", choices=_attr_all,
                        help="Ordinal attribute (must match step1)")
    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_MOVIELENS_1M,
        choices=[DATASET_MOVIELENS_1M, DATASET_MUSIC4ALL_ONION_2019],
        help="Baselines/results root: MovieLens (results/ml-1m/baselines) vs Music4All (results/music4all_onion_2019/baselines).",
    )
    parser.add_argument(
        "--music4all-csv",
        type=str,
        default=None,
        help="Music4All CSV path for attribute-side recomputation (default: project preprocessed file).",
    )
    parser.add_argument(
        "--music4all-max-users",
        type=int,
        default=None,
        help="Music4All only: must match step1 user cap if set (default: 15000 when recomputing).",
    )
    parser.add_argument(
        "--music4all-k-core-min-user",
        type=int,
        default=None,
        help="Music4All only: override artifact k-core min user (omit to use Step 1 artifact).",
    )
    parser.add_argument(
        "--music4all-k-core-min-item",
        type=int,
        default=None,
        help="Music4All only: override artifact k-core min item (omit to use Step 1 artifact).",
    )
    parser.add_argument(
        "--music4all-month",
        type=str,
        default=None,
        help="Music4All only: override month YYYY-MM (omit to use Step 1 artifact; null in old artifacts = full 2019). "
        "Use all or none for no month filter.",
    )
    parser.add_argument(
        "--save-per-user",
        action="store_true",
        help="Save per-user relevance+calibration vectors per (metric, lambda) as CSV.GZ under results/.../per_user/.",
    )
    parser.add_argument(
        "--cv-fold",
        type=int,
        default=None,
        metavar="K",
        help="Must match Step 1: rolling CV fold index (results under cv_fold_<K>/).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Must match Step 1 (default 5).",
    )
    parser.add_argument(
        "--lambdas",
        type=float,
        nargs="+",
        default=None,
        metavar="LAMBDA",
        help=(
            "Steck regularization grid (default: full list in pipeline_utils.LAMBDA_VALUES). "
            "Use e.g. `--lambdas 1.0` for a faster run when you only need stat tests at λ=1."
        ),
    )
    parser.add_argument(
        "--training-metrics",
        nargs="+",
        default=None,
        metavar="M",
        help=(
            "Steck objective only: run calibration loops for these metric names. "
            "Output rows still report calibration_error and baseline_ for every name in "
            "pipeline_utils.CALIBRATION_METRICS (six main metrics)."
        ),
    )
    parser.add_argument(
        "--results-suffix",
        type=str,
        default="",
        metavar="SUFFIX",
        help="Append SUFFIX to the experiment_results CSV basename (before .csv).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_PIPELINE_SEED,
        help=f"Random seed for global RNGs (default: {DEFAULT_PIPELINE_SEED}; match Step 1 --seed).",
    )
    args = parser.parse_args()
    set_global_seed(args.seed)
    lambda_values = list(args.lambdas) if args.lambdas is not None else list(LAMBDA_VALUES)
    if not lambda_values:
        parser.error("--lambdas must list at least one value.")

    training_metrics: list[str] | None = (
        list(args.training_metrics) if args.training_metrics is not None else None
    )
    csv_suffix = args.results_suffix or ""

    if args.baselines_dir:
        baselines_dir = Path(args.baselines_dir)
    else:
        baselines_dir = get_baselines_dir(args.attribute, args.dataset, cv_fold=args.cv_fold)
    if not baselines_dir.exists():
        print(f"Baselines directory not found: {baselines_dir}")
        print("Run Step 1 first, e.g.:  python experiments/step1_generate_baseline.py --model BPR")
        sys.exit(1)

    if args.dataset == DATASET_MUSIC4ALL_ONION_2019 and args.attribute not in ATTRIBUTE_CHOICES_MUSIC4ALL:
        parser.error(
            f"For --dataset {DATASET_MUSIC4ALL_ONION_2019}, --attribute must be one of {ATTRIBUTE_CHOICES_MUSIC4ALL}"
        )
    if args.dataset == DATASET_MOVIELENS_1M and args.attribute not in ATTRIBUTE_CHOICES:
        parser.error(f"For MovieLens, --attribute must be one of {ATTRIBUTE_CHOICES}")

    if args.all:
        model_dirs = [d.name for d in baselines_dir.iterdir() if d.is_dir()]
        models_to_run = [m for m in model_dirs if (baselines_dir / m / "baseline_data.pkl").exists()]
        if not models_to_run:
            print("No baseline_data.pkl found in any model subdir. Run Step 1 first.")
            sys.exit(1)
        print(f"Calibrating all models with baselines: {models_to_run}")
    elif args.model:
        models_to_run = [args.model]
    else:
        parser.error("Provide --model <name> or --all")
        return

    results_dir = get_results_dir(args.dataset, cv_fold=args.cv_fold)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Step 2: Calibrate recommendations and evaluate")
    print(f"  dataset={args.dataset}")
    if args.cv_fold is not None:
        print(f"  rolling CV: fold {args.cv_fold}/{args.cv_folds}")
    print(f"  baselines: {baselines_dir}")
    print(f"  results CSVs: {results_dir}/")
    print(f"  λ grid: {lambda_values}")
    print(f"  seed: {args.seed}")
    if training_metrics is not None:
        print(f"  training metrics (subset): {training_metrics}")
    if csv_suffix:
        print(f"  results CSV suffix: {csv_suffix!r} (separate file from default experiment_results_*.csv)")
    print("=" * 60)

    for model_name in models_to_run:
        print(f"\nLoading baseline for {model_name} (attribute={args.attribute})...")
        try:
            artifact = load_baseline_artifact(model_name, baselines_dir, attribute=args.attribute)
        except FileNotFoundError as e:
            print(e)
            continue
        art_ds = artifact.get("dataset", DATASET_MOVIELENS_1M)
        if art_ds != args.dataset:
            print(
                f"  SKIP: baseline was built for dataset={art_ds!r} but --dataset={args.dataset!r}. "
                f"Regenerate with: python experiments/step1_generate_baseline.py --model {model_name} --dataset {args.dataset}"
            )
            continue
        art_cv = artifact.get("cv_fold")
        if args.cv_fold is not None and art_cv is not None and art_cv != args.cv_fold:
            print(
                f"  SKIP: baseline cv_fold={art_cv!r} but --cv-fold={args.cv_fold!r}."
            )
            continue
        art_seed = artifact.get("pipeline_seed")
        if art_seed is not None and int(art_seed) != int(args.seed):
            print(
                f"  WARNING: baseline pipeline_seed={art_seed} differs from --seed {args.seed}; "
                "recommend matching Step 1 for full reproducibility."
            )
        if (
            art_ds == DATASET_MUSIC4ALL_ONION_2019
            and args.music4all_max_users is not None
            and not _music4all_max_users_compatible(
                artifact.get("music4all_max_users"), args.music4all_max_users
            )
        ):
            ac = artifact.get("music4all_max_users")
            ac_lab = "full (-1)" if ac is None else repr(ac)
            print(
                f"  SKIP: baseline was built with music4all_max_users={ac_lab} "
                f"but Step 2 uses --music4all-max-users {args.music4all_max_users!r}.\n"
                f"  Calibration always iterates every user in baseline_data.pkl (~{len(artifact.get('candidate_recs', {}))} "
                "users here); a smaller Step 2 cap does not shorten that loop and can mis-align user indices vs Step 1.\n"
                f"  Re-run Step 1 with the same cap, e.g.:\n"
                f"    python experiments/step1_generate_baseline.py --model {model_name} "
                f"--dataset {DATASET_MUSIC4ALL_ONION_2019} --music4all-max-users {args.music4all_max_users} "
                f"--attribute {args.attribute}"
            )
            continue
        attr_data = get_attribute_data_for_artifact(
            artifact,
            args.attribute,
            training_metrics=training_metrics,
            music4all_csv_path=args.music4all_csv,
            music4all_max_users=args.music4all_max_users,
            music4all_k_core_min_user=args.music4all_k_core_min_user,
            music4all_k_core_min_item=args.music4all_k_core_min_item,
            music4all_month=args.music4all_month,
        )
        from experiments.pipeline_utils import experiment_results_csv_path

        out_csv = experiment_results_csv_path(
            results_dir, model_name, args.attribute, suffix=csv_suffix
        )
        run_calibration_for_model(
            model_name,
            artifact,
            attr_data,
            out_csv,
            save_per_user=bool(args.save_per_user),
            lambda_values=lambda_values,
            training_metrics=training_metrics,
        )

    print(f"\nStep 2 done. CSVs under: {results_dir}/")
    if csv_suffix:
        print(f"  (this run used suffix {csv_suffix!r} on the filename)")


if __name__ == "__main__":
    main()
