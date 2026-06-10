"""CLI entry: Step 1 → Step 2 → optional Wilcoxon stat tests (--with-stats)."""
import sys
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.load_music4all import DEFAULT_MUSIC4ALL_MONTH

EXPERIMENTS_DIR = Path(__file__).resolve().parent
MODELS = ["BPR", "ALS", "ItemKNN", "DeepMF"]
from experiments.pipeline_utils import (
    ATTRIBUTE_CHOICES,
    ATTRIBUTE_CHOICES_MUSIC4ALL,
    DATASET_MOVIELENS_1M,
    DATASET_MUSIC4ALL_ONION_2019,
    get_results_dir,
)


def run(cmd, description):
    print(f"\n{'='*60}\n{description}\n{'='*60}")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"Failed: {' '.join(cmd)}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="Run Step 1 (baselines) and Step 2 (calibration); optional Wilcoxon tests with --with-stats."
    )
    parser.add_argument(
        "--skip-step1",
        action="store_true",
        help="Skip baseline generation; only run step2 (use existing results/baselines/)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        choices=MODELS,
        help="Models to run in step1 (default: all)",
    )
    parser.add_argument(
        "--attributes",
        nargs="*",
        default=None,
        metavar="ATTR",
        help="Attributes for Step 2 only (default: all). Step 1 runs once per model.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_MOVIELENS_1M,
        choices=[DATASET_MOVIELENS_1M, DATASET_MUSIC4ALL_ONION_2019],
        help="MovieLens 1M (default) or Music4All-Onion preprocessed 2019.",
    )
    parser.add_argument(
        "--music4all-csv",
        type=str,
        default=None,
        help="Music4All interactions CSV path (optional).",
    )
    parser.add_argument(
        "--music4all-max-users",
        type=int,
        default=15_000,
        help="Music4All: cap users by play count (-1 = all users, high RAM).",
    )
    parser.add_argument(
        "--music4all-k-core-min-user",
        type=int,
        default=None,
        help="Music4All: optional k-core min plays per user (same value Step 1 and 2).",
    )
    parser.add_argument(
        "--music4all-k-core-min-item",
        type=int,
        default=None,
        help="Music4All: optional k-core min plays per item.",
    )
    parser.add_argument(
        "--music4all-month",
        type=str,
        default=DEFAULT_MUSIC4ALL_MONTH,
        help="Music4All Step 1 only: month YYYY-MM (default: 2019-03). Use all or none for full 2019. "
        "Step 2 follows the month stored in the Step 1 artifact.",
    )
    parser.add_argument(
        "--step2-models",
        nargs="+",
        default=None,
        choices=MODELS,
        metavar="MODEL",
        help="Step 2 only: calibrate these models (default: all models that have baselines). Example: --step2-models BPR",
    )
    parser.add_argument(
        "--params-file",
        type=str,
        default=None,
        help="Step 1 only: JSON mapping model → params (e.g. results/music4all_onion_2019/best_params_music4all.json).",
    )
    parser.add_argument(
        "--save-per-user",
        action="store_true",
        help="Pass to Step 2: export per-user vectors (needed for stat tests).",
    )
    parser.add_argument(
        "--with-stats",
        action="store_true",
        help="After Step 2, run run_stat_tests (champion, sens-ins-grid, fixed-pair). Implies --save-per-user.",
    )
    parser.add_argument("--stat-k", type=int, default=10, help="Cutoff k for stat tests (default 10).")
    parser.add_argument(
        "--stat-lambda",
        type=float,
        default=1.0,
        help="λ for stat tests (default 1.0).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=None,
        help="Step 1 only: temporal test fraction.",
    )
    parser.add_argument(
        "--cv-fold",
        type=int,
        default=None,
        metavar="K",
        help="Rolling temporal CV fold (results under cv_fold_<K>/). Omit for single holdout.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of rolling folds when --cv-fold is set (default 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed passed to Step 1 and Step 2 (default 42).",
    )
    args = parser.parse_args()

    if args.with_stats:
        args.save_per_user = True

    step1_extra = [
        "--dataset",
        args.dataset,
        "--music4all-max-users",
        str(args.music4all_max_users),
    ]
    if args.music4all_csv:
        step1_extra.extend(["--music4all-csv", args.music4all_csv])
    if args.music4all_k_core_min_user is not None:
        step1_extra.extend(["--music4all-k-core-min-user", str(args.music4all_k_core_min_user)])
    if args.music4all_k_core_min_item is not None:
        step1_extra.extend(["--music4all-k-core-min-item", str(args.music4all_k_core_min_item)])
    if args.dataset == DATASET_MUSIC4ALL_ONION_2019:
        step1_extra.extend(["--music4all-month", args.music4all_month])
    if args.test_ratio is not None:
        step1_extra.extend(["--test-ratio", str(args.test_ratio)])
    if args.cv_fold is not None:
        step1_extra.extend(["--cv-fold", str(args.cv_fold), "--cv-folds", str(args.cv_folds)])
    step1_extra.extend(["--seed", str(args.seed)])

    if not args.skip_step1:
        for model in args.models:
            step1_cmd = [
                sys.executable,
                str(EXPERIMENTS_DIR / "step1_generate_baseline.py"),
                "--model",
                model,
            ] + step1_extra
            if args.params_file:
                step1_cmd.extend(["--params-file", args.params_file])
            run(
                step1_cmd,
                f"Step 1: Generate baseline — {model} ({args.dataset})",
            )

    if args.attributes is not None:
        attributes = args.attributes
    elif args.dataset == DATASET_MUSIC4ALL_ONION_2019:
        attributes = ATTRIBUTE_CHOICES_MUSIC4ALL
    else:
        attributes = ATTRIBUTE_CHOICES

    step2_common = [
        sys.executable,
        str(EXPERIMENTS_DIR / "step2_calibrate.py"),
        "--dataset",
        args.dataset,
    ]
    if args.music4all_csv:
        step2_common.extend(["--music4all-csv", args.music4all_csv])
    if args.dataset == DATASET_MUSIC4ALL_ONION_2019:
        step2_common.extend(["--music4all-max-users", str(args.music4all_max_users)])
        if args.music4all_k_core_min_user is not None:
            step2_common.extend(["--music4all-k-core-min-user", str(args.music4all_k_core_min_user)])
        if args.music4all_k_core_min_item is not None:
            step2_common.extend(["--music4all-k-core-min-item", str(args.music4all_k_core_min_item)])

    if args.save_per_user:
        step2_common.append("--save-per-user")
    if args.cv_fold is not None:
        step2_common.extend(["--cv-fold", str(args.cv_fold), "--cv-folds", str(args.cv_folds)])
    step2_common.extend(["--seed", str(args.seed)])

    results_root = get_results_dir(args.dataset, cv_fold=args.cv_fold)

    for attr in attributes:
        if args.step2_models:
            for m in args.step2_models:
                run(
                    step2_common + ["--model", m, "--attribute", attr],
                    f"Step 2: Calibrate {m} — attribute={attr} ({args.dataset})",
                )
        else:
            run(
                step2_common + ["--all", "--attribute", attr],
                f"Step 2: Calibrate all models — attribute={attr} ({args.dataset})",
            )

    print("\n" + "=" * 60)
    print(f"Pipeline finished. CSVs: {results_root}/experiment_results_<Model>_<attribute>.csv")
    print("=" * 60)

    if not args.with_stats:
        return

    run_stat_tests = str(EXPERIMENTS_DIR / "run_stat_tests.py")
    stat_common = [
        sys.executable,
        run_stat_tests,
        "--dataset",
        args.dataset,
        "--k",
        str(args.stat_k),
        "--lambda",
        str(args.stat_lambda),
    ]
    if args.cv_fold is not None:
        stat_common.extend(["--cv-fold", str(args.cv_fold)])

    for attr in attributes:
        for mode in ("champion", "sens-ins-grid"):
            run(
                stat_common + ["--mode", mode, "--attribute", attr],
                f"Stat tests  mode={mode}  dataset={args.dataset}  attribute={attr}",
            )
        for pair_value in ("ndcg", "kl", "js"):
            run(
                stat_common + ["--mode", "fixed-pair", "--attribute", attr, "--pair-value", pair_value],
                f"Stat tests  mode=fixed-pair pair_value={pair_value}  dataset={args.dataset}  attribute={attr}",
            )

    print("\n" + "=" * 60)
    print("Pipeline + statistical tests finished.")
    print("=" * 60)


if __name__ == "__main__":
    main()
