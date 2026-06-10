"""Train recommenders, evaluate baselines, write baseline_data.pkl per model."""
import sys
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.load_music4all import normalize_music4all_month_filter

from experiments.pipeline_utils import (
    prepare_experiment_data,
    N_RECOMMENDATIONS,
    N_CANDIDATES,
    n_candidates_for_dataset,
    music4all_als_confidence_matrix,
    CALIBRATION_METRICS,
    ATTRIBUTE_CHOICES,
    ATTRIBUTE_CHOICES_MUSIC4ALL,
    DATASET_MOVIELENS_1M,
    DATASET_MUSIC4ALL_ONION_2019,
    DEFAULT_PIPELINE_SEED,
    archive_existing_results_file,
    get_baselines_dir,
    set_global_seed,
)
from evaluation.relevance_metrics import evaluate_recommendations
from evaluation.calibration_metrics_eval import evaluate_calibration


_FALLBACK_PARAMS = {
    "ItemKNN": {"k": 350, "similarity": "cosine"},
    "ALS": {"n_factors": 32, "n_iterations": 35, "regularization": 0.14252739508200005},
    "BPR": {"n_factors": 128, "n_iterations": 400, "learning_rate": 5.18e-05, "regularization": 0.09},
    "DeepMF": {"n_factors": 64, "hidden_units": "128,64,32", "n_iterations": 80, "learning_rate": 0.001, "dropout": 0.2, "regularization": 0.01},
}


def _load_default_params(model_key, params_path=None):
    path = params_path or (PROJECT_ROOT / "results" / "best_params.json")
    if path.exists():
        try:
            with open(path) as f:
                best = json.load(f)
            if model_key in best:
                return best[model_key].get("params", best[model_key])
        except (json.JSONDecodeError, KeyError):
            pass
    return _FALLBACK_PARAMS.get(model_key, {})


def get_model(model_name, params=None, *, seed: int = DEFAULT_PIPELINE_SEED):
    model_key = {"BPR": "BPR", "ALS": "ALS", "ITEMKNN": "ItemKNN", "DEEPMF": "DeepMF"}.get(
        model_name.upper(), model_name
    )
    p = params if params is not None else _load_default_params(model_key)
    print(f"[Step1] Using hyperparameters for {model_key}: {p}")

    if model_name.upper() == "ALS":
        from recommenders.recommenders_implicit import ALS

        return (
            "ALS",
            ALS(
                n_factors=p.get("n_factors", 32),
                n_iterations=p.get("n_iterations", 35),
                regularization=p.get("regularization", 0.14252739508200005),
                random_state=seed,
                train_popularity_blend=float(p.get("train_popularity_blend", 0.0)),
            ),
        )

    from recommenders.recbole_wrapper import RecBoleWrapper

    if model_name.upper() == "BPR":
        return (
            "BPR",
            RecBoleWrapper(
                "BPR",
                {
                    "n_factors": p.get("n_factors", 256),
                    "n_iterations": p.get("n_iterations", 50),
                    "learning_rate": p.get("learning_rate", 0.010842182661362451),
                    "regularization": p.get("regularization", 0.35598913444920977),
                    "random_state": seed,
                },
            ),
        )

    if model_name.upper() == "ITEMKNN":
        return (
            "ItemKNN",
            RecBoleWrapper(
                "ItemKNN",
                {
                    "k": p.get("k", 350),
                    "similarity": p.get("similarity", "cosine"),
                },
            ),
        )

    if model_name.upper() == "DEEPMF":
        hu = p.get("hidden_units", (128, 64, 32))
        if isinstance(hu, str):
            hu = tuple(int(x.strip()) for x in hu.split(","))
        return (
            "DeepMF",
            RecBoleWrapper(
                "DeepMF",
                {
                    "n_factors": p.get("n_factors", 64),
                    "hidden_units": hu,
                    "n_iterations": p.get("n_iterations", 80),
                    "learning_rate": p.get("learning_rate", 0.001),
                    "regularization": p.get("regularization", 0.01),
                    "dropout": p.get("dropout", 0.2),
                    "random_state": seed,
                },
            ),
        )

    raise ValueError(f"Unknown model: {model_name}. Use BPR, ALS, ItemKNN, or DeepMF.")


def main():
    parser = argparse.ArgumentParser(description="Step 1: Generate baseline recommendations")
    parser.add_argument("--model", type=str, required=True, choices=["BPR", "ALS", "ItemKNN", "DeepMF"],
                        help="Model to train and use for recommendations")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Output directory (default: results/baselines/<model>)")
    parser.add_argument("--use-best-params", action="store_true",
                        help="Load hyperparameters from results/best_params.json (optional)")
    parser.add_argument(
        "--params-file",
        type=str,
        default=None,
        help="Path to a JSON file mapping model name → params (default: results/best_params.json)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=DATASET_MOVIELENS_1M,
        choices=[DATASET_MOVIELENS_1M, DATASET_MUSIC4ALL_ONION_2019],
        help="Data source: MovieLens 1M (default) or Music4All-Onion preprocessed 2019 (implicit).",
    )
    parser.add_argument(
        "--music4all-csv",
        type=str,
        default=None,
        help="Path to interactions file .parquet or .csv (Music4All; default prefers Parquet).",
    )
    parser.add_argument(
        "--music4all-max-users",
        type=int,
        default=15_000,
        help="Music4All only: keep this many users with the most plays (reduces RAM). Use -1 for all users.",
    )
    parser.add_argument(
        "--music4all-k-core-min-user",
        type=int,
        default=None,
        help="Music4All only: optional k-core min plays per user on the loaded slice (must match Step 2).",
    )
    parser.add_argument(
        "--music4all-k-core-min-item",
        type=int,
        default=None,
        help="Music4All only: optional k-core min plays per item on the loaded slice (must match Step 2).",
    )
    parser.add_argument(
        "--music4all-month",
        type=str,
        default="2019-03",
        help="Music4All only: month filter YYYY-MM (default: 2019-03). Use all or none for full preprocessed 2019.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=None,
        help="Temporal holdout fraction for test. "
        "Default: dataset-specific (Music4All 0.2). Ignored with --cv-fold.",
    )
    parser.add_argument(
        "--cv-fold",
        type=int,
        default=None,
        metavar="K",
        help="Rolling temporal CV fold index in [0, --cv-folds). Omit for the default single temporal holdout.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of rolling folds (timeline split into n_folds+1 segments; default 5).",
    )
    _attr_choices = sorted(set(ATTRIBUTE_CHOICES) | set(ATTRIBUTE_CHOICES_MUSIC4ALL))
    parser.add_argument(
        "--attribute",
        type=str,
        default="popularity",
        choices=_attr_choices,
        help="Ordinal attribute for train/test and buckets (Music4All: popularity or popularity_206020 only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_PIPELINE_SEED,
        help=f"Random seed for model training and global RNGs (default: {DEFAULT_PIPELINE_SEED}).",
    )
    args = parser.parse_args()
    set_global_seed(args.seed)

    if args.dataset == DATASET_MUSIC4ALL_ONION_2019 and args.attribute not in ATTRIBUTE_CHOICES_MUSIC4ALL:
        parser.error(
            f"For --dataset {DATASET_MUSIC4ALL_ONION_2019}, --attribute must be one of {ATTRIBUTE_CHOICES_MUSIC4ALL}"
        )
    if args.dataset == DATASET_MOVIELENS_1M and args.attribute not in ATTRIBUTE_CHOICES:
        parser.error(f"For MovieLens, --attribute must be one of {ATTRIBUTE_CHOICES}")
    if args.cv_fold is not None and not (0 <= args.cv_fold < args.cv_folds):
        parser.error(f"--cv-fold must satisfy 0 <= K < --cv-folds (got {args.cv_fold}, cv_folds={args.cv_folds})")

    params = None
    params_path = Path(args.params_file) if args.params_file else (PROJECT_ROOT / "results" / "best_params.json")
    if params_path.exists():
        with open(params_path) as f:
            best = json.load(f)
        model_key = args.model
        if model_key in best:
            params = best[model_key].get("params", best[model_key])
            print(f"Using best params from {params_path}")
        elif args.use_best_params:
            raise KeyError(f"No params for {args.model} in {params_path}")
    elif args.use_best_params:
        raise FileNotFoundError(
            f"Params file not found: {params_path}. "
            "Create it or omit --use-best-params to use built-in defaults."
        )

    model_name, model = get_model(args.model, params=params, seed=args.seed)
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = get_baselines_dir(args.attribute, args.dataset, cv_fold=args.cv_fold) / model_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print(f"Step 1: Generate baseline recommendations ({model_name}) [run once per model]")
    print(f"  dataset={args.dataset}")
    if args.cv_fold is not None:
        print(f"  rolling CV: fold {args.cv_fold}/{args.cv_folds} (results under cv_fold_{args.cv_fold}/)")
    elif args.test_ratio is not None:
        print(f"  train/test split: {1.0 - args.test_ratio:.0%}/{args.test_ratio:.0%} (test_ratio={args.test_ratio})")
    print(f"  baselines dir: {out_dir}")
    print(f"  seed: {args.seed}")
    print("=" * 60)

    print("\nLoading and preparing data...")
    data_attribute = args.attribute or "popularity"
    m4_max = None if getattr(args, "music4all_max_users", None) == -1 else args.music4all_max_users
    m4_month_eff = (
        normalize_music4all_month_filter(args.music4all_month)
        if args.dataset == DATASET_MUSIC4ALL_ONION_2019
        else None
    )
    data = prepare_experiment_data(
        attribute=data_attribute,
        dataset=args.dataset,
        music4all_csv_path=args.music4all_csv,
        music4all_max_users=m4_max,
        music4all_k_core_min_user=args.music4all_k_core_min_user,
        music4all_k_core_min_item=args.music4all_k_core_min_item,
        music4all_month=m4_month_eff,
        cv_fold=args.cv_fold,
        cv_folds=args.cv_folds,
        test_ratio=args.test_ratio,
    )
    train_matrix = data['train_matrix']
    test_user_indices = data['test_user_indices']
    ground_truth = data['ground_truth']

    if args.dataset == DATASET_MUSIC4ALL_ONION_2019:
        rdf = data["ratings_df"]
        kmsg = ""
        if args.music4all_k_core_min_user or args.music4all_k_core_min_item:
            kmsg = (
                f", k-core user≥{args.music4all_k_core_min_user or 1} "
                f"item≥{args.music4all_k_core_min_item or 1}"
            )
        print(
            f"  Music4All slice: {len(rdf)} events, "
            f"{rdf['UserID'].nunique()} users, {rdf['MovieID'].nunique()} items{kmsg}"
        )
        if m4_month_eff:
            print(f"  Month filter: {m4_month_eff}")
        else:
            print("  Month filter: none (full preprocessed 2019)")

    print(f"Training {model_name}...")
    implicit_ds = args.dataset == DATASET_MUSIC4ALL_ONION_2019
    train_fit = (
        music4all_als_confidence_matrix(train_matrix)
        if implicit_ds and model_name.upper() == "ALS"
        else train_matrix
    )
    if model_name.upper() in ("BPR", "ITEMKNN", "DEEPMF"):
        model.fit(train_fit, for_implicit_feedback=implicit_ds)
    else:
        model.fit(train_fit)

    n_cand = n_candidates_for_dataset(args.dataset)
    print(f"Generating recommendations (n_candidates={n_cand}, n_recommendations={N_RECOMMENDATIONS})...")
    baseline_recs = {}
    candidate_recs = {}
    for user_idx in tqdm(test_user_indices, desc="Recommendations", unit="user", ncols=100):
        rated_items = set(train_fit[user_idx].indices)
        all_recs = model.recommend(user_idx, n_items=n_cand, items_to_ignore=rated_items)
        candidate_recs[user_idx] = all_recs
        baseline_recs[user_idx] = all_recs[:N_RECOMMENDATIONS]

    k_eval = N_RECOMMENDATIONS
    print(f"Evaluating baseline relevance (NDCG, P/R, HR, MRR @{k_eval})...")
    baseline_relevance, _ = evaluate_recommendations(
        baseline_recs, ground_truth, k_values=[k_eval]
    )
    print(
        f"  NDCG@{k_eval}: {baseline_relevance.get(f'ndcg@{k_eval}', 0):.4f}  "
        f"Precision@{k_eval}: {baseline_relevance.get(f'precision@{k_eval}', 0):.4f}  "
        f"Recall@{k_eval}: {baseline_relevance.get(f'recall@{k_eval}', 0):.4f}  "
        f"HR@{k_eval}: {baseline_relevance.get(f'hr@{k_eval}', 0):.4f}  "
        f"MRR@{k_eval}: {baseline_relevance.get(f'mrr@{k_eval}', 0):.4f}"
    )

    artifact = {
        'model_name': model_name,
        'candidate_recs': candidate_recs,
        'baseline_recs': baseline_recs,
        'ground_truth': ground_truth,
        'test_user_indices': test_user_indices,
        'n_recommendations': N_RECOMMENDATIONS,
        'n_candidates': n_cand,
        'baseline_relevance': baseline_relevance,
        'calibration_metrics': CALIBRATION_METRICS,
        'dataset': args.dataset,
        'music4all_max_users': m4_max,
        'music4all_k_core_min_user': args.music4all_k_core_min_user,
        'music4all_k_core_min_item': args.music4all_k_core_min_item,
        'music4all_month': m4_month_eff if args.dataset == DATASET_MUSIC4ALL_ONION_2019 else None,
        'cv_fold': args.cv_fold,
        'cv_folds': args.cv_folds,
        'test_ratio': args.test_ratio,
        'pipeline_seed': int(args.seed),
    }

    out_file = out_dir / "baseline_data.pkl"
    archive_existing_results_file(out_file)
    with open(out_file, 'wb') as f:
        pickle.dump(artifact, f)
    print(f"\nSaved baseline artifact  [dataset={args.dataset}]  →  {out_file}")
    print("Run Step 2 per attribute:  python experiments/step2_calibrate.py --model", model_name, "--attribute <attr>")


if __name__ == "__main__":
    main()
