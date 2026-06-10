"""Shared constants, paths, and prepare_experiment_data for the pipeline."""
import shutil
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.load_data import load_movielens_1m
from data.load_music4all import load_music4all_onion_2019, music4all_ratings_as_movielens_schema
from data.preprocess import (
    create_popularity_buckets,
    train_test_split_temporal,
    train_test_split_temporal_rolling,
    compute_user_profiles,
    ATTRIBUTE_CONFIG,
)

DATASET_MOVIELENS_1M = "movielens_1m"
DATASET_MUSIC4ALL_ONION_2019 = "music4all_onion_2019"

ATTRIBUTE_CHOICES = list(ATTRIBUTE_CONFIG.keys())
ATTRIBUTE_CHOICES_MUSIC4ALL = ["popularity", "popularity_206020"]

from data.build_ratings_matrix import build_ratings_matrix

N_RECOMMENDATIONS = 10
N_CANDIDATES =  100
N_CANDIDATES_MUSIC4ALL = 100
MUSIC4ALL_MIN_ITEM_TRAIN_COUNT = 8
MUSIC4ALL_MIN_ITEM_PLAYS_GLOBAL = 40


def n_candidates_for_dataset(dataset: str) -> int:
    if dataset == DATASET_MUSIC4ALL_ONION_2019:
        return N_CANDIDATES_MUSIC4ALL
    return N_CANDIDATES


def music4all_als_confidence_matrix(train_matrix):
    from scipy.sparse import csr_matrix
    import numpy as np

    if not isinstance(train_matrix, csr_matrix):
        train_matrix = csr_matrix(train_matrix)
    data = np.log1p(train_matrix.data.astype(np.float64))  # play-count confidence for ALS
    return csr_matrix((data, train_matrix.indices, train_matrix.indptr), shape=train_matrix.shape)
N_BUCKETS = 5
LAMBDA_VALUES = [0.0, 0.2, 0.5, 0.8, 0.9, 1.0]
CALIBRATION_METRICS = [
    "kl",
    "w1",
    "mw_l1",
    "cumulative_js",
    "js",
    "hellinger",
]
MIN_TRAINING_RATINGS = 10
MIN_RATING_GROUND_TRUTH = 3
TEST_RATIO = 0.2
TEST_RATIO_MUSIC4ALL = 0.2

DEFAULT_PIPELINE_SEED = 42


def set_global_seed(seed: int = DEFAULT_PIPELINE_SEED) -> int:
    import os
    import random

    seed = int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


RESULTS_SUBDIR_MOVIELENS_1M = "ml-1m"


def results_subdir_for_dataset(dataset: str) -> str:
    if dataset == DATASET_MOVIELENS_1M:
        return RESULTS_SUBDIR_MOVIELENS_1M
    if dataset == DATASET_MUSIC4ALL_ONION_2019:
        return "music4all_onion_2019"
    raise ValueError(f"Unknown dataset: {dataset!r}. Use {DATASET_MOVIELENS_1M!r} or {DATASET_MUSIC4ALL_ONION_2019!r}.")


def attribute_results_dir(dataset_root: Path | str, attribute: str) -> Path:
    return Path(dataset_root) / attribute


def experiment_results_csv_path(
    dataset_root: Path | str,
    model: str,
    attribute: str,
    *,
    suffix: str = "",
) -> Path:
    return attribute_results_dir(dataset_root, attribute) / f"experiment_results_{model}{suffix}.csv"


def get_results_dir(dataset: str = DATASET_MOVIELENS_1M, cv_fold: int | None = None) -> Path:
    sub = results_subdir_for_dataset(dataset)
    root = PROJECT_ROOT / "results" / sub
    if cv_fold is not None:
        root = root / f"cv_fold_{int(cv_fold)}"
    return root


def archive_existing_results_file(path: Path) -> None:
    resolved = path.resolve()
    results_root = (PROJECT_ROOT / "results").resolve()
    try:
        resolved.relative_to(results_root)
    except ValueError:
        return
    if "_archive" in resolved.parts:
        return
    if not resolved.is_file():
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest_dir = resolved.parent / "_archive" / stamp
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / resolved.name
    n = 0
    while dest.exists():
        n += 1
        dest = dest_dir / f"{resolved.stem}__dup{n}{resolved.suffix}"
    shutil.move(str(resolved), str(dest))


def get_baselines_dir(attribute="popularity", dataset: str = DATASET_MOVIELENS_1M, cv_fold: int | None = None):
    from experiments.results_layout import baselines_dir_for_attribute

    root = get_results_dir(dataset, cv_fold=cv_fold)
    return baselines_dir_for_attribute(root, attribute, dataset_key=dataset)


def attribute_choices_for_dataset(dataset: str) -> list[str]:
    if dataset == DATASET_MUSIC4ALL_ONION_2019:
        return list(ATTRIBUTE_CHOICES_MUSIC4ALL)
    return list(ATTRIBUTE_CHOICES)


def prepare_ground_truth(test_ratings_df, user_map, item_map, min_rating=MIN_RATING_GROUND_TRUTH):
    ground_truth = {}
    high_ratings = test_ratings_df[test_ratings_df['Rating'] >= min_rating]
    for _, row in high_ratings.iterrows():
        user_id, item_id = row['UserID'], row['MovieID']
        if user_id in user_map and item_id in item_map:
            user_idx, item_idx = user_map[user_id], item_map[item_id]
            if user_idx not in ground_truth:
                ground_truth[user_idx] = set()
            ground_truth[user_idx].add(item_idx)
    return ground_truth


def music4all_first_train_novel_item(
    test_ratings_df,
    train_ratings_df,
    user_map,
    item_map,
    *,
    min_item_train_count: int = MUSIC4ALL_MIN_ITEM_TRAIN_COUNT,
    min_rating: float = 1.0,
) -> dict[int, int]:
    train_items: dict[int, set[int]] = {}
    tr = train_ratings_df[train_ratings_df["Rating"] >= min_rating]
    item_train_plays: dict[int, int] = {}
    for _, row in tr.iterrows():
        uid = row["UserID"]
        if uid not in user_map:
            continue
        uix = user_map[uid]
        mid = row["MovieID"]
        if mid not in item_map:
            continue
        iix = item_map[mid]
        train_items.setdefault(uix, set()).add(iix)
        item_train_plays[iix] = item_train_plays.get(iix, 0) + 1

    first_novel: dict[int, int] = {}
    df = test_ratings_df[test_ratings_df["Rating"] >= min_rating].sort_values(
        ["UserID", "Timestamp"], kind="mergesort"
    )
    for user_id, grp in df.groupby("UserID", sort=False):
        if user_id not in user_map:
            continue
        uix = user_map[user_id]
        seen_train = train_items.get(uix, set())
        for _, row in grp.iterrows():
            mid = row["MovieID"]
            if mid not in item_map:
                continue
            iix = item_map[mid]
            if iix in seen_train:
                continue
            if item_train_plays.get(iix, 0) < min_item_train_count:
                continue
            first_novel[uix] = iix
            break
    return first_novel


def music4all_expand_ground_truth_ordinal_bucket(
    first_novel: dict[int, int],
    item_buckets: dict[int, int],
    train_matrix,
) -> dict[int, set[int]]:
    from collections import defaultdict

    by_bucket: dict[int, list[int]] = defaultdict(list)
    for iix, b in item_buckets.items():
        by_bucket[int(b)].append(int(iix))

    ground_truth: dict[int, set[int]] = {}
    for uix, iix in first_novel.items():
        b = item_buckets.get(iix)
        if b is None:
            continue
        seen = set(train_matrix[uix].indices)
        rel = {j for j in by_bucket[int(b)] if j not in seen}
        if rel:
            ground_truth[uix] = rel
    return ground_truth


def prepare_experiment_data(
    attribute="popularity",
    dataset: str = DATASET_MOVIELENS_1M,
    *,
    music4all_csv_path: str | None = None,
    music4all_max_users: int | None = 15_000,
    music4all_k_core_min_user: int | None = None,
    music4all_k_core_min_item: int | None = None,
    music4all_month: str | None = None,
    cv_fold: int | None = None,
    cv_folds: int = 5,
    test_ratio: float | None = None,
):
    if dataset == DATASET_MUSIC4ALL_ONION_2019 and attribute not in ATTRIBUTE_CHOICES_MUSIC4ALL:
        raise ValueError(
            f"Attribute {attribute!r} is not supported for Music4All (no release-year metadata in-repo). "
            f"Use one of: {ATTRIBUTE_CHOICES_MUSIC4ALL}"
        )

    cfg = ATTRIBUTE_CONFIG[attribute]
    n_buckets = cfg["n_buckets"]
    bucket_col = cfg["bucket_col"]
    bucket_labels = cfg["bucket_labels"]
    create_buckets = cfg["create_buckets"]

    if dataset == DATASET_MOVIELENS_1M:
        ratings_df, movies_df = load_movielens_1m()
        min_rating_gt = MIN_RATING_GROUND_TRUTH
    elif dataset == DATASET_MUSIC4ALL_ONION_2019:
        raw = load_music4all_onion_2019(
            music4all_csv_path,
            max_users=music4all_max_users,
            k_core_min_user=music4all_k_core_min_user,
            k_core_min_item=music4all_k_core_min_item,
            month=music4all_month,
        )
        ratings_df, movies_df = music4all_ratings_as_movielens_schema(raw)
        mg = MUSIC4ALL_MIN_ITEM_PLAYS_GLOBAL
        if mg > 1:
            popular_items = ratings_df.groupby("MovieID").size()
            popular_items = popular_items[popular_items >= mg].index
            ratings_df = ratings_df[ratings_df["MovieID"].isin(popular_items)]
            movies_df = movies_df[movies_df["MovieID"].isin(popular_items)]
        min_rating_gt = 1
    else:
        raise ValueError(f"Unknown dataset: {dataset!r}")

    movies_with_buckets = create_buckets(ratings_df, movies_df)
    if cv_fold is None:
        if test_ratio is not None:
            split_ratio = float(test_ratio)
        else:
            split_ratio = TEST_RATIO_MUSIC4ALL if dataset == DATASET_MUSIC4ALL_ONION_2019 else TEST_RATIO
        train_mask, test_mask = train_test_split_temporal(ratings_df, test_ratio=split_ratio)
    else:
        train_mask, test_mask = train_test_split_temporal_rolling(
            ratings_df, fold_index=cv_fold, n_folds=cv_folds
        )
    user_profiles = compute_user_profiles(
        ratings_df, movies_with_buckets, train_mask, n_buckets=n_buckets, attribute=attribute
    )

    ratings_matrix, user_map, item_map = build_ratings_matrix(ratings_df)
    train_ratings = ratings_df.loc[train_mask].copy()
    test_ratings = ratings_df.loc[test_mask].copy()
    train_matrix, _, _ = build_ratings_matrix(
        train_ratings, user_index_map=user_map, item_index_map=item_map
    )

    item_buckets = {}
    for _, row in movies_with_buckets.iterrows():
        item_id, bucket = row['MovieID'], row[bucket_col]
        if item_id in item_map:
            item_buckets[item_map[item_id]] = int(bucket)

    if dataset == DATASET_MUSIC4ALL_ONION_2019:
        first = music4all_first_train_novel_item(
            test_ratings, train_ratings, user_map, item_map
        )
        ground_truth = music4all_expand_ground_truth_ordinal_bucket(
            first, item_buckets, train_matrix
        )
    else:
        ground_truth = prepare_ground_truth(test_ratings, user_map, item_map, min_rating=min_rating_gt)

    test_events_per_user = test_ratings.groupby("UserID").size().to_dict()
    test_user_indices = []
    for uid in user_profiles['UserID'].unique():
        if uid not in user_map:
            continue
        user_idx = user_map[uid]
        n_train = train_matrix[user_idx].nnz
        n_test_events = int(test_events_per_user.get(uid, 0))
        if dataset == DATASET_MUSIC4ALL_ONION_2019:
            eligible = (
                user_idx in ground_truth
                and len(ground_truth[user_idx]) >= 1
                and n_test_events >= 5
                and n_train >= MIN_TRAINING_RATINGS
            )
        else:
            eligible = (
                user_idx in ground_truth
                and len(ground_truth[user_idx]) >= 5
                and n_train >= MIN_TRAINING_RATINGS
            )
        if eligible:
            test_user_indices.append(user_idx)

    target_distributions = {}
    for user_idx in test_user_indices:
        original_uid = None
        for oid, idx in user_map.items():
            if idx == user_idx:
                original_uid = oid
                break
        if original_uid is not None:
            profile = user_profiles[user_profiles['UserID'] == original_uid]
            if not profile.empty:
                row = profile.iloc[0]
                target_distributions[user_idx] = np.array([row[c] for c in bucket_labels])

    return {
        'train_matrix': train_matrix,
        'user_map': user_map,
        'item_map': item_map,
        'item_buckets': item_buckets,
        'ground_truth': ground_truth,
        'test_user_indices': test_user_indices,
        'target_distributions': target_distributions,
        'n_buckets': n_buckets,
        'user_profiles': user_profiles,
        'test_ratings': test_ratings,
        'train_ratings': train_ratings,
        'ratings_df': ratings_df,
        'movies_with_buckets': movies_with_buckets,
        'attribute': attribute,
        'bucket_labels': bucket_labels,
        'dataset': dataset,
        'music4all_month': music4all_month,
        'cv_fold': cv_fold,
        'cv_folds': cv_folds,
    }
