"""MovieLens attribute buckets, user profiles, temporal train/test splits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))


def create_popularity_buckets(ratings_df, movies_df, n_buckets=5):
    rating_counts = ratings_df.groupby("MovieID").size().reset_index(name="RatingCount")
    movies_with_counts = movies_df.merge(rating_counts, on="MovieID", how="left")
    movies_with_counts["RatingCount"] = movies_with_counts["RatingCount"].fillna(0)
    quantiles = np.linspace(0, 1, n_buckets + 1)
    thresholds = movies_with_counts["RatingCount"].quantile(quantiles).values

    def assign_bucket(count):
        for i in range(n_buckets):
            if count <= thresholds[i + 1]:
                return i
        return n_buckets - 1

    movies_with_counts["PopularityBucket"] = movies_with_counts["RatingCount"].apply(assign_bucket)
    labels = {0: "Obscure", 1: "Niche", 2: "Average", 3: "Popular", 4: "Blockbuster"}
    movies_with_counts["PopularityLabel"] = movies_with_counts["PopularityBucket"].map(labels)
    return movies_with_counts


def create_popularity_buckets_206020(ratings_df, movies_df):
    rating_counts = ratings_df.groupby("MovieID").size().reset_index(name="RatingCount")
    movies_with_counts = movies_df.merge(rating_counts, on="MovieID", how="left")
    movies_with_counts["RatingCount"] = movies_with_counts["RatingCount"].fillna(0)
    q20 = movies_with_counts["RatingCount"].quantile(0.20)
    q80 = movies_with_counts["RatingCount"].quantile(0.80)

    def assign_bucket(count):
        if count <= q20:
            return 0
        if count <= q80:
            return 1
        return 2

    movies_with_counts["PopularityBucket"] = movies_with_counts["RatingCount"].apply(assign_bucket)
    movies_with_counts["PopularityLabel"] = movies_with_counts["PopularityBucket"].map(
        {0: "LowPop", 1: "MidPop", 2: "HighPop"}
    )
    return movies_with_counts


def create_release_buckets_literature(movies_df, thresholds=(1970, 1980, 1990)):
    def assign_bucket(year):
        if pd.isna(year) or year < 1900:
            return 1
        for i, t in enumerate(thresholds):
            if year < t:
                return i
        return len(thresholds)

    movies_df = movies_df.copy()
    movies_df["ReleaseBucket"] = movies_df["Year"].apply(assign_bucket)
    labels = {0: "Old", 1: "70s", 2: "80s", 3: "90s"}
    movies_df["ReleaseLabel"] = movies_df["ReleaseBucket"].map(labels)
    return movies_df


# attribute name → bucket count, column, labels, bucket builder
ATTRIBUTE_CONFIG = {
    "popularity": {
        "n_buckets": 5,
        "bucket_col": "PopularityBucket",
        "bucket_labels": ["Obscure", "Niche", "Average", "Popular", "Blockbuster"],
        "create_buckets": create_popularity_buckets,
    },
    "popularity_206020": {
        "n_buckets": 3,
        "bucket_col": "PopularityBucket",
        "bucket_labels": ["LowPop", "MidPop", "HighPop"],
        "create_buckets": create_popularity_buckets_206020,
    },
    "release_literature": {
        "n_buckets": 4,
        "bucket_col": "ReleaseBucket",
        "bucket_labels": ["Old", "70s", "80s", "90s"],
        "create_buckets": lambda r, m: create_release_buckets_literature(m),
    },
}


def compute_user_profiles(ratings_df, movies_df, train_mask=None, n_buckets=None, attribute="popularity"):
    cfg = ATTRIBUTE_CONFIG[attribute]
    bucket_col = cfg["bucket_col"]
    bucket_labels = cfg["bucket_labels"]
    n_buckets = n_buckets or cfg["n_buckets"]

    if train_mask is not None:
        ratings_subset = ratings_df.loc[train_mask].copy() if isinstance(train_mask, pd.Series) else ratings_df[train_mask].copy()
    else:
        ratings_subset = ratings_df.copy()
    ratings_with_buckets = ratings_subset.merge(
        movies_df[["MovieID", bucket_col]], on="MovieID", how="inner"
    )
    user_bucket_counts = ratings_with_buckets.groupby(["UserID", bucket_col]).size().reset_index(name="Count")
    user_bucket_matrix = user_bucket_counts.pivot(
        index="UserID", columns=bucket_col, values="Count"
    ).fillna(0)
    user_profiles = user_bucket_matrix.div(user_bucket_matrix.sum(axis=1), axis=0)
    for b in range(n_buckets):
        if b not in user_profiles.columns:
            user_profiles[b] = 0.0
    user_profiles = user_profiles[[b for b in range(n_buckets)]]
    user_profiles.columns = bucket_labels
    user_profiles = user_profiles.reset_index()
    return user_profiles


def train_test_split_temporal(ratings_df, test_ratio=0.2):
    ratings_sorted = ratings_df.sort_values("Timestamp").copy()
    n_test = int(len(ratings_sorted) * test_ratio)
    test_mask = np.zeros(len(ratings_sorted), dtype=bool)
    test_mask[-n_test:] = True
    train_mask = ~test_mask
    train_mask = pd.Series(train_mask, index=ratings_sorted.index)
    test_mask = pd.Series(test_mask, index=ratings_sorted.index)
    return train_mask, test_mask


def train_test_split_temporal_rolling(ratings_df, fold_index: int, n_folds: int = 5):
    if not (0 <= fold_index < n_folds):
        raise ValueError(f"fold_index must be in [0, {n_folds}), got {fold_index}")
    ratings_sorted = ratings_df.sort_values("Timestamp").copy()
    n = len(ratings_sorted)
    n_segs = n_folds + 1
    bounds = [int(round(i * n / n_segs)) for i in range(n_segs + 1)]
    bounds[0] = 0
    bounds[-1] = n
    for i in range(1, len(bounds) - 1):
        bounds[i] = max(bounds[i], bounds[i - 1])

    test_start = bounds[fold_index + 1]
    test_end = bounds[fold_index + 2]
    if test_end <= test_start:
        raise ValueError("Empty test fold: increase data or use fewer folds.")

    sorted_idx = ratings_sorted.index
    train_idx = sorted_idx[:test_start]
    test_idx = sorted_idx[test_start:test_end]

    train_mask = pd.Series(False, index=ratings_df.index)
    test_mask = pd.Series(False, index=ratings_df.index)
    train_mask.loc[train_idx] = True
    test_mask.loc[test_idx] = True
    return train_mask, test_mask
