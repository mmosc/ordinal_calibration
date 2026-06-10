"""Calibration error between recommendation and user target distributions."""
import numpy as np
from typing import Dict, List, Tuple
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from calibration.metrics import METRICS


def compute_recommendation_distribution(recommendations: List[Tuple[int, float]],
                                       item_buckets: Dict[int, int],
                                       n_buckets: int = 5) -> np.ndarray:
    if len(recommendations) == 0:
        return np.ones(n_buckets) / n_buckets

    bucket_counts = np.zeros(n_buckets)
    total = 0
    for item_id, _ in recommendations:
        item_id_int = int(item_id)
        if item_id_int in item_buckets:
            bucket = item_buckets[item_id_int]
            if 0 <= bucket < n_buckets:
                bucket_counts[bucket] += 1
                total += 1

    if total > 0:
        return bucket_counts / total
    return np.ones(n_buckets) / n_buckets


def evaluate_calibration(recommendations: Dict[int, List[Tuple[int, float]]],
                        target_distributions: Dict[int, np.ndarray],
                        item_buckets: Dict[int, int],
                        metrics: List[str] = None,
                        n_buckets: int = 5) -> Dict:
    if metrics is None:
        metrics = list(METRICS.keys())

    results = {metric: [] for metric in metrics}

    for user_id, rec_items in recommendations.items():
        if user_id not in target_distributions or len(rec_items) == 0:
            continue

        target_dist = target_distributions[user_id]
        rec_dist = compute_recommendation_distribution(rec_items, item_buckets, n_buckets)

        if target_dist.sum() == 0:
            target_dist = np.ones(n_buckets) / n_buckets
        else:
            target_dist = target_dist / target_dist.sum()

        if rec_dist.sum() == 0:
            continue

        for metric in metrics:
            if metric in METRICS:
                try:
                    value = METRICS[metric](target_dist, rec_dist)
                    if not np.isnan(value) and np.isfinite(value):
                        results[metric].append(value)
                except Exception:
                    pass

    summary = {}
    for metric in metrics:
        if results[metric]:
            summary[metric] = np.mean(results[metric])
            summary[f'{metric}_std'] = np.std(results[metric])
        else:
            summary[metric] = np.nan
            summary[f'{metric}_std'] = np.nan

    return summary, results


def evaluate_calibration_per_user(
    recommendations: Dict[int, List[Tuple[int, float]]],
    target_distributions: Dict[int, np.ndarray],
    item_buckets: Dict[int, int],
    *,
    metrics: List[str] | None = None,
    n_buckets: int = 5,
) -> pd.DataFrame:
    if metrics is None:
        metrics = list(METRICS.keys())

    rows: list[dict[str, float | int]] = []
    for user_id, rec_items in recommendations.items():
        if user_id not in target_distributions or len(rec_items) == 0:
            continue

        target_dist = target_distributions[user_id]
        rec_dist = compute_recommendation_distribution(rec_items, item_buckets, n_buckets)

        if target_dist.sum() == 0:
            target_dist = np.ones(n_buckets) / n_buckets
        else:
            target_dist = target_dist / target_dist.sum()

        if rec_dist.sum() == 0:
            continue

        row: dict[str, float | int] = {"user_id": int(user_id)}
        ok = False
        for metric in metrics:
            if metric not in METRICS:
                continue
            try:
                value = float(METRICS[metric](target_dist, rec_dist))
            except Exception:
                continue
            if not np.isnan(value) and np.isfinite(value):
                row[metric] = value
                ok = True
        if ok:
            rows.append(row)
    return pd.DataFrame(rows)
