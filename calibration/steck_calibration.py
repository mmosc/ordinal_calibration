"""Steck greedy reranking: trade relevance vs calibration error."""
import sys
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).parent.parent))
from calibration.metrics import METRICS


class SteckCalibration:
    def __init__(self, metric="kl", lambda_reg=0.5):
        if metric not in METRICS:
            raise ValueError(f"Unknown metric: {metric}. Available: {list(METRICS.keys())}")
        if not (0 <= lambda_reg <= 1):
            raise ValueError(f"lambda_reg must be in [0, 1]. Got: {lambda_reg}")
        self.metric = metric
        self.metric_func = METRICS[metric]
        self.lambda_reg = lambda_reg

    def compute_recommendation_distribution(self, recommendations, item_buckets, n_buckets=5):
        if not recommendations:
            return np.ones(n_buckets) / n_buckets
        bucket_counts = np.zeros(n_buckets)
        total = 0
        for item_id, _score in recommendations:
            item_id_int = int(item_id)
            if item_id_int not in item_buckets:
                continue
            bucket = item_buckets[item_id_int]
            if 0 <= bucket < n_buckets:
                bucket_counts[bucket] += 1
                total += 1
        if total > 0:
            return bucket_counts / total
        return np.ones(n_buckets) / n_buckets

    def greedy_rerank(
        self, item_ids, original_scores, target_dist, item_buckets, n_items=10, n_buckets=5
    ):
        n_candidates = len(original_scores)
        selected = []
        remaining = set(range(n_candidates))
        scores_array = np.asarray(original_scores, dtype=float)
        current_dist = np.zeros(n_buckets)

        for _ in range(min(n_items, n_candidates)):
            best_item_idx = None
            best_score = -np.inf
            best_new_dist = None

            for idx in remaining:
                item_id_int = int(item_ids[idx])
                if item_id_int not in item_buckets:
                    continue
                bucket = item_buckets[item_id_int]
                if not (0 <= bucket < n_buckets):
                    continue

                if not selected:
                    new_dist = np.zeros(n_buckets)
                    new_dist[bucket] = 1.0
                else:
                    new_dist = (
                        current_dist * len(selected) + np.eye(n_buckets)[bucket]
                    ) / (len(selected) + 1)

                relevance = scores_array[idx]
                calibration_error = self.metric_func(target_dist, new_dist)
                # Steck: (1-λ)·relevance − λ·calibration_error
                objective = (1 - self.lambda_reg) * relevance - self.lambda_reg * calibration_error

                if objective > best_score:
                    best_score = objective
                    best_item_idx = idx
                    best_new_dist = new_dist

            if best_item_idx is None:
                break
            selected.append(best_item_idx)
            remaining.remove(best_item_idx)
            current_dist = best_new_dist

        return selected

    def calibrate_recommendations(self, recommendations, target_dist, item_buckets, n_buckets=5):
        if not recommendations:
            return []
        item_ids = [item_id for item_id, _ in recommendations]
        scores = np.array([score for _, score in recommendations])
        target_dist = np.array(target_dist, dtype=float)
        if target_dist.sum() == 0:
            target_dist = np.ones(n_buckets) / n_buckets
        else:
            target_dist = target_dist / target_dist.sum()
        selected_indices = self.greedy_rerank(
            item_ids, scores, target_dist, item_buckets,
            n_items=len(recommendations), n_buckets=n_buckets,
        )
        return [(item_ids[idx], scores[idx]) for idx in selected_indices]

    def calibrate_batch(self, all_recommendations, user_profiles, item_buckets, n_buckets=5):
        calibrated_recs = {}
        users_iter = all_recommendations.items()
        if TQDM_AVAILABLE:
            users_iter = tqdm(
                users_iter,
                desc="    Calibrating users",
                total=len(all_recommendations),
                unit="user",
                leave=False,
                ncols=100,
            )
        for user_id, recommendations in users_iter:
            if user_id in user_profiles:
                calibrated_recs[user_id] = self.calibrate_recommendations(
                    recommendations, user_profiles[user_id], item_buckets, n_buckets
                )
            else:
                calibrated_recs[user_id] = recommendations
        return calibrated_recs
