"""Relevance metrics at cutoff k (precision, recall, NDCG, HR, MRR, MAP)."""
import numpy as np
from typing import List, Set, Dict, Tuple

import pandas as pd


def precision_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if k == 0 or len(recommended_items) == 0:
        return 0.0
    top_k = recommended_items[:k]
    return sum(1 for item in top_k if item in relevant_items) / len(top_k)


def recall_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if len(relevant_items) == 0 or k == 0:
        return 0.0
    top_k = recommended_items[:k]
    if len(top_k) == 0:
        return 0.0
    return sum(1 for item in top_k if item in relevant_items) / len(relevant_items)


def ndcg_at_k(recommended_items: List[int], relevant_items: Set[int],
               item_scores: Dict[int, float] = None, k: int = None) -> float:
    if k is None:
        k = len(recommended_items)
    if k == 0 or len(recommended_items) == 0:
        return 0.0

    top_k = recommended_items[:k]
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in relevant_items:
            relevance = item_scores.get(item, 1.0) if item_scores else 1.0
            dcg += relevance / np.log2(i + 2)

    if item_scores:
        sorted_relevant = sorted(
            [item for item in relevant_items if item in item_scores],
            key=lambda x: item_scores[x],
            reverse=True
        )[:k]
    else:
        sorted_relevant = list(relevant_items)[:k]

    idcg = 0.0
    for i, item in enumerate(sorted_relevant):
        relevance = item_scores.get(item, 1.0) if item_scores else 1.0
        idcg += relevance / np.log2(i + 2)

    if idcg == 0:
        return 0.0
    return dcg / idcg


def hit_rate_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if k == 0 or len(recommended_items) == 0:
        return 0.0
    top_k = recommended_items[:k]
    return 1.0 if any(item in relevant_items for item in top_k) else 0.0


def reciprocal_rank_at_k(recommended_items: List[int], relevant_items: Set[int], k: int) -> float:
    if k == 0 or len(recommended_items) == 0:
        return 0.0
    top_k = recommended_items[:k]
    for i, item in enumerate(top_k):
        if item in relevant_items:
            return 1.0 / (i + 1)
    return 0.0


def mean_average_precision(recommended_items: List[int], relevant_items: Set[int]) -> float:
    if len(relevant_items) == 0 or len(recommended_items) == 0:
        return 0.0

    precisions = []
    relevant_count = 0
    for i, item in enumerate(recommended_items):
        if item in relevant_items:
            relevant_count += 1
            precisions.append(relevant_count / (i + 1))

    if len(precisions) == 0:
        return 0.0
    return np.mean(precisions)


def evaluate_recommendations(recommendations: Dict[int, List[Tuple[int, float]]],
                            ground_truth: Dict[int, Set[int]],
                            k_values: List[int] = [5, 10, 20, 50],
                            item_scores: Dict[int, Dict[int, float]] = None) -> Dict:
    results = {
        'precision': {k: [] for k in k_values},
        'recall': {k: [] for k in k_values},
        'ndcg': {k: [] for k in k_values},
        'hr': {k: [] for k in k_values},
        'mrr': {k: [] for k in k_values},
        'map': []
    }

    for user_id, rec_items in recommendations.items():
        if user_id not in ground_truth:
            continue
        relevant_items = ground_truth[user_id]
        if len(relevant_items) == 0:
            continue

        item_ids = [item_id for item_id, _ in rec_items]
        user_item_scores = item_scores.get(user_id, {}) if item_scores else None

        for k in k_values:
            results['precision'][k].append(precision_at_k(item_ids, relevant_items, k))
            results['recall'][k].append(recall_at_k(item_ids, relevant_items, k))
            results['ndcg'][k].append(
                ndcg_at_k(item_ids, relevant_items, user_item_scores, k)
            )
            results['hr'][k].append(hit_rate_at_k(item_ids, relevant_items, k))
            results['mrr'][k].append(reciprocal_rank_at_k(item_ids, relevant_items, k))

        results['map'].append(mean_average_precision(item_ids, relevant_items))

    summary = {}
    for k in k_values:
        summary[f'precision@{k}'] = np.mean(results['precision'][k]) if results['precision'][k] else 0.0
        summary[f'recall@{k}'] = np.mean(results['recall'][k]) if results['recall'][k] else 0.0
        summary[f'ndcg@{k}'] = np.mean(results['ndcg'][k]) if results['ndcg'][k] else 0.0
        summary[f'hr@{k}'] = np.mean(results['hr'][k]) if results['hr'][k] else 0.0
        summary[f'mrr@{k}'] = np.mean(results['mrr'][k]) if results['mrr'][k] else 0.0

    summary['map'] = np.mean(results['map']) if results['map'] else 0.0
    return summary, results


def evaluate_recommendations_per_user(
    recommendations: Dict[int, List[Tuple[int, float]]],
    ground_truth: Dict[int, Set[int]],
    *,
    k: int,
    item_scores: Dict[int, Dict[int, float]] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, float | int]] = []
    for user_id, rec_items in recommendations.items():
        if user_id not in ground_truth:
            continue
        relevant_items = ground_truth[user_id]
        if len(relevant_items) == 0:
            continue

        item_ids = [item_id for item_id, _ in rec_items]
        user_item_scores = item_scores.get(user_id, {}) if item_scores else None

        rows.append(
            {
                "user_id": int(user_id),
                f"precision@{k}": float(precision_at_k(item_ids, relevant_items, k)),
                f"recall@{k}": float(recall_at_k(item_ids, relevant_items, k)),
                f"ndcg@{k}": float(ndcg_at_k(item_ids, relevant_items, user_item_scores, k)),
                f"hr@{k}": float(hit_rate_at_k(item_ids, relevant_items, k)),
                f"mrr@{k}": float(reciprocal_rank_at_k(item_ids, relevant_items, k)),
            }
        )
    return pd.DataFrame(rows)
