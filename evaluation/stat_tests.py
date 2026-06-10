"""Paired Wilcoxon tests with bootstrap CI and Holm–Bonferroni adjustment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class PairedTestResult:
    n: int
    mean_diff: float
    median_diff: float
    wilcoxon_p: float
    ci_low: float
    ci_high: float


def _paired_diffs(a: pd.Series, b: pd.Series) -> np.ndarray:
    df = pd.DataFrame({"a": a, "b": b}).dropna()
    d = (df["a"] - df["b"]).to_numpy(dtype=float)
    d = d[np.isfinite(d)]
    return d


def bootstrap_ci_mean(diffs: np.ndarray, *, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if diffs.size == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


def paired_wilcoxon_with_ci(a: pd.Series, b: pd.Series, *, n_boot: int = 10_000, alpha: float = 0.05) -> PairedTestResult:
    diffs = _paired_diffs(a, b)
    n = int(diffs.size)
    if n == 0:
        return PairedTestResult(n=0, mean_diff=float("nan"), median_diff=float("nan"), wilcoxon_p=float("nan"), ci_low=float("nan"), ci_high=float("nan"))

    try:
        p = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        p = 1.0

    lo, hi = bootstrap_ci_mean(diffs, n_boot=n_boot, alpha=alpha)
    return PairedTestResult(
        n=n,
        mean_diff=float(np.mean(diffs)),
        median_diff=float(np.median(diffs)),
        wilcoxon_p=p,
        ci_low=lo,
        ci_high=hi,
    )


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    ps = np.array([float(p) if p is not None else np.nan for p in p_values], dtype=float)
    m = ps.size
    adj = np.full_like(ps, np.nan)

    finite_mask = np.isfinite(ps)
    finite_idx = np.where(finite_mask)[0]
    if finite_idx.size == 0:
        return adj.tolist()

    finite_order = finite_idx[np.argsort(ps[finite_idx])]
    prev = 0.0
    for i, idx in enumerate(finite_order):
        k = m - i
        val = min(1.0, k * ps[idx])
        prev = max(prev, val)
        adj[idx] = prev
    return adj.tolist()

