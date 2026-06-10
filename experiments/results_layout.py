"""Result directory paths (baselines, per-user CSVs, summary tables)."""
from __future__ import annotations

from pathlib import Path

def _attr_dir(dataset_root: Path | str, attribute: str) -> Path:
    return Path(dataset_root) / attribute


def baselines_dir_for_attribute(
    dataset_root: Path | str,
    attribute: str,
    *,
    dataset_key: str | None = None,
) -> Path:
    root = Path(dataset_root)
    primary = _attr_dir(root, attribute) / "baselines"
    if primary.is_dir():
        return primary
    if attribute == "popularity_206020":
        shared = _attr_dir(root, "popularity") / "baselines"
        if shared.is_dir():
            return shared
    if dataset_key == "movielens_1m" or dataset_key is None:
        legacy = root / ("baselines" if attribute == "popularity" else f"baselines_{attribute}")
        if legacy.is_dir():
            return legacy
    legacy2 = root / "baselines"
    return primary if not legacy2.is_dir() else legacy2


def per_user_metric_path(
    dataset_root: Path | str,
    attribute: str,
    model: str,
    metric: str,
    lambda_val: float,
) -> Path:
    safe_lambda = str(lambda_val).replace(".", "p")
    attr_root = _attr_dir(dataset_root, attribute)
    new_path = attr_root / "per_user" / model / f"per_user__metric={metric}__lambda={safe_lambda}.csv.gz"
    if new_path.is_file():
        return new_path
    return (
        Path(dataset_root)
        / "per_user"
        / attribute
        / model
        / f"per_user__metric={metric}__lambda={safe_lambda}.csv.gz"
    )
