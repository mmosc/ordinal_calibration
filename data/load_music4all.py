"""Load Music4All Onion 2019 interactions (CSV or Parquet)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Iterator

import pandas as pd

from data.preprocess_music4all import preprocess_music4all_slice

DEFAULT_MUSIC4ALL_MONTH = "2019-03"
_NO_MONTH_FILTER = frozenset({"all", "none", ""})
_INTERACTION_COLUMNS = ("UserID", "ItemID", "Timestamp")


def normalize_music4all_month_filter(month: str | None) -> str | None:
    if month is None:
        return None
    s = str(month).strip()
    if s.lower() in _NO_MONTH_FILTER:
        return None
    return s


def default_music4all_csv_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    return (
        root
        / "dataset_music4all_onion"
        / "preprocessed_2019"
        / "interactions_2019_min2playsPerUserTrack.csv"
    )


def default_music4all_parquet_path(csv_path: Path | None = None) -> Path:
    return (csv_path or default_music4all_csv_path()).with_suffix(".parquet")


def _prefer_compact_sibling(path: Path) -> Path:
    if path.suffix.lower() == ".csv":
        parquet = path.with_suffix(".parquet")
        if parquet.is_file():
            return parquet
    return path


def resolve_music4all_interactions_path(path: Path | str | None = None) -> Path:
    if path is not None:
        p = _prefer_compact_sibling(Path(path))
        if not p.is_file():
            raise FileNotFoundError(f"Music4All interactions file not found: {p}")
        return p
    parquet = default_music4all_parquet_path()
    csv_path = default_music4all_csv_path()
    if parquet.is_file():
        return parquet
    if csv_path.is_file():
        return csv_path
    raise FileNotFoundError(
        f"Music4All interactions not found: {parquet} or {csv_path}. "
        "Place the CSV or Parquet file under dataset_music4all_onion/preprocessed_2019/."
    )


def _validate_month(month: str | None) -> pd.Period | None:
    if month is None:
        return None
    try:
        return pd.Period(month, freq="M")
    except Exception as e:
        raise ValueError(f"Invalid month {month!r}. Use YYYY-MM, e.g. 2019-03.") from e


def _filter_month(df: pd.DataFrame, month_period: pd.Period | None) -> pd.DataFrame:
    if month_period is None:
        return df
    return df[df["Timestamp"].dt.to_period("M") == month_period]


def _ensure_timestamp_datetime(df: pd.DataFrame) -> pd.DataFrame:
    if "Timestamp" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["Timestamp"]):
        out = df.copy()
        out["Timestamp"] = pd.to_datetime(out["Timestamp"], errors="coerce")
        return out
    return df


def _iter_interaction_chunks(
    path: Path,
    *,
    columns: list[str],
    chunksize: int,
) -> Iterator[pd.DataFrame]:
    if path.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ImportError(f"Reading {path} requires pyarrow") from e
        pf = pq.ParquetFile(path)
        avail = set(pf.schema_arrow.names)
        cols = [c for c in columns if c in avail]
        for batch in pf.iter_batches(batch_size=chunksize, columns=cols):
            yield _ensure_timestamp_datetime(batch.to_pandas())
        return
    parse_dates = ["Timestamp"] if "Timestamp" in columns else None
    for chunk in pd.read_csv(path, usecols=columns, parse_dates=parse_dates, chunksize=chunksize):
        yield chunk


def _read_interactions_full(path: Path, *, columns: list[str]) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        try:
            df = pd.read_parquet(path, columns=columns)
        except ImportError as e:
            raise ImportError(f"Reading {path} requires pyarrow") from e
        return _ensure_timestamp_datetime(df)
    return pd.read_csv(path, usecols=columns, parse_dates=["Timestamp"])


def load_music4all_onion_2019(
    csv_path: Path | str | None = None,
    *,
    max_users: int | None = 15_000,
    chunksize: int = 1_000_000,
    k_core_min_user: int | None = None,
    k_core_min_item: int | None = None,
    month: str | None = None,
) -> pd.DataFrame:
    path = resolve_music4all_interactions_path(csv_path)
    month_period = _validate_month(month)
    usecols = list(_INTERACTION_COLUMNS)

    if max_users is None:
        df = _read_interactions_full(path, columns=usecols)
        df = _filter_month(df, month_period)
        return preprocess_music4all_slice(
            df, k_core_min_user=k_core_min_user, k_core_min_item=k_core_min_item
        )

    user_counts: dict[int, int] = defaultdict(int)
    pass1_cols = ["UserID"] if month_period is None else ["UserID", "Timestamp"]
    for chunk in _iter_interaction_chunks(path, columns=pass1_cols, chunksize=chunksize):
        if month_period is not None:
            chunk = _filter_month(chunk, month_period)
            if chunk.empty:
                continue
        for uid, c in chunk["UserID"].value_counts().items():
            user_counts[int(uid)] += int(c)

    keep = {u for u, _ in sorted(user_counts.items(), key=lambda x: -x[1])[:max_users]}
    del user_counts

    parts: list[pd.DataFrame] = []
    for chunk in _iter_interaction_chunks(path, columns=usecols, chunksize=chunksize):
        if month_period is not None:
            chunk = _filter_month(chunk, month_period)
            if chunk.empty:
                continue
        sub = chunk[chunk["UserID"].isin(keep)]
        if not sub.empty:
            parts.append(sub)
    if not parts:
        raise RuntimeError("No rows left after user filter; check max_users or data path.")
    df = pd.concat(parts, ignore_index=True)
    return preprocess_music4all_slice(
        df, k_core_min_user=k_core_min_user, k_core_min_item=k_core_min_item
    )


def music4all_ratings_as_movielens_schema(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ratings = df.copy()
    ratings["MovieID"] = ratings["ItemID"].astype(str)
    ratings = ratings.drop(columns=["ItemID"])
    movies = pd.DataFrame({"MovieID": ratings["MovieID"].unique()})
    return ratings, movies
