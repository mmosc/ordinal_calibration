"""Clean Music4All play events and apply bipartite k-core filtering."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ("UserID", "ItemID", "Timestamp")


def validate_music4all_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Music4All interactions missing columns {missing}; have {list(df.columns)}")


def clean_music4all_interactions(df: pd.DataFrame) -> pd.DataFrame:
    validate_music4all_schema(df)
    out = df[list(REQUIRED_COLUMNS)].copy()
    out["ItemID"] = out["ItemID"].astype(str).str.strip()
    out = out[out["ItemID"].str.len() > 0]

    out["UserID"] = pd.to_numeric(out["UserID"], errors="coerce")
    out = out.dropna(subset=["UserID"])
    out["UserID"] = out["UserID"].astype(int)

    out["Timestamp"] = pd.to_datetime(out["Timestamp"], errors="coerce", utc=False)
    out = out.dropna(subset=["Timestamp"])

    out = out.sort_values(["Timestamp", "UserID", "ItemID"], kind="mergesort")
    out = out.drop_duplicates(subset=list(REQUIRED_COLUMNS), keep="first")
    out = out.reset_index(drop=True)
    out["Rating"] = 1.0
    return out


def apply_k_core_filter(
    df: pd.DataFrame,
    min_user_plays: int,
    min_item_plays: int,
    *,
    max_iterations: int = 30,
) -> pd.DataFrame:
    if min_user_plays <= 1 and min_item_plays <= 1:
        return df
    d = df.copy()
    n_prev = -1
    for _ in range(max_iterations):
        if len(d) == 0:
            break
        u_ok = d["UserID"].value_counts()
        u_ok = u_ok[u_ok >= min_user_plays].index
        d = d[d["UserID"].isin(u_ok)]

        i_ok = d["ItemID"].value_counts()
        i_ok = i_ok[i_ok >= min_item_plays].index
        d = d[d["ItemID"].isin(i_ok)]

        if len(d) == n_prev:
            break
        n_prev = len(d)
    return d.reset_index(drop=True)


def preprocess_music4all_slice(
    df: pd.DataFrame,
    *,
    k_core_min_user: int | None = None,
    k_core_min_item: int | None = None,
) -> pd.DataFrame:
    out = clean_music4all_interactions(df)
    mu = k_core_min_user if k_core_min_user is not None else 1
    mi = k_core_min_item if k_core_min_item is not None else 1
    if mu > 1 or mi > 1:
        out = apply_k_core_filter(out, mu, mi)
        out = out.sort_values(["Timestamp", "UserID", "ItemID"], kind="mergesort").reset_index(drop=True)
    return out
