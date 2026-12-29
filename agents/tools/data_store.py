"""
MyOura - Health data access for agent tools.

Single place where agent tools read real user data (Parquet sample data today,
Databricks later). Every function takes a user_id and only ever returns rows
for that user, so tools cannot leak another user's data.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "sample"

TABLES = ("sleep", "hrv", "activity", "stress", "readiness")


class UnknownUserError(KeyError):
    """Raised when a user_id has no data."""


@lru_cache(maxsize=None)
def _table(name: str) -> pd.DataFrame:
    path = DATA_DIR / (
        "user_profiles.parquet" if name == "profiles" else f"{name}_records.parquet"
    )
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def clear_cache() -> None:
    _table.cache_clear()


def list_users() -> list[str]:
    return sorted(_table("profiles")["user_id"].astype(str).unique())


def get_profile(user_id: str) -> Dict:
    df = _table("profiles")
    row = df[df["user_id"] == user_id]
    if row.empty:
        raise UnknownUserError(user_id)
    return row.iloc[0].to_dict()


def get_table(user_id: str, name: str, days: Optional[int] = None) -> pd.DataFrame:
    """Rows for ONE user, sorted by date, optionally the most recent `days` days."""
    if name not in TABLES:
        raise ValueError(f"Unknown table '{name}'. Choose from {TABLES}.")
    df = _table(name)
    df = df[df["user_id"] == user_id].sort_values("date")
    if df.empty:
        raise UnknownUserError(user_id)
    if days:
        df = df.tail(int(days))
    return df.reset_index(drop=True)


def user_frames(user_id: str) -> Dict[str, pd.DataFrame]:
    """All five tables for one user (copies; safe to hand to sandboxed code)."""
    return {n: get_table(user_id, n).copy() for n in TABLES}
