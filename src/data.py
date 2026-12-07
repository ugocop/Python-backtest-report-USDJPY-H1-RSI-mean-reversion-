"""Load and validate OHLC CSV data."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ["time", "open", "high", "low", "close", "tick_volume"]

logger = logging.getLogger(__name__)


def load_ohlc(path: str | Path) -> pd.DataFrame:
    """Load OHLC CSV, validate columns, sort, drop duplicate timestamps, report gaps.

    Returns a DataFrame indexed by UTC timestamps with columns
    open, high, low, close, tick_volume.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"OHLC file not found: {path}. Place the CSV at this path or update data_path in config."
        )

    try:
        df = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Failed to read CSV {path}: {exc}") from exc

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Expected exact names: {REQUIRED_COLUMNS}"
        )

    df = df[REQUIRED_COLUMNS].copy()
    try:
        df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%d %H:%M:%S", utc=True)
    except (ValueError, TypeError):
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="raise")

    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["tick_volume"] = pd.to_numeric(df["tick_volume"], errors="coerce")

    if df[["open", "high", "low", "close"]].isna().any().any():
        bad = int(df[["open", "high", "low", "close"]].isna().any(axis=1).sum())
        raise ValueError(f"CSV has {bad} row(s) with non-numeric OHLC values.")

    bad_hl = df["high"] < df["low"]
    if bad_hl.any():
        n = int(bad_hl.sum())
        examples = df.loc[bad_hl, "time"].head(3).tolist()
        raise ValueError(f"CSV has {n} row(s) with high < low. Examples: {examples}")

    df = df.sort_values("time", ascending=True)
    before = len(df)
    df = df.drop_duplicates(subset=["time"], keep="first")
    dupes = before - len(df)
    if dupes:
        logger.warning("Dropped %s duplicate timestamp row(s), kept first.", dupes)
        print(f"[data] Dropped {dupes} duplicate timestamp row(s) (kept first).")

    df = df.set_index("time")
    _report_weekday_gaps(df)

    return df


def _report_weekday_gaps(df: pd.DataFrame, max_gap_hours: float = 3.0) -> None:
    """Count and log gaps longer than max_gap_hours on weekdays. Does not fill."""
    if len(df) < 2:
        return
    deltas = df.index.to_series().diff()
    gap_mask = deltas > pd.Timedelta(hours=max_gap_hours)
    gap_times = df.index[gap_mask]
    weekday_gaps = 0
    for ts in gap_times:
        # Gap ends at ts; prior bar is the previous index
        prev = df.index[df.index.get_loc(ts) - 1]
        # Count if either side is a weekday (Mon-Fri)
        if prev.weekday() < 5 and ts.weekday() < 5:
            weekday_gaps += 1
    if weekday_gaps:
        logger.warning(
            "Found %s weekday gap(s) longer than %s hours (not filled).",
            weekday_gaps,
            max_gap_hours,
        )
        print(
            f"[data] Found {weekday_gaps} weekday gap(s) longer than "
            f"{max_gap_hours} hours (not filled)."
        )
