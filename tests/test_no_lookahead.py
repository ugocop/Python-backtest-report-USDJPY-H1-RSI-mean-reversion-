"""No-lookahead: earlier trades must not change when later bars are appended."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data import load_ohlc
from src.engine import EngineConfig, run_backtest
from src.strategy import StrategyParams

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "USDJPY_H1.csv"


@pytest.fixture(scope="module")
def full_df() -> pd.DataFrame:
    if not CSV.exists():
        pytest.skip("data/USDJPY_H1.csv missing")
    return load_ohlc(CSV)


def _cfg() -> EngineConfig:
    return EngineConfig(
        strategy=StrategyParams(),
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )


def test_prefix_trades_identical(full_df: pd.DataFrame) -> None:
    """Trades that exit before a cut date match a run on the truncated CSV."""
    assert len(full_df) > 500
    cut_idx = len(full_df) // 2
    cut_time = full_df.index[cut_idx]

    trades_full, _ = run_backtest(full_df, _cfg())
    trades_cut, _ = run_backtest(full_df.iloc[: cut_idx + 1], _cfg())

    if trades_full.empty and trades_cut.empty:
        return

    early_full = trades_full[trades_full["exit_time"] < cut_time].copy()
    early_cut = trades_cut[
        trades_cut["exit_time"] < cut_time
    ].copy()

    cols = ["side", "signal_time", "entry_time", "entry_price"]
    assert len(early_full) == len(early_cut)
    if len(early_full) == 0:
        return
    left = early_full[cols].reset_index(drop=True)
    right = early_cut[cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False)
