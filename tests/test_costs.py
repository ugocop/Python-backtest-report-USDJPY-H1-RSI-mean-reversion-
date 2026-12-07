"""Costs reduce (or leave equal) net R versus zero-cost run."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data import load_ohlc
from src.engine import EngineConfig, run_backtest
from src.strategy import StrategyParams

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "USDJPY_H1.csv"


def test_costs_lower_or_equal_net_r() -> None:
    if not CSV.exists():
        pytest.skip("data/USDJPY_H1.csv missing")
    df = load_ohlc(CSV)
    base = dict(
        strategy=StrategyParams(),
        pip_size=0.01,
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )
    trades_cost, _ = run_backtest(
        df,
        EngineConfig(spread_pips=0.8, slippage_pips=0.2, **base),
    )
    trades_zero, _ = run_backtest(
        df,
        EngineConfig(spread_pips=0.0, slippage_pips=0.0, **base),
    )
    if trades_cost.empty and trades_zero.empty:
        return
    net_cost = float(trades_cost["r_multiple"].sum()) if len(trades_cost) else 0.0
    net_zero = float(trades_zero["r_multiple"].sum()) if len(trades_zero) else 0.0
    assert net_cost <= net_zero + 1e-12
