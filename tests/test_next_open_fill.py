"""Entry fills at next bar open; costs move fill adversely by exactly cost."""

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
def run_result():
    if not CSV.exists():
        pytest.skip("data/USDJPY_H1.csv missing")
    df = load_ohlc(CSV)
    cfg = EngineConfig(
        strategy=StrategyParams(),
        spread_pips=0.8,
        slippage_pips=0.2,
        pip_size=0.01,
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )
    trades, _ = run_backtest(df, cfg)
    return df, trades, cfg


def test_entry_is_next_bar_open(run_result) -> None:
    df, trades, cfg = run_result
    if trades.empty:
        pytest.skip("no trades")
    cost = (cfg.spread_pips + cfg.slippage_pips) * cfg.pip_size
    for _, row in trades.iterrows():
        sig = pd.Timestamp(row["signal_time"])
        ent = pd.Timestamp(row["entry_time"])
        assert sig in df.index
        assert ent in df.index
        sig_pos = df.index.get_loc(sig)
        ent_pos = df.index.get_loc(ent)
        assert ent_pos == sig_pos + 1
        raw_open = float(df.loc[ent, "open"])
        if row["side"] == "long":
            assert abs(float(row["entry_price"]) - (raw_open + cost)) < 1e-9
        else:
            assert abs(float(row["entry_price"]) - (raw_open - cost)) < 1e-9
