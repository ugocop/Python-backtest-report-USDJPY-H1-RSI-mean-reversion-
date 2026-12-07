"""Stop beats RSI exit; gap through stop exits at the open. Synthetic data only."""

from __future__ import annotations

import pandas as pd

import src.engine as engine_mod
from src.engine import EngineConfig, run_backtest
from src.strategy import StrategyParams


def _frame(n: int = 30, start: str = "2024-01-01") -> pd.DataFrame:
    times = pd.date_range(start, periods=n, freq="h", tz="UTC")
    # Flat market defaults
    df = pd.DataFrame(
        {
            "open": 100.0,
            "high": 100.5,
            "low": 99.5,
            "close": 100.0,
            "tick_volume": 10,
        },
        index=times,
    )
    return df


def test_stop_priority_when_rsi_exit_also_applies(monkeypatch) -> None:
    """While open (not pending), stop is checked before RSI exit is scheduled."""
    df = _frame(25)

    df.iloc[17, df.columns.get_loc("open")] = 100.0
    df.iloc[17, df.columns.get_loc("high")] = 100.2
    df.iloc[17, df.columns.get_loc("low")] = 99.8
    df.iloc[17, df.columns.get_loc("close")] = 100.0

    # Bar 18: still open; low through SL and RSI would also exit on close
    df.iloc[18, df.columns.get_loc("open")] = 99.9
    df.iloc[18, df.columns.get_loc("high")] = 100.0
    df.iloc[18, df.columns.get_loc("low")] = 98.5
    df.iloc[18, df.columns.get_loc("close")] = 98.8

    def fake_indicators(data, rsi_period=14, atr_period=14):
        out = data.copy()
        out["rsi"] = 40.0
        out["atr"] = 1.0
        out.iloc[15, out.columns.get_loc("rsi")] = 25.0
        out.iloc[16, out.columns.get_loc("rsi")] = 35.0
        # Entry bar: no RSI exit yet
        out.iloc[17, out.columns.get_loc("rsi")] = 40.0
        # Same bar as stop hit: RSI exit would apply, but stop wins first
        out.iloc[18, out.columns.get_loc("rsi")] = 60.0
        return out

    monkeypatch.setattr(engine_mod, "add_indicators", fake_indicators)

    cfg = EngineConfig(
        pip_size=0.01,
        spread_pips=0.0,
        slippage_pips=0.0,
        sl_atr_mult=1.0,  # SL = 99.0
        strategy=StrategyParams(allow_short=False, allow_long=True),
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )
    trades, _ = run_backtest(df, cfg)
    assert len(trades) >= 1
    row = trades.iloc[0]
    assert row["exit_reason"] == "sl"
    assert row["side"] == "long"
    assert abs(float(row["exit_price"]) - 99.0) < 1e-9


def test_pending_rsi_exit_ignores_midbar_stop(monkeypatch) -> None:
    """Scheduled RSI exit fills at open even if that bar later touches the SL."""
    df = _frame(25)

    df.iloc[17, df.columns.get_loc("open")] = 100.0
    df.iloc[17, df.columns.get_loc("high")] = 100.2
    df.iloc[17, df.columns.get_loc("low")] = 99.8
    df.iloc[17, df.columns.get_loc("close")] = 100.0

    # Bar 18: open clean of SL, but low later through SL
    df.iloc[18, df.columns.get_loc("open")] = 99.9
    df.iloc[18, df.columns.get_loc("high")] = 100.0
    df.iloc[18, df.columns.get_loc("low")] = 98.5
    df.iloc[18, df.columns.get_loc("close")] = 98.8

    def fake_indicators(data, rsi_period=14, atr_period=14):
        out = data.copy()
        out["rsi"] = 40.0
        out["atr"] = 1.0
        out.iloc[15, out.columns.get_loc("rsi")] = 25.0
        out.iloc[16, out.columns.get_loc("rsi")] = 35.0
        # Schedule RSI exit on entry bar close
        out.iloc[17, out.columns.get_loc("rsi")] = 55.0
        out.iloc[18, out.columns.get_loc("rsi")] = 60.0
        return out

    monkeypatch.setattr(engine_mod, "add_indicators", fake_indicators)

    cfg = EngineConfig(
        pip_size=0.01,
        spread_pips=0.0,
        slippage_pips=0.0,
        sl_atr_mult=1.0,
        strategy=StrategyParams(allow_short=False, allow_long=True),
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )
    trades, _ = run_backtest(df, cfg)
    assert len(trades) >= 1
    row = trades.iloc[0]
    assert row["exit_reason"] == "rsi_exit"
    assert abs(float(row["exit_price"]) - 99.9) < 1e-9


def test_gap_through_stop_exits_at_open(monkeypatch) -> None:
    df = _frame(25)

    def fake_indicators(data, rsi_period=14, atr_period=14):
        out = data.copy()
        out["rsi"] = 40.0
        out["atr"] = 1.0
        out.iloc[15, out.columns.get_loc("rsi")] = 20.0
        out.iloc[16, out.columns.get_loc("rsi")] = 35.0
        return out

    monkeypatch.setattr(engine_mod, "add_indicators", fake_indicators)

    # Entry bar 17
    df.iloc[17, df.columns.get_loc("open")] = 100.0
    df.iloc[17, df.columns.get_loc("low")] = 99.5
    df.iloc[17, df.columns.get_loc("high")] = 100.2
    df.iloc[17, df.columns.get_loc("close")] = 100.0

    # Gap bar 18: open already through SL (99.0)
    df.iloc[18, df.columns.get_loc("open")] = 98.0
    df.iloc[18, df.columns.get_loc("high")] = 98.2
    df.iloc[18, df.columns.get_loc("low")] = 97.5
    df.iloc[18, df.columns.get_loc("close")] = 97.8

    cfg = EngineConfig(
        pip_size=0.01,
        spread_pips=0.0,
        slippage_pips=0.0,
        sl_atr_mult=1.0,
        strategy=StrategyParams(allow_short=False, allow_long=True),
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )
    trades, _ = run_backtest(df, cfg)
    assert len(trades) >= 1
    row = trades.iloc[0]
    assert row["exit_reason"] == "sl"
    assert abs(float(row["exit_price"]) - 98.0) < 1e-9


def test_one_position_no_overlap(monkeypatch) -> None:
    df = _frame(40)

    def fake_indicators(data, rsi_period=14, atr_period=14):
        out = data.copy()
        out["rsi"] = 50.0
        out["atr"] = 0.5
        # Two long signals close together — second must be ignored while in trade
        out.iloc[15, out.columns.get_loc("rsi")] = 20.0
        out.iloc[16, out.columns.get_loc("rsi")] = 35.0
        out.iloc[18, out.columns.get_loc("rsi")] = 20.0
        out.iloc[19, out.columns.get_loc("rsi")] = 35.0
        # Exit first trade via RSI on bar 22 → pending, fill 23
        out.iloc[22, out.columns.get_loc("rsi")] = 55.0
        return out

    monkeypatch.setattr(engine_mod, "add_indicators", fake_indicators)

    # Keep prices away from stops
    df["low"] = 99.0
    df["high"] = 101.0
    df["open"] = 100.0
    df["close"] = 100.0

    cfg = EngineConfig(
        spread_pips=0.0,
        slippage_pips=0.0,
        sl_atr_mult=2.0,
        strategy=StrategyParams(allow_short=False, allow_long=True),
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )
    trades, _ = run_backtest(df, cfg)
    assert len(trades) >= 1
    for i in range(len(trades) - 1):
        assert trades.iloc[i]["exit_time"] <= trades.iloc[i + 1]["entry_time"]
    # Second signal at 19 should not create overlapping entry while first is open
    # (first entered 17, RSI exit scheduled 22, filled 23)
    if len(trades) >= 2:
        assert trades.iloc[1]["entry_time"] >= trades.iloc[0]["exit_time"]


def test_determinism_two_runs(monkeypatch) -> None:
    df = _frame(30)

    def fake_indicators(data, rsi_period=14, atr_period=14):
        out = data.copy()
        out["rsi"] = 50.0
        out["atr"] = 1.0
        out.iloc[15, out.columns.get_loc("rsi")] = 25.0
        out.iloc[16, out.columns.get_loc("rsi")] = 40.0
        out.iloc[20, out.columns.get_loc("rsi")] = 55.0
        return out

    monkeypatch.setattr(engine_mod, "add_indicators", fake_indicators)
    cfg = EngineConfig(
        spread_pips=0.0,
        slippage_pips=0.0,
        strategy=StrategyParams(allow_short=False),
        split_date=pd.Timestamp("2025-01-01", tz="UTC"),
    )
    t1, _ = run_backtest(df, cfg)
    t2, _ = run_backtest(df, cfg)
    pd.testing.assert_frame_equal(t1, t2)
