"""Closed-bar RSI mean-reversion entry and exit signals."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class StrategyParams:
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    rsi_exit: float = 50.0
    rsi_period: int = 14
    atr_period: int = 14
    allow_long: bool = True
    allow_short: bool = True


def warmup_bars(params: StrategyParams) -> int:
    """First bar index at which signals are allowed (0-based)."""
    return max(params.rsi_period, params.atr_period) + 1


def entry_signal_at(
    rsi: pd.Series,
    t: int,
    params: StrategyParams,
) -> str | None:
    """Evaluate entry on closed bar t. Returns 'long', 'short', or None.

    Long: RSI[t-1] <= oversold and RSI[t] > oversold (cross back above).
    Short: RSI[t-1] >= overbought and RSI[t] < overbought (cross back below).
    If both fire on the same bar, take neither.
    """
    if t < warmup_bars(params) or t < 1:
        return None
    prev = float(rsi.iloc[t - 1])
    cur = float(rsi.iloc[t])
    if pd.isna(prev) or pd.isna(cur):
        return None

    long_sig = (
        params.allow_long
        and prev <= params.rsi_oversold
        and cur > params.rsi_oversold
    )
    short_sig = (
        params.allow_short
        and prev >= params.rsi_overbought
        and cur < params.rsi_overbought
    )
    if long_sig and short_sig:
        return None
    if long_sig:
        return "long"
    if short_sig:
        return "short"
    return None


def rsi_exit_flag(rsi_value: float, side: str, rsi_exit: float) -> bool:
    """True if mean-reversion exit condition holds on this closed bar."""
    if pd.isna(rsi_value):
        return False
    if side == "long":
        return float(rsi_value) >= rsi_exit
    if side == "short":
        return float(rsi_value) <= rsi_exit
    return False
