"""Bar-by-bar backtest engine: fills, stops, costs, R-based sizing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .indicators import add_indicators
from .strategy import StrategyParams, entry_signal_at, rsi_exit_flag, warmup_bars


@dataclass
class EngineConfig:
    pip_size: float = 0.01
    spread_pips: float = 0.8
    slippage_pips: float = 0.2
    sl_atr_mult: float = 1.5
    start_equity: float = 10000.0
    risk_percent: float = 0.5
    split_date: pd.Timestamp = field(
        default_factory=lambda: pd.Timestamp("2025-01-01", tz="UTC")
    )
    strategy: StrategyParams = field(default_factory=StrategyParams)


@dataclass
class _PendingEntry:
    side: str
    signal_time: pd.Timestamp
    signal_idx: int
    stop_distance: float


@dataclass
class _OpenPosition:
    trade_id: int
    side: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_idx: int
    entry_price: float  # cost-adjusted fill
    raw_entry_open: float
    sl: float
    initial_risk_price: float


@dataclass
class _PendingExit:
    reason: str


def _cost(cfg: EngineConfig) -> float:
    return (cfg.spread_pips + cfg.slippage_pips) * cfg.pip_size


def _sample_label(entry_time: pd.Timestamp, split_date: pd.Timestamp) -> str:
    et = entry_time
    if et.tzinfo is None:
        et = et.tz_localize("UTC")
    sd = split_date
    if sd.tzinfo is None:
        sd = sd.tz_localize("UTC")
    return "IS" if et < sd else "OOS"


def run_backtest(df: pd.DataFrame, cfg: EngineConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the forward bar loop.

    Returns (trades_df, equity_curve_df).
    equity_curve_df has columns: time, equity, drawdown_pct.
    """
    data = add_indicators(
        df,
        rsi_period=cfg.strategy.rsi_period,
        atr_period=cfg.strategy.atr_period,
    )
    n = len(data)
    if n == 0:
        empty_trades = pd.DataFrame(
            columns=[
                "trade_id",
                "side",
                "signal_time",
                "entry_time",
                "entry_price",
                "sl",
                "exit_time",
                "exit_price",
                "exit_reason",
                "bars_held",
                "r_multiple",
                "equity_after",
                "sample",
            ]
        )
        empty_eq = pd.DataFrame(
            {"time": [], "equity": [], "drawdown_pct": []}
        )
        return empty_trades, empty_eq

    cost = _cost(cfg)
    equity = float(cfg.start_equity)
    peak = equity
    state = "flat"  # flat | pending_entry | open | pending_exit
    pending_entry: _PendingEntry | None = None
    position: _OpenPosition | None = None
    pending_exit: _PendingExit | None = None
    trades: list[dict[str, Any]] = []
    trade_id = 0

    # Equity curve sampled at each bar close (and updated on trade close)
    eq_times: list[pd.Timestamp] = []
    eq_values: list[float] = []
    eq_dd: list[float] = []

    times = data.index
    opens = data["open"].to_numpy(dtype=float)
    highs = data["high"].to_numpy(dtype=float)
    lows = data["low"].to_numpy(dtype=float)
    closes = data["close"].to_numpy(dtype=float)
    rsi = data["rsi"]
    atr = data["atr"]

    def record_equity(ts: pd.Timestamp) -> None:
        nonlocal peak
        peak = max(peak, equity)
        dd = 0.0 if peak <= 0 else (peak - equity) / peak * 100.0
        eq_times.append(ts)
        eq_values.append(equity)
        eq_dd.append(dd)

    def close_trade(
        exit_idx: int,
        exit_price: float,
        reason: str,
    ) -> None:
        nonlocal equity, position, state, pending_exit, trade_id
        assert position is not None
        side = position.side
        if side == "long":
            signed_move = exit_price - position.entry_price
        else:
            signed_move = position.entry_price - exit_price
        r_mult = signed_move / position.initial_risk_price
        equity = equity * (1.0 + r_mult * cfg.risk_percent / 100.0)
        trade_id = position.trade_id
        trades.append(
            {
                "trade_id": trade_id,
                "side": side,
                "signal_time": position.signal_time,
                "entry_time": position.entry_time,
                "entry_price": position.entry_price,
                "sl": position.sl,
                "exit_time": times[exit_idx],
                "exit_price": exit_price,
                "exit_reason": reason,
                "bars_held": exit_idx - position.entry_idx,
                "r_multiple": r_mult,
                "equity_after": equity,
                "sample": _sample_label(position.entry_time, cfg.split_date),
            }
        )
        position = None
        pending_exit = None
        state = "flat"

    for i in range(n):
        # --- Fill pending entry at this bar's open ---
        if state == "pending_entry" and pending_entry is not None:
            # Fill only on the bar after the signal
            if i == pending_entry.signal_idx + 1:
                side = pending_entry.side
                raw_open = float(opens[i])
                if side == "long":
                    fill = raw_open + cost
                    sl = fill - pending_entry.stop_distance
                else:
                    fill = raw_open - cost
                    sl = fill + pending_entry.stop_distance
                initial_risk = abs(fill - sl)
                if initial_risk <= 0:
                    # Degenerate stop; skip trade
                    pending_entry = None
                    state = "flat"
                else:
                    trade_id += 1
                    position = _OpenPosition(
                        trade_id=trade_id,
                        side=side,
                        signal_time=pending_entry.signal_time,
                        entry_time=times[i],
                        entry_idx=i,
                        entry_price=fill,
                        raw_entry_open=raw_open,
                        sl=sl,
                        initial_risk_price=initial_risk,
                    )
                    pending_entry = None
                    state = "open"
            elif i > pending_entry.signal_idx + 1:
                # Missed fill window somehow — clear
                pending_entry = None
                state = "flat"

        # --- Manage open / pending_exit position ---
        if state in ("open", "pending_exit") and position is not None:
            side = position.side
            sl = position.sl
            stopped = False
            stop_exit_price = None

            # Pending RSI exit fills at this open unless the open itself gaps
            # through the stop. Mid-bar stop touches after a clean open do not
            # override the scheduled RSI exit (README / spec simplification).
            if state == "pending_exit" and pending_exit is not None:
                open_px = float(opens[i])
                gap_through = (
                    (side == "long" and open_px <= sl)
                    or (side == "short" and open_px >= sl)
                )
                if gap_through:
                    if side == "long":
                        stop_exit_price = open_px - cost
                    else:
                        stop_exit_price = open_px + cost
                    close_trade(i, stop_exit_price, "sl")
                else:
                    if side == "long":
                        xp = open_px - cost
                    else:
                        xp = open_px + cost
                    close_trade(i, xp, pending_exit.reason)
            else:
                if side == "long":
                    if float(lows[i]) <= sl:
                        if float(opens[i]) <= sl:
                            stop_exit_price = float(opens[i]) - cost
                        else:
                            stop_exit_price = sl - cost
                        stopped = True
                else:  # short
                    if float(highs[i]) >= sl:
                        if float(opens[i]) >= sl:
                            stop_exit_price = float(opens[i]) + cost
                        else:
                            stop_exit_price = sl + cost
                        stopped = True

                if stopped:
                    close_trade(i, stop_exit_price, "sl")  # type: ignore[arg-type]
                elif state == "open":
                    # RSI mean-reversion exit on close → schedule next open
                    if rsi_exit_flag(float(rsi.iloc[i]), side, cfg.strategy.rsi_exit):
                        pending_exit = _PendingExit(reason="rsi_exit")
                        state = "pending_exit"

        # --- New entry signal only when flat (and nothing scheduled) ---
        if state == "flat":
            sig = entry_signal_at(rsi, i, cfg.strategy)
            if sig is not None:
                atr_t = float(atr.iloc[i])
                if not pd.isna(atr_t) and atr_t > 0 and i + 1 < n:
                    pending_entry = _PendingEntry(
                        side=sig,
                        signal_time=times[i],
                        signal_idx=i,
                        stop_distance=atr_t * cfg.sl_atr_mult,
                    )
                    state = "pending_entry"

        record_equity(times[i])

    # End of data: close any open / pending_exit at last close
    if position is not None and state in ("open", "pending_exit"):
        last = n - 1
        side = position.side
        if side == "long":
            xp = float(closes[last]) - cost
        else:
            xp = float(closes[last]) + cost
        close_trade(last, xp, "end_of_data")
        # Update last equity point
        if eq_times:
            peak = max(peak, equity)
            eq_values[-1] = equity
            eq_dd[-1] = 0.0 if peak <= 0 else (peak - equity) / peak * 100.0

    # Pending entry at end of data with no next bar: abandon
    pending_entry = None

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        for col in ("signal_time", "entry_time", "exit_time"):
            trades_df[col] = pd.to_datetime(trades_df[col], utc=True)

    equity_df = pd.DataFrame(
        {"time": eq_times, "equity": eq_values, "drawdown_pct": eq_dd}
    )
    return trades_df, equity_df
