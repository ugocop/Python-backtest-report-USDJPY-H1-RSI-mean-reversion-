"""Trade metrics for All / IS / OOS samples."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _max_drawdown_pct(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    dd = (peak - equity) / peak.replace(0, np.nan) * 100.0
    return float(dd.max()) if len(dd) else 0.0


def _subset_metrics(
    trades: pd.DataFrame,
    equity_curve: pd.DataFrame | None,
    label: str,
) -> dict[str, Any]:
    if trades is None or trades.empty:
        sub = trades.iloc[0:0] if trades is not None else pd.DataFrame()
    else:
        sub = trades if label == "All" else trades[trades["sample"] == label]

    n = int(len(sub))
    wins = int((sub["r_multiple"] > 0).sum()) if n else 0
    losses = int((sub["r_multiple"] <= 0).sum()) if n else 0
    win_rate: float | None
    win_rate = (wins / n) if n else None

    pos_r = float(sub.loc[sub["r_multiple"] > 0, "r_multiple"].sum()) if n else 0.0
    neg_r = float(sub.loc[sub["r_multiple"] < 0, "r_multiple"].sum()) if n else 0.0
    if neg_r < 0:
        profit_factor: float | None = pos_r / abs(neg_r)
    elif pos_r > 0:
        profit_factor = float("inf")
    else:
        profit_factor = None

    avg_r = float(sub["r_multiple"].mean()) if n else 0.0
    net_r = float(sub["r_multiple"].sum()) if n else 0.0

    exit_reasons = {"sl": 0, "rsi_exit": 0, "end_of_data": 0}
    if n and "exit_reason" in sub.columns:
        counts = sub["exit_reason"].value_counts().to_dict()
        for k in exit_reasons:
            exit_reasons[k] = int(counts.get(k, 0))

    # Max DD: for All use full equity curve; for IS/OOS rebuild from trade equity path
    if label == "All" and equity_curve is not None and not equity_curve.empty:
        max_dd = _max_drawdown_pct(equity_curve["equity"])
    elif n and "equity_after" in sub.columns:
        # Reconstruct a stepwise equity series from closed trades in order
        eq = sub["equity_after"].astype(float)
        # Prepend start if we can infer it
        max_dd = _max_drawdown_pct(eq)
    else:
        max_dd = 0.0

    return {
        "trades": n,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "average_r": avg_r,
        "net_r": net_r,
        "max_drawdown_pct": max_dd,
        "exit_reasons": exit_reasons,
    }


def compute_metrics(
    trades: pd.DataFrame,
    equity_curve: pd.DataFrame,
    start_equity: float = 10000.0,
) -> dict[str, Any]:
    """Return metrics dict with keys All, IS, OOS."""
    # For IS/OOS drawdown, build equity path from start through those trades only
    result: dict[str, Any] = {}
    for label in ("All", "IS", "OOS"):
        if label == "All":
            result[label] = _subset_metrics(trades, equity_curve, label)
        else:
            if trades is None or trades.empty:
                sub = pd.DataFrame()
            else:
                sub = trades[trades["sample"] == label].copy()
            if sub.empty:
                result[label] = _subset_metrics(sub, None, "All")
            else:
                # Build equity series: start_equity then each trade's equity_after
                # Recalculate equity path for this sample only (independent path)
                eq_vals = [start_equity]
                # Use r_multiple sequence for this sample from the shared equity would
                # mix samples; rebuild from R and risk — but risk compounds on full
                # equity. Spec: max DD % of the equity curve. For IS/OOS use the
                # subset of the full equity curve between first and last trade in sample,
                # or reconstruct from equity_after values with start.
                eq_series = pd.Series(
                    [start_equity] + sub["equity_after"].astype(float).tolist()
                )
                m = _subset_metrics(sub, None, "All")
                m["max_drawdown_pct"] = _max_drawdown_pct(eq_series)
                result[label] = m
    return result


def metrics_to_jsonable(metrics: dict[str, Any]) -> dict[str, Any]:
    """Convert metrics to JSON-serializable form (inf -> null)."""

    def conv(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: conv(x) for k, x in v.items()}
        if v is None:
            return None
        if isinstance(v, float):
            if np.isinf(v):
                return None
            if np.isnan(v):
                return None
            return v
        return v

    return conv(metrics)
