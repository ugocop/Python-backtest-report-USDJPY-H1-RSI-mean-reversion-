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


def equity_from_r(
    r_values: pd.Series | list[float],
    start_equity: float,
    risk_percent: float,
) -> pd.Series:
    """Rebuild an equity path from R multiples, starting at start_equity."""
    eq = [float(start_equity)]
    for r in r_values:
        eq.append(eq[-1] * (1.0 + float(r) * risk_percent / 100.0))
    return pd.Series(eq, dtype=float)


def _subset_metrics(trades: pd.DataFrame) -> dict[str, Any]:
    if trades is None or trades.empty:
        sub = trades.iloc[0:0] if trades is not None else pd.DataFrame()
    else:
        sub = trades

    n = int(len(sub))
    wins = int((sub["r_multiple"] > 0).sum()) if n else 0
    losses = int((sub["r_multiple"] <= 0).sum()) if n else 0
    win_rate: float | None = (wins / n) if n else None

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

    return {
        "trades": n,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "average_r": avg_r,
        "net_r": net_r,
        "max_drawdown_pct": 0.0,
        "exit_reasons": exit_reasons,
    }


def compute_metrics(
    trades: pd.DataFrame,
    equity_curve: pd.DataFrame,
    start_equity: float = 10000.0,
    risk_percent: float = 0.5,
) -> dict[str, Any]:
    """Return metrics dict with keys All, IS, OOS.

    Max drawdown for All uses the full engine equity curve. For IS and OOS,
    equity is rebuilt from that slice's own R multiples starting at
    ``start_equity`` so prior-window losses are not counted as later-window DD.
    """
    result: dict[str, Any] = {}
    for label in ("All", "IS", "OOS"):
        if trades is None or trades.empty:
            sub = pd.DataFrame()
        elif label == "All":
            sub = trades
        else:
            sub = trades[trades["sample"] == label].copy()

        m = _subset_metrics(sub)
        if label == "All" and equity_curve is not None and not equity_curve.empty:
            m["max_drawdown_pct"] = _max_drawdown_pct(equity_curve["equity"])
        elif not sub.empty and "r_multiple" in sub.columns:
            eq_series = equity_from_r(
                sub["r_multiple"].tolist(),
                start_equity=start_equity,
                risk_percent=risk_percent,
            )
            m["max_drawdown_pct"] = _max_drawdown_pct(eq_series)
        else:
            m["max_drawdown_pct"] = 0.0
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
