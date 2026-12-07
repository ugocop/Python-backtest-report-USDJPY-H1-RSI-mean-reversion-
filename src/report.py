"""Charts and self-contained HTML report."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DISCLAIMER = (
    "This is a coding showcase of a Python backtest and report. "
    "It does not guarantee profit, maximum drawdown, or success in any "
    "funded-account evaluation. Past backtest results are not live results."
)


def _split_ts(split_date: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(split_date)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts


def save_equity_chart(
    equity_curve: pd.DataFrame,
    split_date: pd.Timestamp,
    path: Path,
) -> Path:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    times = pd.to_datetime(equity_curve["time"], utc=True)
    ax.plot(times, equity_curve["equity"], color="#1f4e79", linewidth=1.2, label="Equity")
    split = _split_ts(split_date)
    ax.axvline(split, color="#c0392b", linestyle="--", linewidth=1.0, label="IS | OOS")
    ax.set_title("Equity curve (account units)")
    ax.set_ylabel("Equity")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_drawdown_chart(
    equity_curve: pd.DataFrame,
    split_date: pd.Timestamp,
    path: Path,
) -> Path:
    path = Path(path)
    fig, ax = plt.subplots(figsize=(10, 4.0))
    times = pd.to_datetime(equity_curve["time"], utc=True)
    ax.fill_between(times, equity_curve["drawdown_pct"], color="#a93226", alpha=0.55)
    ax.plot(times, equity_curve["drawdown_pct"], color="#7b241c", linewidth=0.8)
    split = _split_ts(split_date)
    ax.axvline(split, color="#1f4e79", linestyle="--", linewidth=1.0, label="IS | OOS")
    ax.set_title("Drawdown %")
    ax.set_ylabel("Drawdown %")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _img_to_data_uri(path: Path) -> str:
    data = Path(path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fmt_pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.2f}%"


def _fmt_num(x: float | None, digits: int = 3) -> str:
    if x is None:
        return "—"
    if isinstance(x, float) and (x != x):  # NaN
        return "—"
    return f"{x:.{digits}f}"


def _fmt_pf(x: float | None) -> str:
    if x is None:
        return "—"
    if x == float("inf"):
        return "∞"
    return f"{x:.3f}"


def _read_source_line(source_path: Path) -> str:
    if not source_path.exists():
        return "Source: see data/SOURCE.md"
    lines = source_path.read_text(encoding="utf-8").strip().splitlines()
    # Prefer a short summary from the first bullets
    bits = []
    for line in lines:
        if line.startswith("- **"):
            bits.append(line.lstrip("- ").replace("**", "").strip())
        if len(bits) >= 4:
            break
    return " | ".join(bits) if bits else "See data/SOURCE.md"


def build_html_report(
    *,
    config: dict[str, Any],
    metrics: dict[str, Any],
    trades: pd.DataFrame,
    equity_png: Path,
    drawdown_png: Path,
    data_range: tuple[str, str],
    bar_count: int,
    source_path: Path,
    commentary: str,
    output_path: Path,
) -> Path:
    """Write a self-contained HTML report."""
    equity_uri = _img_to_data_uri(equity_png)
    dd_uri = _img_to_data_uri(drawdown_png)
    source_line = _read_source_line(source_path)

    settings_rows = "\n".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in config.items()
    )

    def metric_row(name: str, key: str, fmt) -> str:
        cells = []
        for sample in ("All", "IS", "OOS"):
            cells.append(f"<td>{fmt(metrics[sample].get(key))}</td>")
        return f"<tr><td>{name}</td>{''.join(cells)}</tr>"

    def reason_row(reason: str) -> str:
        cells = []
        for sample in ("All", "IS", "OOS"):
            er = metrics[sample].get("exit_reasons", {})
            cells.append(f"<td>{er.get(reason, 0)}</td>")
        return f"<tr><td>Exit: {reason}</td>{''.join(cells)}</tr>"

    metrics_body = "\n".join(
        [
            metric_row("Trades", "trades", lambda x: str(int(x or 0))),
            metric_row("Wins", "wins", lambda x: str(int(x or 0))),
            metric_row("Losses", "losses", lambda x: str(int(x or 0))),
            metric_row("Win rate", "win_rate", _fmt_pct),
            metric_row("Profit factor", "profit_factor", _fmt_pf),
            metric_row("Average R", "average_r", lambda x: _fmt_num(x, 3)),
            metric_row("Net R", "net_r", lambda x: _fmt_num(x, 3)),
            metric_row("Max drawdown %", "max_drawdown_pct", lambda x: _fmt_num(x, 2)),
            reason_row("sl"),
            reason_row("rsi_exit"),
            reason_row("end_of_data"),
        ]
    )

    last20 = trades.tail(20) if trades is not None and not trades.empty else pd.DataFrame()
    if last20.empty:
        trades_html = "<p>No trades.</p>"
    else:
        show = last20.copy()
        for col in ("signal_time", "entry_time", "exit_time"):
            if col in show.columns:
                show[col] = pd.to_datetime(show[col], utc=True).dt.strftime(
                    "%Y-%m-%d %H:%M"
                )
        for col in ("entry_price", "sl", "exit_price", "r_multiple", "equity_after"):
            if col in show.columns:
                show[col] = show[col].map(lambda x: f"{float(x):.5f}")
        trades_html = show.to_html(index=False, classes="trades")

    commentary_html = commentary.strip() if commentary.strip() else (
        "<em>Commentary placeholder — review All / IS / OOS numbers and write "
        "3–6 honest lines here (especially if OOS is worse).</em>"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Python RSI Mean-Reversion Backtest (USDJPY H1)</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; margin: 2rem; color: #1a1a1a;
         background: #f7f5f0; line-height: 1.45; }}
  h1 {{ font-size: 1.6rem; margin-bottom: 0.4rem; }}
  h2 {{ font-size: 1.15rem; margin-top: 1.6rem; border-bottom: 1px solid #ccc; padding-bottom: 0.2rem; }}
  .box {{ background: #fff; border: 1px solid #d0cbc2; padding: 0.9rem 1.1rem; margin: 0.8rem 0; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; font-size: 0.92rem; }}
  th, td {{ border: 1px solid #d0cbc2; padding: 0.35rem 0.55rem; text-align: left; }}
  th {{ background: #e8e2d6; }}
  img.chart {{ max-width: 100%; height: auto; border: 1px solid #d0cbc2; background: #fff; }}
  footer {{ margin-top: 2rem; font-size: 0.85rem; color: #444; border-top: 1px solid #ccc; padding-top: 0.8rem; }}
  .muted {{ color: #555; font-size: 0.9rem; }}
</style>
</head>
<body>
<h1>Python RSI Mean-Reversion Backtest (USDJPY H1)</h1>
<p class="muted">Offline coding showcase — not a live bot and not a profit claim.</p>

<div class="box">
<h2>Settings</h2>
<table>
<tr><th>Key</th><th>Value</th></tr>
{settings_rows}
<tr><td>data_source</td><td>{source_line}</td></tr>
<tr><td>date_range</td><td>{data_range[0]} → {data_range[1]}</td></tr>
<tr><td>bar_count</td><td>{bar_count}</td></tr>
</table>
</div>

<div class="box">
<h2>Assumptions</h2>
<ul>
<li>Closed-bar signals only (RSI cross evaluated on the bar that just closed).</li>
<li>Fills at the next bar's open — never at the signal close.</li>
<li>Spread + slippage charged on both entry and exit.</li>
<li>One position at a time; fixed ATR stop from the signal bar; no trailing.</li>
<li>Mean-reversion exit when RSI reaches 50, filled at the next open.</li>
<li>Intrabar simplification: if a scheduled RSI exit's next open is not through the stop,
    the exit fills at that open even if the bar later touches the stop.</li>
<li>One parameter set for IS and OOS — no optimisation or grid search.</li>
</ul>
</div>

<h2>Metrics (All / IS / OOS)</h2>
<table>
<tr><th>Metric</th><th>All</th><th>IS</th><th>OOS</th></tr>
{metrics_body}
</table>

<h2>Equity</h2>
<img class="chart" alt="Equity curve" src="{equity_uri}"/>

<h2>Drawdown</h2>
<img class="chart" alt="Drawdown chart" src="{dd_uri}"/>

<h2>Last 20 trades</h2>
{trades_html}

<h2>Commentary</h2>
<div class="box">{commentary_html}</div>

<footer>{DISCLAIMER}</footer>
</body>
</html>
"""
    output_path = Path(output_path)
    output_path.write_text(html, encoding="utf-8")
    return output_path
