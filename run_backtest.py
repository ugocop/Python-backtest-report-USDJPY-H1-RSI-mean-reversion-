#!/usr/bin/env python3
"""CLI entry point: python run_backtest.py --config config.yaml"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from src.data import load_ohlc
from src.engine import EngineConfig, run_backtest
from src.metrics import compute_metrics, metrics_to_jsonable
from src.report import DISCLAIMER, build_html_report, save_drawdown_chart, save_equity_chart
from src.strategy import StrategyParams

ROOT = Path(__file__).resolve().parent


def _validate_config(cfg: dict) -> None:
    errors: list[str] = []
    for key in ("rsi_period", "atr_period"):
        if int(cfg.get(key, 0)) <= 0:
            errors.append(f"{key} must be > 0")
    os_ = float(cfg["rsi_oversold"])
    ex = float(cfg["rsi_exit"])
    ob = float(cfg["rsi_overbought"])
    if not (0 < os_ < ex < ob < 100):
        errors.append(
            "require 0 < rsi_oversold < rsi_exit < rsi_overbought < 100 "
            f"(got {os_}, {ex}, {ob})"
        )
    if float(cfg["sl_atr_mult"]) <= 0:
        errors.append("sl_atr_mult must be > 0")
    for key in ("spread_pips", "slippage_pips"):
        if float(cfg.get(key, -1)) < 0:
            errors.append(f"{key} must be >= 0")
    risk = float(cfg["risk_percent"])
    if not (0 < risk <= 5):
        errors.append("risk_percent must be in (0, 5]")
    if float(cfg["start_equity"]) <= 0:
        errors.append("start_equity must be > 0")
    if float(cfg["pip_size"]) <= 0:
        errors.append("pip_size must be > 0")
    if errors:
        msg = "Invalid config:\n  - " + "\n  - ".join(errors)
        raise SystemExit(msg)


def _load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise SystemExit(f"Config must be a mapping: {path}")
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Python RSI Mean-Reversion Backtest (USDJPY H1)"
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Override split_date (YYYY-MM-DD)",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1

    cfg = _load_config(config_path)
    if args.split:
        cfg["split_date"] = args.split
    _validate_config(cfg)

    data_path = Path(cfg["data_path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    output_dir = Path(cfg.get("output_dir", "outputs"))
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {data_path} ...")
    try:
        df = load_ohlc(data_path)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    split = pd.Timestamp(str(cfg["split_date"]), tz="UTC")
    strategy = StrategyParams(
        rsi_oversold=float(cfg["rsi_oversold"]),
        rsi_overbought=float(cfg["rsi_overbought"]),
        rsi_exit=float(cfg["rsi_exit"]),
        rsi_period=int(cfg["rsi_period"]),
        atr_period=int(cfg["atr_period"]),
        allow_long=bool(cfg.get("allow_long", True)),
        allow_short=bool(cfg.get("allow_short", True)),
    )
    engine_cfg = EngineConfig(
        pip_size=float(cfg["pip_size"]),
        spread_pips=float(cfg["spread_pips"]),
        slippage_pips=float(cfg["slippage_pips"]),
        sl_atr_mult=float(cfg["sl_atr_mult"]),
        start_equity=float(cfg["start_equity"]),
        risk_percent=float(cfg["risk_percent"]),
        split_date=split,
        strategy=strategy,
    )

    print("Running backtest ...")
    trades, equity = run_backtest(df, engine_cfg)
    metrics = compute_metrics(
        trades,
        equity,
        start_equity=engine_cfg.start_equity,
        risk_percent=engine_cfg.risk_percent,
    )

    trades_path = output_dir / "trades.csv"
    summary_path = output_dir / "summary.json"
    equity_png = output_dir / "equity.png"
    drawdown_png = output_dir / "drawdown.png"
    report_path = output_dir / "report.html"

    if trades.empty:
        trades.to_csv(trades_path, index=False)
    else:
        out_trades = trades.copy()
        for col in ("signal_time", "entry_time", "exit_time"):
            out_trades[col] = pd.to_datetime(out_trades[col], utc=True).dt.strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        out_trades.to_csv(trades_path, index=False)

    summary = {
        "symbol": cfg.get("symbol"),
        "timeframe": cfg.get("timeframe"),
        "split_date": str(cfg["split_date"]),
        "metrics": metrics_to_jsonable(metrics),
        "disclaimer": DISCLAIMER,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_equity_chart(equity, split, equity_png)
    save_drawdown_chart(equity, split, drawdown_png)

    data_start = str(df.index[0])
    data_end = str(df.index[-1])
    flat_config = {k: cfg[k] for k in sorted(cfg.keys())}

    commentary = ""
    commentary_file = ROOT / "docs" / "commentary.md"
    if commentary_file.exists():
        commentary = commentary_file.read_text(encoding="utf-8")

    build_html_report(
        config=flat_config,
        metrics=metrics,
        trades=trades,
        equity_png=equity_png,
        drawdown_png=drawdown_png,
        data_range=(data_start, data_end),
        bar_count=len(df),
        source_path=ROOT / "data" / "SOURCE.md",
        commentary=commentary,
        output_path=report_path,
    )

    n = len(trades)
    print(f"Trades: {n}")
    if n:
        print(
            f"Net R All={metrics['All']['net_r']:.3f} | "
            f"IS={metrics['IS']['net_r']:.3f} | "
            f"OOS={metrics['OOS']['net_r']:.3f}"
        )
    print(f"Wrote {trades_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {equity_png}")
    print(f"Wrote {drawdown_png}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
