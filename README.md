# Python RSI Mean-Reversion Backtest (USDJPY H1)

## What this is

A small, readable Python backtester and HTML report for a USDJPY H1 RSI mean-reversion rule: closed-bar signals, next-bar-open fills, spread and slippage on every fill, a trade log, equity and drawdown charts, and a fixed in-sample / out-of-sample split. It is a coding showcase for a Python backtest-and-report offer — offline only, not a live bot, and not a profit claim.

## Features

- From-scratch Python package with one CLI command, a YAML config, and pytest coverage
- HTML report with settings, assumptions, All / IS / OOS metrics, embedded charts, and a trade log CSV
- Honest testing: costs on entry and exit, next-open fills, fixed IS/OOS split, no parameter search
- Clean data handling: column checks, sort, duplicate drop, weekday gap logging (gaps are not filled)
- Offline only — no broker, exchange API, or order routing
- Distinct demo: USDJPY H1 RSI mean reversion (not gold, not Donchian, not structure-break)

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Ensure data/USDJPY_H1.csv is present (see data/SOURCE.md)
python run_backtest.py --config config.yaml
# Optional: override the IS/OOS split
# python run_backtest.py --config config.yaml --split 2025-01-01
```

Open `outputs/report.html` in a browser (self-contained, works offline). Outputs also include `trades.csv`, `summary.json`, `equity.png`, and `drawdown.png`.

```bash
pytest -q
```

## Strategy rules

- **Indicators:** Wilder RSI(14) and Wilder ATR(14) on the full series; signals only after warm-up `max(rsi_period, atr_period) + 1`.
- **Long entry (closed bar `t`):** RSI crosses back above 30 (`RSI[t-1] <= 30` and `RSI[t] > 30`).
- **Short entry:** RSI crosses back below 70. If long and short both fire on the same bar, take neither. One position at a time.
- **Fill:** always at the **open of bar `t+1`**, never at the signal close. Entry cost = `(spread_pips + slippage_pips) * pip_size` against the trade.
- **Stop:** fixed at entry, distance `ATR[t] * sl_atr_mult` (default 1.5) from the signal bar. Checked intrabar before the RSI exit. A gap through the stop exits at that bar’s open.
- **Mean-reversion exit:** long if RSI closes `>= 50`, short if RSI closes `<= 50` — exit scheduled for the **next open**, with exit costs.
- **End of data:** any open trade closes at the last close (`end_of_data`).
- **Sizing:** results in **R** and percent of equity. Risk `risk_percent` (default 0.5%) of current equity to the initial stop. `equity *= (1 + R * risk_percent / 100)` on each closed trade.

## Assumptions and limitations

- Next-bar-open fills only; no limit orders or partial fills
- Fixed spread and slippage in pips on every entry and exit (no session-variable spread)
- Intrabar simplification: if a scheduled RSI exit’s next open is **not** through the stop, the exit fills at that open even if the same bar later touches the stop
- R-based sizing in account units — no broker lots, no JPY conversion, no swap / financing
- One parameter set for IS and OOS — **no optimisation, no grid search**
- Gaps longer than 3 hours on weekdays are logged and left unfilled

## In-sample vs out-of-sample

Default split: entry time before **2025-01-01 00:00 UTC** → IS; otherwise OOS. Same parameters in both windows.

| Sample | Trades | Win rate | Profit factor | Net R | Max DD % |
| ------ | -----: | -------: | ------------: | ----: | -------: |
| All    | 636    | 42.0%    | 0.87          | −48.9 | 30.0     |
| IS     | 348    | 42.0%    | 0.80          | −40.0 | 22.7     |
| OOS    | 288    | 42.0%    | 0.95          | −8.9  | 13.6     |

Both windows lose after costs. OOS is **less negative** on average R and profit factor than IS, and its standalone max drawdown (rebuilt from OOS R only, starting at 10,000) is about 13.6% — still unprofitable, but not as deep as the full-path trough. With no tuning after seeing OOS, this rule set does not clear friction on USDJPY H1 in this sample — the report is meant to show that clearly. Final equity on this run is 7,741.55 account units.

![Report top: settings and assumptions](docs/screenshots/01_report_top.png)

![All / IS / OOS metrics](docs/screenshots/02_metrics_table.png)

## Disclaimer

This is a coding showcase of a Python backtest and report. It does not guarantee profit, maximum drawdown, or success in any funded-account evaluation. Past backtest results are not live results.

## License / reuse

Source in this repository is for Ugo’s portfolio and client conversations. It is not a licence to republish it as a market product without his say-so.
