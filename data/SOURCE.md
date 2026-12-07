# Data source

- **Instrument:** USDJPY
- **Timeframe:** H1 (resampled from M5 mid OHLC)
- **Broker / feed:** Oanda practice API historical candles (local archive)
- **Timezone:** UTC (bar open time)
- **Export / assemble date:** 2026-12-07
- **Window used:** 2023-01-01 through 2026-10-16 (latest available bar in the local archive)
- **Columns:** `time,open,high,low,close,tick_volume`
- **Notes:** Mid prices = average of bid and ask OHLC. Volume is the sum of M5 candle volumes inside each hour. Weekend / holiday gaps are left as gaps (not filled).
