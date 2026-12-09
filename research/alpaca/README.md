# Alpaca Stage 0: can Alpaca's free plan replace Massive?

Offline comparison before any design for the data switch (a trial). Nothing here is published or used by the pipeline.

```bash
python -m research.alpaca.stage0 --history <folder with prices_history.csv, dividends.csv, news_sentiment.csv, paper_trades.csv>
```

Use copies of the published `docs/data/history/` files. Outputs go to `research/alpaca/out/` (gitignored). Keys: `ALPACA_KEY_ID` / `ALPACA_SECRET` (environment or `.env`).

## Results (run 2026-12-09, against `main` history up to 2026-12-08)

| Check | Result |
|---|---|
| Daily bars, 25 tickers, 2016-12-16..2026-12-08 | 62,675 ticker-days; the same dates on both sides. Median close difference 0 bp. Closes differ by more than 10 bp on 0.18% of days, mostly in March 2020 and on 2026-12-07/08 (see below). Opens differ by more than 10 bp on 0.9% of days, almost all in 2016-2021 and none in 2024-2025. Alpaca volume is about 4% higher (median ratio 1.041). |
| Cash dividends since 2016-12 | 931 of 945 Massive dividends match on ticker and ex-date, with identical amounts. Alpaca is missing 15 recent ones (ex-dates 2026-11-18..12-07): its corporate-actions feed lags. One dividend (QQQ 2023-12-27) exists only in Alpaca. |
| Splits | All 7 splits since 2016 present (AAPL, NEE, NVDA ×2, AMZN, GOOGL, WMT). |
| News | **The free plan only has news from 2026-04-29 on**, from one source (`fiscal.ai`, not Benzinga). Recent volume is similar (AAPL: 57/71/71 vs Massive 42/55/73 for Sep-Nov 2026), but there is no history to train the news features (`news_sent_5d`, `news_count_5d` need years). |
| Paper ledger re-walked on Alpaca bars | 0 of 8 rows change. |
| Bar finality time | Not measured yet: needs repeated samples after the close over several days. |

## Findings

1. **A live data bug, found by this comparison.** The 2026-12-07/08 differences were in the published Massive history, not in Alpaca. Massive changed its daily-bar timestamp to 02:00 UTC on 2026-12-07, and the pipeline dated each new bar one session early. Fixed in `fix/massive-bar-dates` (see `INTERNAL.md`, 2026-12-09).
2. **Prices: Alpaca can replace Massive.** The old open differences (2016-2021) need a closer look before the switch: they are a known difference in how vendors define the daily open.
3. **Dividends: usable, but they arrive late.** A dividend can miss the run on its ex-date, which would shift trade returns until it appears. The switch design needs a rule for this (for example, re-checking the last 30 days on every run, which the ledger re-walk already supports).
4. **News: Alpaca cannot replace Massive.** The live strategy uses news features. Dropping Massive therefore means one of:
   - dropping the news features (a trial, `extra_features: []`; the trials log shows V4 without news at a similar SR/trade);
   - keeping Massive for news only;
   - finding another news source with history.

   This is the owner's decision.
