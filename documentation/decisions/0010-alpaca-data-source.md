# 0010 — Alpaca is the live data source; Massive is research only

- **Status:** Accepted
- **Date:** 2026-12-10
- **Supersedes:** [0001](0001-massive-only-source.md)

## Context
The owner cancelled Massive Stocks Developer ($79/month; it lapses on 2026-12-12 to a free plan with 2 years of history and 5 calls/minute) and asked for no Massive dependency. Stage 0 (`research/alpaca/README.md`) compared Alpaca's free plan with the Massive history:
- **Prices:** same dates, median close difference 0, and 0 of 8 ledger rows change.
- **Dividends:** match, but can lag a few weeks.
- **News:** only from 2026-04-29.

Design note: [alpaca-data-source](../designs/alpaca-data-source.md).

## Decision
- **Prices, dividends/splits and news come from Alpaca** (`etl_common/alpaca.py`), from 2026-12-10, with `quant.data_source: alpaca`.
- **This is a forced trial:** config hash `c3f2b4fc9bfd` → `96cc134804aa`, and the C1-C3 package pins move with it. Pre-declared guard: out-of-sample EV/trade > 0. There is no no-go action, because the old source ends on 2026-12-12; whatever the result, the switch ships and the site keeps saying the edge is unproven.
- **The model's news features stay on (owner's choice).** Training uses the stored Massive news history up to 2026-12-09; live rows come from Alpaca, with ids prefixed `alpaca-` and GOOG tags mapped to GOOGL.
- **Massive stays research only:** `etl_common/massive.py` and `research/massive/` keep the data already downloaded and make no live calls.

## Consequences
- The data cost drops to $0.
- **News skew (owner accepted it).** On the overlap (2026-04-29..12-09), Alpaca's per-ticker article counts differ strongly from Massive's: GS 2 → 933, JPM 8 → 696, NVDA 1,796 → 714, and weekly correlation is 0.27. The live news features therefore see inputs unlike training, which can distort picks in some tickers. Revisit as its own trial once about 2 years of Alpaca news exist.
- **Late dividends.** A dividend that appears late on Alpaca is credited on later runs, and the ledger re-walk reports any revised trade.
- **Offline local comparison (Windows, same `--now`):**
  - old config on Massive: 521 trades, EV/trade 0.30%, DSR 0.40;
  - new config on Alpaca: 530 trades, EV/trade 0.20%, DSR 0.31 (one more trial counted).

  CI numbers are the record.
