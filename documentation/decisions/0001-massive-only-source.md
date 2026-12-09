# 0001 — Massive is the only data source

- **Status:** Accepted; the distribution consequence (private dashboard, no redistribution) is superseded by [0008](0008-paid-dashboard-server-side-paywall.md)
- **Date:** 2026-11 (recorded 2026-11-14)

## Context
Free data (yfinance) has no delisted tickers, has revisions, and gives no reliable intraday information for barrier tests. A one-month Massive research study (`research/massive/`) showed what paid point-in-time data changes. Keeping two sources would mean two slightly different feature sets.

## Decision
Use Massive (Stocks Developer plan, $79/month) for **all** live prices, dividends, splits and news (`etl_common/massive.py`). yfinance stays only in research baselines. `quant.data_source: massive` is part of the config hash, so changing the source is a trial.

## Consequences
- One consistent source for labels, the paper ledger and news.
- The individual license forbids redistribution, so the repo is private, the dashboard sits behind Cloudflare Access, and Massive-derived reports stay in `/reports/` (gitignored).
- A recurring cost, and a single point of failure (mitigated by in-process retries, 3 workflow attempts and a backup cron).
