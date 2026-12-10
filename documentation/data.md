# Data

## Sources

| Source | Used for | Code |
|---|---|---|
| Alpaca market data, free plan (since 2026-12-10, decision 0010) | Daily split-adjusted SIP bars (`/v2/stocks/bars`), cash dividends and splits (`/v1/corporate-actions`, which can lag a few weeks), news (`/v1beta1/news`, from 2026-04-29) | `etl_common/alpaca.py`, `news_etl/news_client.py` |
| Massive (formerly Polygon.io), until 2026-12-09 | The stored history: news in `history/news_sentiment.csv` up to 2026-12-09, and `research/massive` data. No live calls | `etl_common/massive.py` (research only) |
| FRED series DTB3 (3-month T-bill, public CSV) | Risk-free rate for excess-return Sharpe | `etl_common/risk_free.py` |
| Hugging Face `ProsusAI/finbert` | News sentiment model (not data) | `news_etl/finbert_sentiment.py` |
| yfinance | Research baselines only, never live | `research/yf_prices.py` |

The Alpaca keys are read from `ALPACA_KEY_ID` / `ALPACA_SECRET` (Actions secrets, or the local `.env`). They are sent only as request headers, never in a URL or a log line. See [decisions/0010](decisions/0010-alpaca-data-source.md), which supersedes [0001](decisions/0001-massive-only-source.md).

## License: read this first

The owner states that commercial use of the Massive-derived data is cleared (decision [0008](decisions/0008-paid-dashboard-server-side-paywall.md); the license terms are not recorded here). So:
- the repo stays **private**;
- the dashboard is public and sold through Gumroad: today's picks live in `docs/data/premium/` and `docs/data/history/`, which only the paywall function serves (`functions/data/_middleware.ts`); the public `signals_latest.json` and `paper_summary.json` are redacted (`stocks_etl/publish_json.py`);
- research reports built from Massive data go to `/reports/` (gitignored), and only aggregates are published.

## Integrity rules

- **Complete sessions only** (`etl_common/sessions.py`): a daily bar counts only once its session closed 30 minutes ago. Half days come from the exchange calendar. See [decisions/0004](decisions/0004-complete-sessions-only.md).
- **Quality gate** (`etl_common/validation.py`): fatal problems stop the run; anomalies are flagged in `validation_report.json → data_quality`.
- **Dividends** (`etl_common/corporate_actions.py`): converted to the split-adjusted scale; ex-date in (entry, exit] counts. A split during an open position rescales the ledger's stored prices (`paper.rebase_for_splits`).
- **Freshness** (`validation_report.json → data_freshness`): whether the news reached the signal day's 20:00 UTC cutoff before the features were built.
- **Strict JSON**: `python -m etl_common.check_json docs/data` rejects NaN and Infinity.

## Published files (`docs/data/`)

| File | Producer | Content |
|---|---|---|
| `manifest.json` | all jobs (`etl_common/manifest.py`) | Last update, `as_of`, config hash and DSR per pipeline (`stocks`, `paper`, `news`, `deep`). The freshness guard reads it. |
| `universe.json` | stocks | Tickers by sector, plus the benchmark. Single source: `stocks_etl/config.yaml → universe` |
| `prices_latest.json` | stocks | Last `price_window_days` (60) of prices per ticker |
| `signals_latest.json` | stocks | Per ticker: regime, strategy, side, P(success), Kelly size, barriers, VaR/ES, thesis, `admission`, `data_stale`. Premium copy only: `booked`, `held_since`, `held_side` (repeat labels, `paper.booking_status`) |
| `validation_report.json` | stocks | Out-of-sample stats, CPCV paths, DSR, trials, stability, stress windows, calendar metrics, red flags, `limitations`, `data_quality`, `environment` |
| `risk_report.json` | stocks (advisor layer) | Regime durations and switch odds, GARCH diagnostics, post-shock window, strategy Monte Carlo, live book ES |
| `paper_summary.json` | stocks | Ledger counts, returns, Gate 0, Gate 1, open-trade re-scoring |
| `news_latest.json` | news | Recent articles with FinBERT sentiment (dashboard feed) |
| `deep_report.json` | deep (weekly) | LSTM and fusion vs XGBoost, promotion status |
| `broker_summary.json` | stocks (`stocks_etl/broker.py`, when `report.broker.enabled`) | Alpaca paper account mirroring the ledger: equity, return, curve, position count. Premium copy adds positions and orders (decision 0011) |
| `commitments.json` | stocks (`stocks_etl/commitments.py`, when `report.commitments.enabled`) | Public append-only commit-reveal log: one SHA-256 per signal date, revealed after `reveal_after` (decision 0009). Never edit by hand |

`history/`:

| File | Content | Edit by hand? |
|---|---|---|
| `prices_history.csv` | Full price history (also the input to offline runs and research) | No |
| `signals_history.csv` | Every published signal, appended daily | No |
| `paper_trades.csv` | **The paper ledger**, source of truth for Gate 0 | **Never** |
| `trials_log.csv` | One row per configuration ever evaluated; feeds the Deflated Sharpe | **Never** |
| `news_sentiment.csv` | Model input: scored articles, built the same way as the backfill | No |
| `news_history.ndjson` | Dashboard news archive | No |
| `dividends.csv` | Split-adjusted cash dividends | No |
| `risk_free.csv` | DTB3 series (weekly refresh) | No |
| `predictions_history.csv` | Legacy, read-only | No |
| `broker_equity.csv`, `broker_fills.csv` | Alpaca paper account: daily equity and the last 45 days of fills (decision 0011) | No |
| `commit_salts.csv` | Committed text and salt per signal date (decision 0009); written before `commitments.json` | **Never** |

`risk_report.json`, `history/dividends.csv` and `history/risk_free.csv` come from the work on `feat/advisor-engine`. They appear in `docs/data` after that branch merges and CI runs.

Local outputs (`data/`, gitignored): combined price CSV, signals CSV, `heartbeat.txt`, raw news.
