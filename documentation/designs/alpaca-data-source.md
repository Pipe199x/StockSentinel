# Alpaca data source

*   **Author:** Pipe199x
*   **Status:** Approved (no multi-agent review: the owner asked to ship before Massive lapsed on 2026-12-12)
*   **Date:** 2026-12-10

## What changes
| Data | Before | After | Code |
|---|---|---|---|
| Daily bars | Massive `/v2/aggs`, per ticker | Alpaca `/v2/stocks/bars`: one multi-symbol request, `adjustment=split`, `feed=sip`, ending 16 minutes before now (the free plan withholds the last 15) | `stocks_etl.load_prices`, `alpaca_frame` |
| Dividends, splits | Massive reference endpoints | Alpaca `/v1/corporate-actions`: one batched pull per run, mapped to the shapes `fetch_dividends` already read | `etl_common/corporate_actions.refresh_dividends` |
| News | Massive `/v2/reference/news` | Alpaca `/v1beta1/news`, mapped to the same RAW rows (`alpaca_rows`). Ids are prefixed `alpaca-`; GOOG tags map to GOOGL | `news_etl/news_client.py` |
| Secrets | `MASSIVE_API_KEY` | `ALPACA_KEY_ID`, `ALPACA_SECRET` | the stocks and news workflows, `update-news` action |

The source is chosen by `quant.data_source`, so the switch is a logged trial (decision 0010). The Massive path stays in the code for research and for the tests that cover it.

## Evidence
- **Stage 0:** `research/alpaca/README.md`.
- **News overlap and local before/after:** decision 0010.
- **Tests:** `tests/test_alpaca.py` covers schemas, session dates, the withheld window, split-adjusted dividends, news rows and the GOOG alias. The hash pins are in `tests/test_config_hash.py` and `tests/test_packages.py`.
