# News and sentiment

Code: `news_etl/`, `etl_common/news_features.py`, `.github/actions/update-news/action.yml`. Config: `news_etl/config.yaml`.

## Flow

1. **Fetch**: `python -m news_etl.news_client --out data/news_raw.ndjson --tickers-from docs/data/universe.json --days 2` pulls the last days of Alpaca news (`--source massive` remains for research) for the stocks in `universe.json`.
2. **Merge, score and publish**: `python -m news_etl.news_etl --config news_etl/config.yaml` merges the history, scores new articles with FinBERT (`news_etl/finbert_sentiment.py`, `ProsusAI/finbert` on CPU), and updates `docs/data`.

Both steps run inside the composite action `update-news`. It is called by the news cron (12:15 UTC, backup 20:00) and by every stocks run right before the features are built. It is a composite action, not a reusable workflow: a reusable-workflow call inside the shared `publish-data` concurrency group would deadlock.

## Two outputs, two sets of rules

| Output | Purpose | Rules |
|---|---|---|
| `history/news_sentiment.csv` | **Model input** | Built exactly like the historical backfill the meta-model was trained on: Massive article ids, all Massive tags, articles with more than 3 tickers dropped as round-ups (`MAX_TICKERS`), no spam filter, no daily cap |
| `news_latest.json`, `history/news_history.ndjson` | Dashboard feed | the provider's own tickers, capped per ticker per day (`daily_limits.per_ticker_limit`), spam removed |

Keep the model input aligned with the backfill: changing how it is built changes the features, and therefore the numbers.

## Features — `etl_common/news_features.py`

- `news_sent_5d`: mean signed sentiment (positive +p, negative −p, neutral 0) of articles published in the 5 days before the signal day's close, using a 20:00 UTC cutoff.
- `news_count_5d`: the number of those articles.

Without news the features are 0, or NaN with `news_missing: nan` (opt-in). A day whose news was not fetched up to its cutoff is also blanked in that mode. The research re-test (`research/massive/news.py`, scenario M3) uses the same function, so the live model uses exactly what was validated.

## Freshness

`validation_report.json → data_freshness.news_fresh` says whether news reached the cutoff before the features were built. If the news step fails, the stocks run still publishes, with `news_fresh = false`.

## Local run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r news_etl/requirements.txt
python -m news_etl.news_client --out data/news_raw.ndjson --tickers AAPL,MSFT,GOOGL --days 2
python -m news_etl.news_etl --config news_etl/config.yaml
```

FinBERT downloads about 440 MB on first use (cached under `~/.cache/huggingface`). Note that `news_etl` writes into `docs/data`; don't commit that output (see [decisions/0002](decisions/0002-ci-only-publisher.md)).
