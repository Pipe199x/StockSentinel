# Deep models (weekly, informational)

Code: `stocks_etl/deep/` (`train.py`, `models.py`, `data.py`). Workflow: `.github/workflows/deep-weekly.yml` (Saturday 09:00 UTC). Output: `docs/data/deep_report.json`. **Nothing trades on these models.**

## What it does

`python -m stocks_etl.deep.train --config stocks_etl/config.yaml` runs two models:
- an **LSTM** meta-model over the last `deep.lookback` (20) sessions of features;
- a **fusion** model: LSTM plus cross-attention over FinBERT embeddings of up to `news_items` (8) headlines from the `news_days` (5) days before the signal, never the same day.

Both are compared with the live XGBoost on the **same events**, with the same Purged K-Fold and the same features, news included (via `stocks_etl/pipeline.py`).

## Promotion gate

A model is marked `promoted` only if its Deflated Sharpe is above 0.95 **and** it beats XGBoost on the same events (`train._promote`). Each model evaluated is logged in `trials_log.csv`, because it is also a trial. The fusion model stays `insufficient_data` until there are `min_news_events` (500) events with news.

## Embeddings cache

The FinBERT embeddings for the fusion branch are computed by this job and kept in the Actions cache (`deep.embeddings_cache: .cache/news_embeddings.npz`), not in git. A daily rewritten `.npz` used to inflate the repository.

## The job also

- refreshes the risk-free rate: `python -m etl_common.risk_free docs/data/history/risk_free.csv`;
- runs the test suite and the strict JSON check before committing.

## Local run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r stocks_etl/deep/requirements.txt
python -m stocks_etl.deep.train --config stocks_etl/config.yaml
```
