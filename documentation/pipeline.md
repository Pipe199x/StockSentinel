# The stocks pipeline

Entry point: `python -m stocks_etl.stocks_etl --config stocks_etl/config.yaml` (`main()` in `stocks_etl/stocks_etl.py`).

CLI options for reproducible local runs:

| Flag | Effect |
|---|---|
| `--offline-prices PATH` | Read prices from a saved `prices_history.csv` instead of Massive (no API calls) |
| `--docs-dir DIR` | Publish into a scratch folder instead of `docs/data` |
| `--now ISO` | Run as if the clock were this UTC time |

## Steps

### 1. Prices — `load_prices`
Daily split-adjusted bars from Massive (`etl_common/massive.py`) for the universe in `config.yaml`. The history is the plan's rolling 10-year window (floor `start: 2016-11-14`). Only NYSE sessions are kept (`_trading_days`), and only **complete sessions**: a bar is dropped until its session closed 30 minutes ago (`etl_common/sessions.py`). An empty result, or a ticker with no valid close, stops the run.

### 2. Data-quality gate — `etl_common/validation.py`
`validate_prices` separates fatal problems, which stop the run, from anomalies, which are only flagged: outliers above max(25%, 10× the rolling median |r|), unadjusted split jumps, stale tickers. A ticker missing the last session gets `data_stale = true` and `kelly_size = 0` that day. The result is published as `validation_report.json → data_quality`.

### 3. Dividends — `etl_common/corporate_actions.py`
`refresh_dividends` converts Massive cash dividends to the split-adjusted scale and stores them in `history/dividends.csv`. A trade receives (long) or pays (short) dividends with an ex-date in (entry day, exit day], identically in labels and in the paper ledger. See [decisions/0005](decisions/0005-dividends-in-returns.md).

### 4. Features — `stocks_etl/pipeline.py → build_feature_frame`
`stocks_etl/features.py → make_features` builds stationary features per ticker (`MODEL_FEATURES`):
- log returns (1/5/20), realized volatility (10/20), GARCH σ;
- fractionally differentiated close (FFD, minimum d that passes ADF);
- Hurst exponent, Ornstein-Uhlenbeck z-score and half-life, volume z-score, beta to SPY;
- own and market HMM regime and P(stress).

No RSI and no moving averages. If `extra_features` asks for them, `etl_common/news_features.py` adds `news_sent_5d` and `news_count_5d` from `history/news_sentiment.csv` (see [news.md](news.md)). The same function feeds the daily ETL, the deep job, the advisor runner and the replay.

### 5. Regime — `stocks_etl/regime.py`
- GARCH(1,1) with Student-t innovations (GJR is opt-in with `garch_model: gjr`).
- 3-state Gaussian HMM (`calm` / `normal` / `stress`), **forward-filtered only**: no Viterbi, no smoothing.

With `pit_refit: true` (live), both are refitted once a year on earlier data only (`fit_garch_pit`, `hmm_filtered_regimes_pit`), and the first `pit_min_train` (500) sessions are training only.

### 6. Primary signal — `stocks_etl/primary.py`
A fixed rule, never optimized:
- Market stress regime (`regime_source: market`, the SPY HMM) → flat.
- Hurst ≥ 0.5 → momentum in the direction of the 20-session return, with a time barrier of `momentum_horizon` (20).
- Hurst < 0.5 → OU mean reversion. Implemented, but **off** live (`strategies: [momentum]`, see [decisions/0003](decisions/0003-momentum-only.md)).

### 7. Labels — `stocks_etl/labeling.py`
Triple barrier: take profit `k_tp · σ · √t_max`, stop loss `k_sl · σ · √t_max`, plus a time barrier. With `barrier_mode: live` (`triple_barrier_live`), entry is at the next session's open, barriers use intraday highs and lows, a gap fills at the open, and a double touch counts as the stop. This is exactly what the paper ledger does. Costs: `cost_bps` per side.

### 8. Meta-model — `stocks_etl/meta_model.py`
`build_events` → `train_meta`: an XGBoost classifier estimates P(primary signal is right after costs). `evaluate` scores it out-of-sample with Purged K-Fold and CPCV (see [validation.md](validation.md)). `make_signals` refits on all resolved events and scores today's candidates.

### 9. Sizing — `meta_model.position_size` and `stocks_etl/risk.py`
`size = ½ Kelly(p, payoff) × vol-target scale (20% annual)`, capped so that the trade's 1% Expected Shortfall (Student-t, `es_cap`) costs at most `max_es_loss` (1%) of equity. Kelly is never above ½. When `portfolio: true`, `stocks_etl/portfolio.py` decides admission and caps instead (see [portfolio.md](portfolio.md)).

### 10. Paper ledger — `stocks_etl/paper.py → run_paper`
See [paper-trading.md](paper-trading.md).

### 11. Measurement layer — `stocks_etl/advisor_report.py → build`
Calendar-time metrics, effective N, red flags, Gate 1, Monte Carlo, book risk. Informational only. See [validation.md](validation.md) and [portfolio.md](portfolio.md).

### 12. Publish — `stocks_etl/publish_json.py`
Writes `prices_latest.json`, `universe.json`, `signals_latest.json`, `validation_report.json`, `risk_report.json` and `paper_summary.json`, appends `history/signals_history.csv`, rewrites `history/prices_history.csv`, and updates the `stocks` and `paper` sections of `manifest.json` (`etl_common/manifest.py`). `_clean` turns NaN and inf into `null`, so the output is strict JSON. Local copies go to `data/` (gitignored). File contents are listed in [data.md](data.md).
