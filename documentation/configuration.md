# Configuration

One file drives the pipeline: `stocks_etl/config.yaml`. News has its own `news_etl/config.yaml` (see [news.md](news.md)).

## The rule that matters: `quant:` is a trial

Only the keys under `quant:` form the **config hash** (`stocks_etl/validation.py → config_hash`: SHA-1 of the sorted JSON, first 12 characters). Every distinct hash is logged as a row in `docs/data/history/trials_log.csv` (`log_trial`), and the Deflated Sharpe is deflated by the number of trials and their Sharpe variance.

So:
- **Any change under `quant:` is a new trial.** It needs the owner's approval, and it makes the published DSR harder to pass.
- Types matter: `2` and `2.0` hash differently (`research/advisor/packages.py` uses floats on purpose).
- New options must **default to off** and should be read with `cfg.get(key, default)`, so adding code changes no hash until someone sets the key.
- Paper ledger rows are tagged with the `config_hash` and `strategy_label` that produced them, and Gate 0 judges only the current hash's trades.
- `tests/test_config_hash.py` and `tests/test_packages.py` pin the hashes.

## Top-level keys (outside `quant:`, so not part of the hash)

| Key | Meaning |
|---|---|
| `start`, `end`, `history_years` | Price window (rolling 10 years, floor 2016-11-14) |
| `calendar` | Exchange calendar (`NYSE`) |
| `strategy_label` | Readable name of the live config (`V4+news`) |
| `output_dir`, `csv_compression` | Local outputs in `data/` |
| `universe` | Tickers by sector. **Single source of truth**: published as `universe.json` and read by the dashboard and `news_etl` |
| `deep:` | Weekly deep models (see [deep-models.md](deep-models.md)) |
| `report:` | Measurement layer: Monte Carlo limits, stability seeds, Gate 1 α and power, red-flag thresholds, `commitments.enabled` (commit-reveal log, decision 0009) and `broker.enabled` (Alpaca paper account, decision 0011); both off in code by default, not trials |
| `publish:` | `docs_dir` and `price_window_days` |

## `quant:` keys (live values)

| Group | Keys |
|---|---|
| Regime | `benchmark: SPY`, `regime_source: market`, `hmm_restarts`, `pit_refit: true`, `pit_min_train: 500`, `pit_refit_years: 1`, `pit_hmm_restarts` |
| Features | `hurst_window`, `ou_span`, `ou_window`, `extra_features: [news_sent_5d, news_count_5d]` |
| Primary rule | `strategies: [momentum]`, `momentum_horizon: 20`, `z_entry`, `max_half_life` (mean-reversion only) |
| Barriers | `barrier_mode: live`, `k_tp: 1.5`, `k_sl: 1.5`, `t_max_min`, `t_max_cap`, `cost_bps: 5` (per side) |
| Sizing | `kelly_fraction: 0.5`, `target_vol: 0.20`, `max_es_loss: 0.01` |
| Validation | `n_splits: 5`, `embargo_pct: 0.01`, `cpcv_groups: 6`, `cpcv_k: 2` |
| Risk / MC | `mc_horizon`, `mc_paths`, `seed` |
| Source | `data_source: alpaca` (Massive until 2026-12-09; decision 0010) |

## Opt-in options (all off in the live config)

Each one is read with a default that keeps today's behaviour. Turning one on is a trial.

| Key | Effect | Code |
|---|---|---|
| `portfolio: true` (+ `max_gross`, `max_sector_gross`, `max_portfolio_es`, `streak_*`, `sl_cooldown`, `post_shock_*`) | Portfolio admission rules | `stocks_etl/portfolio.py` |
| `stress_haircut_horizon` | Size × (1 − P(stress within N sessions)) | `portfolio.py` |
| `calibration: isotonic`, `calibration_folds` | Isotonic calibration on inner purged folds | `meta_model._isotonic` |
| `sample_weights: uniqueness` | AFML label-uniqueness weights | `meta_model.label_uniqueness` |
| `payoff: empirical` | Kelly with the empirical win/loss ratio | `meta_model._empirical_payoff` |
| `mtf_horizons: [20, 60, 120]` | Momentum requires agreement across horizons | `primary.py` |
| `ffd_pit: true` | FFD d re-selected point-in-time (AIC-lag ADF) | `features.py` |
| `garch_model: gjr` | GJR-GARCH (leverage effect) | `regime.py` |
| `news_missing: nan` | Unknown news is NaN, not 0 | `pipeline.py`, `etl_common/news_features.py` |
| `mr_regimes`, `mr_adf_pvalue` | Mean reversion gated by regime and a rolling ADF | `primary.py`, `features.py` |

These are grouped into the pre-declared packages C1-C3; see [portfolio.md](portfolio.md).

## Adding an option safely

1. Read it with `cfg.get("key", <current behaviour>)`.
2. Keep it out of `config.yaml` until it is approved as a trial.
3. Add a test showing that the default changes no trade (in the style of `tests/test_engine_options.py` and `tests/test_reporting_invariance.py`).
4. If it is purely reporting, put it under `report:`, not `quant:`.

### Research options (absent in the live config)

- `stress_gate` (default `true`): `false` lets stress days produce candidates. `stress_size` (default `1.0`) scales the size of trades opened in stress. Setting either under `quant:` is a trial. Evaluated in `research/replay/stress_variants.py` (2026-12-10).
