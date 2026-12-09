# Validation and gates

Every performance number published is out-of-sample. Code: `stocks_etl/validation.py`, `stocks_etl/meta_model.py → evaluate`, `stocks_etl/metrics.py`, `stocks_etl/advisor_report.py`.

## Out-of-sample methods

- **Purged K-Fold with embargo** (`PurgedKFold`, `n_splits: 5`, `embargo_pct: 0.01`). Each event spans [entry, barrier touch]. Training events that overlap the test block are purged, and events starting right after it are embargoed, so serial correlation can't leak.
- **CPCV** (`cpcv_splits`, `cpcv_paths`; 6 groups, k = 2). This gives a distribution of path Sharpes instead of one number, published as `cpcv_path_sr`.
- **Sequential trades** (`meta_model.sequential_trades`, or `portfolio.simulate` when `portfolio: true`). Out-of-fold probabilities are turned into a non-overlapping trade list with the live sizing rules.
- **Stress windows**: results inside COVID, 2022 and April 2025 (`_stress_windows`).
- **Seed stability** (`meta_model.stability`, `report.stability_seeds`): how much SR and DSR move with the seed alone. Not trials.

## Trial accounting and the Deflated Sharpe

- `log_trial` writes one row per distinct config hash to `history/trials_log.csv`. Research runs (variants, advisor packages, Massive scenarios, deep models) log there too, or to a copy seeded from it.
- `deflated_sharpe(sr, n_trials, var_sr, skew, kurt, T)` gives the probability that the true Sharpe is above the expected maximum of `n_trials` unskilled trials. **DSR ≥ 0.95 is the evidence bar.**
- `metrics.py` also reports a DSR on the **effective sample size** derived from label uniqueness (`effective_n`, `dsr_effective`), because overlapping trades are not independent.
- `min_sample_size` is the binomial sample size needed to tell the observed win rate from break-even.

The current state: DSR is below 0.95, and the point-in-time re-test with delisted stocks did not pass. **There is no proven edge.** The report's `limitations` list says so.

## Calendar-time metrics — `metrics.py`

Daily portfolio returns over all sessions, including flat days: Sharpe net of T-bills (FRED DTB3), Sortino, max drawdown, Calmar, CAGR, equity R², lag-1 autocorrelation. Published under `validation_report.json → meta.calendar`.

## Red flags — `metrics.red_flags`

These are the advisor's warning signs, with thresholds in `config.yaml → report.flags`:
- `sharpe_high` (> 2: overfitting);
- `sharpe_low` (< 0.5);
- `win_rate_high` (> 90%: martingale payoff);
- `too_smooth` equity curve;
- `ev_nonpositive` (**critical**);
- `sortino_sharpe_low`;
- DSR below 0.95;
- fat GARCH tails (ν above `nu_max`).

## Gates

| Gate | Question | Code | Statuses |
|---|---|---|---|
| **Gate 0**: paper consistency | Is the live paper sample consistent with the backtest? | `paper.gate0` | `collecting` (< 30 closed trades) · `fail` (live SR/trade + 1.645·SE < CPCV median) · `pass` (not below and live mean return > 0) · `inconclusive` |
| **Gate 1**: capital | Is the live win rate significantly above break-even? | `metrics.gate1` | `no_backtest_edge` · `collecting` (effective trades < required) · `pass` / `fail` (binomial test vs p₀ = 1 / (1 + payoff), α = 0.05, power 0.80) |

Gate 0 is not proof of an edge; only Gate 1 is. Both judge only the current `config_hash`'s trades. See [paper-trading.md](paper-trading.md).

## Platform note

The same config on the same prices gave DSR 0.817 on Windows / Python 3.13 and 0.577 on the Linux CI runner. Published numbers come only from CI; the report's `environment` field records the platform.
