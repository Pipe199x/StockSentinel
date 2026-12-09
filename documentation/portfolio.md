# Portfolio rules and the advisor packages

The advisor (Julián Castillo, Castle Quant; transcripts in `quant_advisor.md`) recommends a set of portfolio-level rules. They are implemented, but **off in the live config**. They go live only as a pre-declared package that passes the guard below.

## Admission rules — `stocks_etl/portfolio.py`

Active only when `quant.portfolio: true`. One core function, `admit_day`, decides each day for:
- the backtest (`simulate`, inside purged CV and CPCV);
- the live paper ledger (`admit_live`);
- the replay.

So the three cannot drift apart.

Each day, exits are closed first, then candidates are ranked by P(success) and checked in this order:

1. **busy**: one position per ticker.
2. **sl_cooldown**: no re-entry for `sl_cooldown` (5) sessions after a stop loss on that ticker.
3. **breaker**: the losing-streak circuit breaker. It pauses new entries for `streak_cooldown` (10) sessions when the current losing run has less than `streak_alpha` (5%) probability within `streak_window` (30) trades at the estimated win rate. The probability is an exact Markov DP (`metrics.p_run_at_least`, `streak_threshold`). See [decisions/0007](decisions/0007-calibrated-circuit-breaker.md).
4. **size**: ½ Kelly × vol target with the per-trade ES cap, × `post_shock_scale` (0.5) for `post_shock_sessions` (10) after a benchmark day ≤ −4%, and × (1 − P(stress within N sessions)) when `stress_haircut_horizon` is set.
5. **caps**:
   - gross ≤ `max_gross`;
   - per risk bucket (sector / broad equity / gold / rates, from `book.risk_bucket`) ≤ `max_sector_gross`;
   - portfolio 1-day 99% ES under stress correlations ≤ `max_portfolio_es`.

Each decision records the rule that bound it (`admission`). `admission_counts` summarizes them.

## Packages C1-C3 — `research/advisor/packages.py`

The packages were pre-declared on 2026-11-14 before any run. They are nested, and each one is a set of overrides on the live `quant:` config, logged as **one trial**.

| Package | Adds |
|---|---|
| **C1** risk discipline | The portfolio rules above (gross 1.0, bucket 0.30, portfolio ES 0.03, breaker α 5% / 30 trades / 10-session pause, SL cooldown 5, post-shock −4% → ×0.5 for 10 sessions) |
| **C2** advisor structure | C1, plus: MTF momentum 20/60/120; 2:1 payoff (`k_tp 2.0`, `k_sl 1.0`); empirical-payoff Kelly; isotonic calibration; uniqueness weights; FFD point-in-time; `news_missing: nan`; GJR-GARCH |
| **C3** regime-switched | C2, plus mean reversion back on, only in calm/normal asset regimes while the OU spread passes a rolling ADF (p < 0.05), and sizes × (1 − P(stress in 10 sessions)) |

Changing a value in `packages.py` is a new trial; `tests/test_packages.py` pins the hashes.

### Evaluation and the go-live guard — `research/advisor/run_packages.py`

```bash
# Official: GitHub Actions → "Advisor packages" (manual). Logs C1-C3 in the real trial log.
# Local: use a copy of the trial log
python -m research.advisor.run_packages --snapshot docs/data --trials /tmp/trials_log.csv --out research/advisor/out
```

For V4 (reference) and C1-C3, the runner computes:
- purged CV, CPCV and DSR;
- the 24-month replay;
- calendar metrics.

The **pre-declared guard**: the deepest package (C3, else C2, else C1) whose out-of-sample EV/trade **and** replay EV/trade after costs are both positive goes live. If none passes, nothing changes. This filters out obvious harm; it does not prove an edge. Outputs (`results.json`, `RESULTS.md`, a YAML block for `config.yaml`) go to `research/advisor/out/` (gitignored). See [decisions/0006](decisions/0006-advisor-packages-direct-to-live.md).

## Measurement layer (informational)

`stocks_etl/advisor_report.py` assembles the following, published in `validation_report.json`, `paper_summary.json` and `risk_report.json`:

| Module | Measures |
|---|---|
| `metrics.py` | Calendar metrics, effective N, DSR on effective N, red flags, Gate 1, min track record |
| `montecarlo.py` | Strategy Monte Carlo: stationary block bootstrap (~20-session blocks) and Student-t; P(max loss ≥ 10% in a year), P(ruin = −30%) |
| `book.py` | Live book Expected Shortfall under stress correlations, risk buckets, open-trade re-scoring |
| `regime_analytics.py` | HMM regime durations and switch odds, GARCH diagnostics, the post-shock window |
| `advisor_report.py` | Per-regime results, scenario coverage, FFD stationarity report |

`tests/test_reporting_invariance.py` proves this layer changes no trade.
