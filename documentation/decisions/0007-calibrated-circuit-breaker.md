# 0007 — Statistically calibrated losing-streak circuit breaker

- **Status:** Accepted (opt-in, part of package C1)
- **Date:** 2026-11-13

## Context
The advisor recommends pausing after a run of losses. A fixed count (for example "stop after 5 losses") is arbitrary: at a ~52% win rate, long losing runs are normal and a low threshold would pause a healthy strategy.

## Decision
Pause new entries for `streak_cooldown` (10) sessions when the current losing run L satisfies P(a run ≥ L within `streak_window` = 30 trades) < `streak_alpha` = 5%, at the running estimated win rate. The probability comes from an exact Markov DP (`stocks_etl/metrics.py → p_run_at_least`, `streak_threshold`). At a ~52% win rate this gives L* = 8. Implemented in `portfolio.breaker_state`.

## Consequences
- The breaker fires only on runs that are statistically unusual for the current edge, which signals that the edge may be gone.
- The threshold adapts as the win-rate estimate changes.
- It is part of C1, so it is live only if a package passes the guard (see [0006](0006-advisor-packages-direct-to-live.md)).
