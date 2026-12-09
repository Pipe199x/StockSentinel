# 0003 — Trade momentum only (V4); mean reversion off

- **Status:** Accepted
- **Date:** 2026-11-11

## Context
The 24-month replay showed the OU mean-reversion leg losing about −0.28% per trade. Four variants were pre-declared on 2026-11-11 (`research/replay/variants.py`): V1 honest execution, V2 momentum only, V3 closer targets, V4 V2 with a 20-session hold. Each was backtested, replayed and logged as a trial.

## Decision
Live config = V4: `strategies: [momentum]`, `momentum_horizon: 20`, `barrier_mode: live`. On 2026-11-12, the news features validated in M3 were added (`strategy_label: V4+news`). The mean-reversion code stays and can return only through a new trial (package C3 gates it by regime and a rolling ADF).

## Consequences
- Fewer, longer trades.
- The backtest uses the live execution rules, so the backtest and the paper ledger are comparable.
- DSR is still below 0.95: this was a choice between variants, not proof of an edge.
