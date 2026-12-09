# 0005 — Credit cash dividends in trade returns

- **Status:** Accepted
- **Date:** 2026-11-14

## Context
Massive's `adjusted=true` bars are adjusted for splits only. Every ex-dividend drop counted as a loss for longs and a gain for shorts. For XOM that is about 0.9% a quarter, against an average edge of a few tenths of a percent per trade.

## Decision
Cash dividends are converted to the split-adjusted price scale (`etl_common/corporate_actions.py`) and credited to longs and debited to shorts when the ex-date falls in (entry day, exit day]. The rule is identical in the labels and the paper ledger. Barriers stay on split-adjusted prices. A split during an open position rescales the ledger's stored prices.

## Consequences
- Same config, same prices (offline replay): 535 → 545 trades, EV/trade 0.238% → 0.426%, DSR 0.817 → 0.841. A correction, not an edge: DSR is still below 0.95.
- Not a trial (a data fix); listed under "Changes that moved published numbers" in `INTERNAL.md`.
- Enforced by `tests/test_dividends.py`.
