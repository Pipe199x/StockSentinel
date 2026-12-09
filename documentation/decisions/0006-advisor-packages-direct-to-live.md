# 0006 — Advisor rules as nested pre-declared packages, straight to live

- **Status:** Accepted
- **Date:** 2026-11-13

## Context
The advisor's recommendations (`quant_advisor.md`) touch many parameters. Testing each one separately would add many trials and deflate the Sharpe heavily. The 24-month replay window is already contaminated by earlier variant selection. The owner preferred acting now over months of forward comparison in shadow ledgers.

## Decision
- The rules are grouped into three **nested** packages, pre-declared on 2026-11-14 before any run (`research/advisor/packages.py`): C1 risk discipline ⊂ C2 advisor structure ⊂ C3 regime-switched. Each package is **one** trial.
- All new options default to off, so the live hash doesn't change until the switch.
- Evaluation runs once in CI (`advisor-packages.yml`). The pre-declared guard picks the deepest package whose out-of-sample **and** replay EV/trade after costs are both positive.
- That package goes **directly to live**, with no shadow ledger. If none passes, nothing changes and the owner is told.
- The new config is judged only on its own trades, tagged by `config_hash`.

## Consequences
- Three trials instead of dozens.
- The guard only filters obvious harm. Proof of an edge is still Gate 1 on live trades.
- `tests/test_packages.py` pins the package hashes, and `tests/test_portfolio_parity.py` keeps the backtest, paper and replay identical.
