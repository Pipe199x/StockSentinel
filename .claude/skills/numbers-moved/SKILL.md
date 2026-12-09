---
name: numbers-moved
description: Record a code or data fix that changes StockSentinel's published numbers (DSR, EV, trades, paper results) without being a new trial. Use after a bug fix, data-integrity fix or execution-rule fix moves results, or for "document the impact", "numbers changed".
---

# A fix moved published numbers

Fixes are not trials: the config hash stays the same. They still must be visible, so nobody mistakes a correction for a new edge.

## Check first: fix or trial?
- **Fix**: a bug or data error. The intended rule didn't change (partial bars, missing dividends, news ids). Continue here.
- **Trial**: any change under `quant:`, or a new modelling choice. Stop and use `new-trial`.

## Steps

1. **Measure before → after** with `offline-repro`: same prices, same `--now`, clean checkout vs the fix. Record n_trades, EV/trade, SR/trade and DSR, plus the paper ledger impact if any.
2. **Add an entry to `INTERNAL.md`**, under "Changes that moved published numbers (not trials)". Use the existing style:
   ```
   - YYYY-MM-DD — <what was wrong and what changed>. Same config on the same prices (offline replay):
     <a> → <b> trades, EV/trade <x> → <y>, SR/trade ..., DSR ... . A correction, not an edge: DSR is still below 0.95.
   ```
   Drop the last sentence if DSR ≥ 0.95, and then tell the owner.
3. **Write a decision record** with `new-decision` if the fix sets a lasting rule (e.g. `0004-complete-sessions-only.md`, `0005-dividends-in-returns.md`).
4. **Paper ledger**: if closed rows will be revised, note that the re-walk reports it (`paper._verify_closed`). Never edit `docs/data/history/paper_trades.csv` by hand.
5. **Say it in the PR** (`ship-pr`): "Numbers moved: yes" plus the before → after line.

## Never
- Present the improvement as evidence of an edge.
- Commit the locally regenerated `docs/data`.
