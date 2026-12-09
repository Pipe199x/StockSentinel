# Paper trading

The published signals are executed as a trader would, with no broker and no keys. Code: `stocks_etl/paper.py`. Ledger: `docs/data/history/paper_trades.csv`, the source of truth. Never edit it by hand.

## Ledger rules

On every run, `run_paper` → `run_day` → `update_ledger` does the following:

1. **Fill.** A `pending` row fills at the **open of the first session after its signal date**, keeping the published take profit, stop loss and exit date. If the signal was published after that open (`_published_after_open`), the row is marked `missed`.
2. **Walk.** Open positions are walked session by session with the backtest's rules (`labeling.triple_barrier_live`):
   - a gap through a barrier fills at the open;
   - an intraday touch fills at the barrier;
   - both barriers on the same day count as the stop;
   - the time limit closes at that session's close.
3. **Re-walk from entry.** Every position is re-walked from its entry day on each run (`walk_ledger`). The result is a pure function of the stored entry, the barriers and the complete bars, so a session first seen as a partial bar is corrected once the full bar exists. Closed rows are re-verified (`_verify_closed`), and any change is reported, never silent.
4. **Append.** Today's signals with a non-zero size become `pending` rows (`append_signals`), one position per ticker at a time. Rows are keyed by ticker + signal date, so re-runs never duplicate.
5. **Dividends and splits.** Cash dividends are credited or debited (`div_cash`) with the same rule as the labels. A split during a position rescales stored prices (`rebase_for_splits`).

Each row carries `config_hash`, `strategy_label` and `published_utc`. Older untagged rows are tagged by date in `_tag_legacy`.

## Summary — `paper_summary.json`

`summarize` reports counts by status, the equity curve (`equity_curve`), total return, and **Gate 0** (`gate0`, see [validation.md](validation.md)), computed only on the current configuration's closed trades. The advisor layer adds Gate 1 and an open-trade re-scoring (`stocks_etl/book.py`).

## When the portfolio rules are on

With `portfolio: true`, `run_day` admits new positions through `portfolio.admit_live`, the same `admit_day` core the backtest uses. Each signal's `admission` field says which rule decided. See [portfolio.md](portfolio.md).

## The 24-month replay — `research/replay/`

```bash
python -m research.replay.paper_replay --months 24      # --refresh to recompute
```

The replay runs the live bot day by day over the last N months:
- features are point-in-time;
- the meta-model is retrained monthly on labels already resolved before the month (minus the embargo);
- `paper.update_ledger` runs once per session on prices truncated to that day.

It reports both executions (paper vs backtest), so the effect of execution rules shows separately from the model. Outputs go to `research/replay/out/` (gitignored). See `research/replay/README.md`.

## Parity

`tests/test_portfolio_parity.py` checks that the backtest, the paper ledger and the replay make identical decisions on identical inputs. `tests/test_paper.py`, `tests/test_live_barrier.py`, `tests/test_dividends.py` and `tests/test_sessions.py` cover the ledger rules.
