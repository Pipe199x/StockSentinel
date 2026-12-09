---
name: offline-repro
description: Re-run the StockSentinel stocks ETL locally without API calls and without touching docs/data, to reproduce published numbers or compare before/after a code change. Use for "reproduce", "run locally", "what would this change do to the numbers", "before/after".
---

# Offline reproduction

## Steps

1. **Make a scratch copy** of the published data (it must be outside `docs/data`; use the session scratchpad if there is one):
   ```bash
   SCRATCH=<scratch dir>/repro-$(date +%s)
   mkdir -p "$SCRATCH" && cp -r docs/data/. "$SCRATCH/"
   ```
2. **Pick the clock.** Use the published run time so sessions match: `generated_utc` from `docs/data/validation_report.json`.
3. **Run** (no Massive key needed with `--offline-prices`):
   ```bash
   python -m stocks_etl.stocks_etl --config stocks_etl/config.yaml \
     --offline-prices "$SCRATCH/history/prices_history.csv" \
     --docs-dir "$SCRATCH" --now <generated_utc>
   ```
   The run appends to `$SCRATCH/history/trials_log.csv` and the paper ledger copy, which is fine because they are copies.
4. **Before/after a change.** Run once on a clean checkout (`git stash` or a worktree) and once with the change, each into its own fresh scratch copy, with the same `--now`.
5. **Compare** `validation_report.json → meta` (n_trades, expected_value, sr_per_trade, dsr), `config_hash`, `signals_latest.json` and `paper_summary.json`. Report the before → after values.

## Caveats
- Windows / Python 3.13 numbers differ from the Linux CI runner (the same config gave DSR 0.817 vs 0.577). Compare local with local, never local with published, when judging a change.
- If the change moves published numbers, follow the `numbers-moved` skill.

## Never
- Pass `--docs-dir docs/data`, or omit `--docs-dir` (the default publishes into `docs/data`).
- Commit anything from the scratch folder.
