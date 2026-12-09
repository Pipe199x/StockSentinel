---
name: status
description: Summarize the health of the published StockSentinel data. Use for "status", "how is the pipeline", "did today's run publish", "how is paper trading going", "what are the gates", or before any task that depends on the current published state. Read-only.
---

# Status report

Read-only: never write or regenerate anything in `docs/data`.

## Steps

1. Read these files in `docs/data/`:
   - `manifest.json`: `as_of`, `last_updated_utc` and `config_hash` per section (`stocks`, `paper`, `news`, `deep`);
   - `validation_report.json`: `strategy_label`, `config_hash`, `meta` (n_trades, sr_per_trade, expected_value, dsr, calendar), `red_flags`, `data_quality`, `data_freshness`, `environment`, `limitations`;
   - `paper_summary.json`: `counts`, `total_return`, `gate0`, `gate1` (if present);
   - `risk_report.json`, if present (it exists after the advisor branch merges).
2. Compare `manifest.stocks.as_of` with the last completed NYSE session. A session counts once it closed 30 minutes ago (about 21:30 UTC winter, 20:30 summer). Weekends and holidays are not misses. If unsure, `python -m etl_common.freshness docs/data/manifest.json` prints `skip=true` when the data is current.
3. Check whether the local copy is behind `main`: `git fetch origin main && git log --oneline -3 origin/main -- docs/data`.
4. Report in this order, briefly:
   - **Freshness**: stocks/news/deep `as_of`, `news_fresh`, stale tickers.
   - **Config**: label and hash; whether it matches `stocks_etl/config.yaml`.
   - **Validation**: DSR (bar = 0.95), EV/trade, SR/trade, n_trades; red flags with severity (`critical` first).
   - **Paper**: counts by status, total return, Gate 0 status and reason, Gate 1 status and trades still required.
   - **Data quality**: fatal (should be none) and flags.
5. End with what needs attention. If a run is missing, suggest the `run-pipeline` skill.

## Notes
- No proven edge exists (DSR < 0.95). Don't present results as one.
- Field meanings: `documentation/data.md`, `documentation/validation.md`.
