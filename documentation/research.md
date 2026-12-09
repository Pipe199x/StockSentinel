# Research

Offline studies in `research/`. Each study is a **trial** and is logged so the Deflated Sharpe pays for it. Outputs are gitignored. Results built from Massive data stay private, and only aggregates are published.

| Study | Command | Question | Outputs |
|---|---|---|---|
| Paper replay (`research/replay/paper_replay.py`) | `python -m research.replay.paper_replay --months 24` | How would the live bot have traded over the last N months, day by day? | `research/replay/out/` |
| Variants V1-V4 (`research/replay/variants.py`) | `python -m research.replay.variants` | Pre-declared 2026-11-11: V1 honest execution, V2 momentum only, V3 closer targets, V4 longer hold. **V4 is the live strategy** | `research/replay/out/variants.{json,md}` |
| Massive point-in-time (`research/massive/`) | `python -m research.massive.download`, then `python -m research.massive.experiment` | Scenarios S0-S3: does the result survive intraday barriers and a universe that includes delisted stocks (survivorship bias)? Plus M-scenarios such as M3 (news features) | `reports/massive/` (private) |
| Advisor packages (`research/advisor/`) | Manual workflow, or `python -m research.advisor.run_packages ...` | Do C1-C3 pass the go-live guard? See [portfolio.md](portfolio.md) | `research/advisor/out/` |
| yfinance baselines (`research/yf_prices.py`) | — | Legacy free-data baselines (`research/requirements.txt`) | — |

## Key results so far (from `INTERNAL.md`)

- The point-in-time re-test with delisted stocks (M2) did not reach DSR 0.95, so there is **no proven edge**.
- News features (M3) improved the replay (Gate 0 passes), but DSR stays below 0.95. They are live as `V4+news`.
- Including dividends moved DSR from 0.817 to 0.841 on the same config (a correction, not an edge).

## Rules for new research

1. Write the variants down **before** running them (with a date), as `variants.py` and `packages.py` do.
2. Log each one as a trial: to the live `trials_log.csv` for official runs (in CI), or to a copy seeded from it for local runs (`--trials`).
3. Reuse the live code paths (`stocks_etl/pipeline.py → build_feature_frame`, `meta_model`, `paper.run_day`). Don't fork the logic.
4. Keep raw Massive data in `data/` or `reports/` (gitignored).

Per-study details: `research/replay/README.md`, `research/massive/README.md`.
