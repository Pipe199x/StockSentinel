---
name: stocksentinel-elephant
description: Load StockSentinel project context before designing, drafting or discussing a change (the EGM "elephant" context loader). Use at the start of /egm:egm-brainstorm or /egm:egm-draft, or for "load project context", "what do I need to know about this repo", "design X".
---

# StockSentinel: project context for the Elephant

StockSentinel is a private, fully automated quant-signal pipeline:
- GitHub Actions downloads Massive prices and news for 21 stocks and 4 ETFs;
- it detects the market regime (GARCH-t + forward-filtered HMM);
- it generates meta-labeled momentum signals (triple barrier, XGBoost, ½ Kelly with an ES cap);
- it validates them out-of-sample (Purged K-Fold, CPCV, Deflated Sharpe) and paper-trades them;
- it publishes static JSON to `docs/data`, which a Next.js dashboard behind Cloudflare Access reads.

**State: no proven edge** (DSR < 0.95).

## Read these, in this order, as the design needs them

1. `AGENTS.md`: build, tests, do-not-touch list, skills.
2. `documentation/README.md`: index of the topic docs.
   - The system: `documentation/architecture.md`, `documentation/pipeline.md`, `documentation/data.md`
   - Changing behaviour: `documentation/configuration.md` (what is a trial), `documentation/validation.md`
   - Trading: `documentation/paper-trading.md`, `documentation/portfolio.md`
   - Surfaces and ops: `documentation/dashboard.md`, `documentation/api.md`, `documentation/operations.md`, `documentation/news.md`, `documentation/deep-models.md`, `documentation/research.md`
3. `documentation/decisions/README.md`: why things are the way they are. Don't contradict a record without proposing to supersede it.
4. `documentation/designs/SITEMAP.md`: earlier design specs.
5. `INTERNAL.md` → "Changes that moved published numbers".
6. Advisor background: `quant_advisor.md` (very long, read-only). Search it instead of reading it whole.

## Key code paths

| Concern | Path |
|---|---|
| Daily entry point | `stocks_etl/stocks_etl.py` |
| Shared feature frame | `stocks_etl/pipeline.py` |
| Features, regime, rule, labels | `stocks_etl/features.py`, `regime.py`, `primary.py`, `labeling.py` |
| Meta-model, sizing, evaluation | `stocks_etl/meta_model.py`, `risk.py`, `validation.py` |
| Portfolio rules (opt-in) | `stocks_etl/portfolio.py` |
| Paper ledger | `stocks_etl/paper.py` |
| Measurement layer | `stocks_etl/advisor_report.py`, `metrics.py`, `book.py`, `montecarlo.py`, `regime_analytics.py` |
| Shared infrastructure | `etl_common/` |
| Config | `stocks_etl/config.yaml` |
| Research and trials | `research/replay/`, `research/advisor/` |

## Rules every design must respect

These are also the Goldfish review criteria: `documentation/designs/REVIEW_CRITERIA.md`.
- Changing `quant:` is a **trial**: it needs owner approval, pre-declaration and a guard.
- Point-in-time only; complete sessions only.
- One code path: backtest = paper = replay.
- New options default to off, with an invariance test.
- CI is the only publisher of `docs/data`; Massive data is never public.

Specs go to `documentation/designs/`, **never `docs/designs/`**.
