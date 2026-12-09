# Review criteria for StockSentinel designs

Goldfish reviewers run without the project's `CLAUDE.md` or `AGENTS.md`, so the project rules are written here. Pass this file to every review:

```
/egm:egm-review documentation/designs/<feature>.md
Review criteria: documentation/designs/REVIEW_CRITERIA.md
```

A design must answer each question explicitly. "Not applicable" is acceptable only with a reason.

## 1. Trial accounting
- Does the design change any key under `quant:` in `stocks_etl/config.yaml`, or a package in `research/advisor/packages.py`? If so, the config hash changes and it is a **trial**.
- If it is a trial: is the exact change pre-declared with a date, and is the go/no-go guard written before any result? (Default guard: out-of-sample EV/trade after costs > 0 **and** 24-month replay EV/trade > 0.)
- Does it avoid running several variants and keeping the best one without logging all of them?

## 2. Point-in-time correctness
- Does every feature, model parameter and label use only data available at that date? Name any refit or rolling window and its training cutoff.
- Are only complete sessions used (a bar counts once its session closed 30 minutes ago)?
- Is news cut at 20:00 UTC of the day before the signal close?

## 3. One code path
- Do the backtest (purged CV and CPCV), the paper ledger and the 24-month replay go through the same function for this change? Name it.
- Will `tests/test_portfolio_parity.py` still hold?

## 4. Safe defaults
- Is every new option read with a default equal to today's behaviour, and left out of `config.yaml` until it is approved?
- Is there a test proving the default changes no trade or signal?
- If it only reports: does it stay outside `quant:` (under `report:`) and keep `tests/test_reporting_invariance.py` green?

## 5. Data, publishing and secrets
- Does anything get committed to `docs/data` other than by CI?
- Could any Massive data become public (repo, dashboard build, Docker image, research report)?
- Are keys only read from the environment and never logged?

## 6. Evidence
- Which tests prove each claim? Which new tests are needed?
- If published numbers will move without a trial, is a before → after measurement planned (offline, same prices) and recorded in `INTERNAL.md`?
- Does the design avoid presenting a result as an edge while DSR < 0.95?

## 7. Fit with existing decisions
- Does it contradict a record in `documentation/decisions/`? If yes, does it propose a superseding record?
