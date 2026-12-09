---
name: new-trial
description: Propose, pre-declare, evaluate and (if it passes) switch on a change to StockSentinel's live quant configuration. Use for "change the strategy", "try parameter X", "turn on option Y", "go live with C1/C2/C3", "edit quant:", or any change that alters the config hash.
---

# A new trial (a change to `quant:`)

Every distinct `quant:` config is logged in `docs/data/history/trials_log.csv`, and the Deflated Sharpe pays for it. More trials make the 0.95 bar harder, so each one must be deliberate.

## Steps

1. **Stop and ask the owner.** Explain what changes, why, and that it costs a trial. Don't continue without explicit approval.
2. **Make sure the code exists, off by default** (`add-engine-option`).
   **Write a spec and review it with EGM** before running anything: `/egm:egm-draft` into `documentation/designs/`, then `/egm:egm-review` with `documentation/designs/REVIEW_CRITERIA.md` (see `AGENTS.md` → "Design specs").
3. **Pre-declare before running**, in code, with a date, following `research/replay/variants.py` or `research/advisor/packages.py`:
   - the exact override dict on top of the live `quant:`;
   - the go/no-go guard, written before any result (default: out-of-sample EV/trade after costs > 0 **and** 24-month replay EV/trade > 0);
   - floats typed on purpose (`2.0` vs `2` hash differently).
4. **Local dry run on a copy of the trial log**, never the real one:
   ```bash
   cp docs/data/history/trials_log.csv <scratch>/trials_log.csv
   python -m research.advisor.run_packages --snapshot docs/data --trials <scratch>/trials_log.csv --out research/advisor/out
   ```
   Or use `python -m research.replay.variants` for replay variants.
5. **Official evaluation in CI**: the same Linux environment as the daily job. For packages, run the manual `advisor-packages.yml` workflow (`run-pipeline` skill; owner approval). It logs the trials and commits only `trials_log.csv`.
6. **Apply the pre-declared guard as written.** If it fails, change nothing and report to the owner. Never re-tune and re-run quietly.
7. **If it passes**, open a PR (`ship-pr`) that:
   - edits `quant:` in `stocks_etl/config.yaml` (and `strategy_label`);
   - updates the pinned hash tests (`tests/test_config_hash.py`, `tests/test_packages.py`);
   - adds a decision record (`new-decision`);
   - says in the PR body: "Trial: yes, hash old → new".
8. **After merge**, the paper ledger tags new rows with the new `config_hash`, and Gate 0 / Gate 1 judge only those trades (`documentation/validation.md`).

## Never
- Edit `quant:` "just to test" in a committed change.
- Write to the real `trials_log.csv` from a local run.
- Run variants that weren't pre-declared, or pick the best of several runs after the fact without logging all of them.

Background: `documentation/configuration.md`, `documentation/portfolio.md`, `documentation/decisions/0006-advisor-packages-direct-to-live.md`.
