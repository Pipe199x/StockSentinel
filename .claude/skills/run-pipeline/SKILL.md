---
name: run-pipeline
description: Trigger, re-run, watch or diagnose StockSentinel's GitHub Actions workflows (the repo's "deploy"). Use for "run the ETL", "re-run stocks", "publish the dashboard", "why did the cron fail", "deploy", "run the advisor packages".
---

# Run or diagnose a pipeline

CI is the only publisher of `docs/data` (`documentation/decisions/0002-ci-only-publisher.md`). There is no local deploy: you "deploy" by running a workflow, or by merging to `main` for `web/`.

| Workflow | Publishes | Notes |
|---|---|---|
| `etl-stocks-cron.yml` | `docs/data` (signals, paper, reports) | Manual runs bypass the freshness guard |
| `etl-news-cron.yml` | news files in `docs/data` | |
| `deep-weekly.yml` | `deep_report.json`, `risk_free.csv` | |
| `web.yml` | `docs/` except `docs/data` | Also runs automatically on a push to `main` touching `web/` |
| `advisor-packages.yml` | **Appends trials** to `trials_log.csv` | Costs 3 trials. Owner approval only (see `new-trial`) |

## Steps

1. **Inspect first.**
   ```bash
   gh run list -w etl-stocks-cron.yml -L 5
   gh run view <run-id> --log-failed
   ```
2. **Diagnose** with `documentation/operations.md` (runbook):
   - `[DATA] fatal ...` comes from the quality gate (`etl_common/validation.py`). Find out why before re-running.
   - `Massive returned no data` means an API outage. Re-run later.
   - Tests failed: fix the code on a branch (`ship-pr`). A re-run won't help.
   - Push failed after 3 attempts: re-run.
   - Skipped by the guard: the data is already current (not an error).
3. **Confirm with the user before triggering.** Every workflow commits to `main`. For `advisor-packages.yml`, require explicit owner approval.
4. **Trigger and watch.**
   ```bash
   gh workflow run etl-stocks-cron.yml --ref main
   gh run list -w etl-stocks-cron.yml -L 1      # get the id
   gh run watch <run-id> --exit-status
   ```
5. **Verify.** `git pull` and check that `manifest.json` moved (`status` skill), then report the result.

## Never
- Run the ETL locally and commit `docs/data` to fill a gap.
- Edit workflow files to make a run pass without the user's request.
- Cancel a run inside the `publish-data` group that is mid-commit.
