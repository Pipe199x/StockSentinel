# Operations

## Workflows (`.github/workflows/`)

| Workflow | Trigger | What it does | Commits |
|---|---|---|---|
| `etl-stocks-cron.yml` | 01:30 UTC, backups 04:00 and 08:00, manual | Freshness guard → tests → news update (best effort) → ETL (3 attempts, 60 s apart) → strict JSON check → commit → archive `commitments.json` to the Internet Archive (best effort) → commitments health | `docs/data` |
| `etl-news-cron.yml` | 12:15 UTC, backup 20:00, manual | Guard → `update-news` action → strict JSON check | `docs/data` |
| `deep-weekly.yml` | Saturday 09:00 UTC | Tests → risk-free refresh → deep models → strict JSON check | `docs/data` |
| `web.yml` | Push to `main` touching `web/**`, manual | `npm ci` → `npm run publish:docs` | `docs/` except `docs/data` |
| `advisor-packages.yml` | Manual only | Tests → evaluate V4 and C1-C3 → upload `research/advisor/out` as an artifact | `history/trials_log.csv` only |

Shared composite action: `.github/actions/update-news/action.yml`.

Common traits:
- runners are pinned to `ubuntu-24.04`, with Python 3.11 and Node 22;
- all publishing jobs share the `publish-data` concurrency group (no cancel-in-progress), so pushes never race;
- commits go straight to `main` as `github-actions[bot]` with `[skip ci]`, using a pull-rebase-push retry loop.

### Why the 01:30 / 04:00 / 08:00 schedule

GitHub delays scheduled runs, by ~9-11 h in December 2026. 01:30 UTC is after the post-market session, so the volume bar is final. The old 07:00 backup once started mid-session (2026-11-13) and published from a partial bar. That incident led to [decisions/0004](decisions/0004-complete-sessions-only.md), and partial bars are now dropped, so a mid-session run is safe.

The 08:00 backup is one more chance on days GitHub drops or badly delays the first two runs; the freshness guard skips it when an earlier run already succeeded. (It was added for runs #188-#191, whose real cause was a Massive timestamp change, fixed in #25.)

### Freshness guard

`python3 -m etl_common.freshness docs/data/manifest.json` prints `skip=true|false`. It uses the standard library only, so it runs before setup. Scheduled runs skip when `manifest.stocks.as_of` covers the last completed session; manual runs always execute. On holidays it lets one harmless extra run through.

## Secrets and hosting

| Item | Where |
|---|---|
| `ALPACA_KEY_ID`, `ALPACA_SECRET` | GitHub Actions secrets; locally in `.env` (gitignored) |
| `API_KEY` | Optional, for the local FastAPI only |
| Hosting | Cloudflare Pages serves `docs/` publicly; Pages Functions (`functions/`) gate `/data/premium/*` and `/data/history/*` behind a Gumroad license key (env `SESSION_SECRET`, `GUMROAD_PRODUCT_ID`). Domain in `docs/CNAME`. See decision 0008 |

## Costs

| Service | Cost |
|---|---|
| Alpaca market data, free plan (prices, dividends, news) | $0 |
| GitHub Actions (private-repo minutes), Cloudflare Pages + Access, Hugging Face | Free tiers |

## Runbook

**A scheduled stocks run failed.**
1. Open the run log. `[DATA] fatal ...` comes from the quality gate (`etl_common/validation.py`); `The price source returned no data` or `Alpaca refused the request` means an API outage or a key problem. Dividends that are missing for a few weeks are normal on Alpaca: the next runs credit them and the ledger re-walk reports any revised trade.
2. The 04:00 and 08:00 backups retry automatically. Otherwise use "Run workflow" (manual runs bypass the guard) before 21:00 UTC; after the close the run also needs today's bar, which Massive won't have until the next afternoon.
3. Don't run the ETL locally and commit `docs/data` to fill the gap.

**The news step failed inside the stocks run.** The run continues and publishes `news_fresh = false`. The next news cron catches up.

**Tests fail in CI.** Nothing is published that day. Fix the code on a branch and merge; then trigger the workflow manually.

**A partial or wrong bar was published.** Paper positions are re-walked from entry on every run, so the next run with complete bars corrects them, and revisions are reported. Check `paper_summary.json`.

**Numbers differ between local and CI.** This is expected (Windows vs Linux; see [validation.md](validation.md#platform-note)). CI numbers are the record.

**Commitments health failed.** The commit-reveal step raised (see `manifest.commitments.error`); the picks were still published. Fix on a branch; never edit `commitments.json` or `history/commit_salts.csv` by hand. A salt saved without its log entry is republished automatically on the next run.

**Paper broker degraded.** `manifest.broker.error` says why (keys, Alpaca outage, a rejected order). Picks still published. Orders are only sent from GitHub Actions; a re-run never duplicates them.

**Archive commitments warning.** The deploy was not live within 10 minutes or the Internet Archive refused the save. That day has no outside copy; nothing else is affected.

**Concurrent push conflict.** The pull-rebase-push loop retries 3 times; after that the job fails and should be re-run.
