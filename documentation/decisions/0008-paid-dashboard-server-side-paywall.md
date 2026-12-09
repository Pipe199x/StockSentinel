# 0008 — Sell dashboard access behind a server-side paywall

- **Status:** Accepted
- **Date:** 2026-11-14

## Context
The owner wants to sell access to the dashboard through Gumroad (product `qgbjg`). [0001](0001-massive-only-source.md) kept the dashboard owner-only behind Cloudflare Access because the individual Massive license forbids redistribution. On 2026-11-14 the owner stated that commercial use of the Massive-derived data is cleared. The license terms themselves are not recorded here (unknown to this repo).

A blur alone would not protect anything: `docs/` is a static site, so `signals_latest.json`, `paper_summary.json` and `history/*.csv` are downloadable by anyone who can open the page.

## Decision
- The public dashboard shows the story (`validation_report.json`), news, prices and portfolio totals. Today's pick identity is paid content.
- `stocks_etl/publish_json.py` writes the full `signals_latest.json`, `paper_summary.json`, `risk_report.json` and `deep_report.json` to `docs/data/premium/`. The public `signals_latest.json` and `paper_summary.json` are redacted by `redact_signals` / `redact_paper`: no ticker, level, odds, size or idle-asset names. Risk and deep reports have no public copy.
- Cloudflare Pages Functions gate the data: `functions/data/_middleware.ts` returns 401 for `/data/premium/*` and `/data/history/*` without a valid `ss_session` cookie. `functions/api/unlock.ts` verifies a Gumroad license key (`/v2/licenses/verify`, `increment_uses_count=false`; refunds, chargebacks, disputes and ended or failed memberships are rejected) and sets a 7-day HMAC-signed cookie (`functions-shared/session.ts`). Required env: `SESSION_SECRET`, `GUMROAD_PRODUCT_ID` (or `GUMROAD_PRODUCT_PERMALINK`).
- The dashboard (`web/src/lib/data.ts`) loads premium files first and falls back to the public ones. Locked components show blurred placeholder text, never real values (`components/dashboard/paywall.tsx`).

## Consequences
- Paid data never ships in a public file. `tests/test_paywall_redaction.py` enforces the redaction, and `functions-shared/session.test.ts` covers the cookie.
- FAQ answers are blurred only on screen (their text is in the JS bundle); they are not secret.
- Owner setup: enable license keys on the Gumroad product, set the two env vars on the Pages project, and open Cloudflare Access for the public pages.
- Not a trial: `quant:` and the config hash are unchanged, and no trade changes.
- Supersedes the distribution part of 0001 (private dashboard, no redistribution); Massive stays the only data source.
