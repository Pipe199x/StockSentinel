# Commit-reveal and repeat labels

*   **Author:** Pipe199x
*   **Status:** Approved
*   **Date:** 2026-12-09
*   **Origin:** Step 1 of the reviewed [copier record](copier-record.md) design. The 2026-12-09 review split that design into three steps; this document covers Step 1 only.

--------------------------------------------------------------------------------

## Overview

Two reporting-only changes that ship now. Neither is a trial, needs a new secret, or touches `quant:`.

1.  **Repeat labels.** The premium site shows a pick every day the model still likes a stock. From 2026-11-11 to 2026-12-08 it showed 31 picks, and the ledger booked 8; the other 23 were repeats of positions already held. Each premium pick gains `booked`, `held_since` and `held_side`, and the trade card labels repeats as "already holding since <date>, not a new trade".
2.  **Commit-reveal.** Every run publishes one SHA-256 fingerprint covering all of that signal date's booked picks, in a public append-only log. A fixed number of sessions later, when every pick of that day has passed its exit date, the day's picks and salt are revealed in the same log. Anyone can recompute the fingerprint and check the picks were not edited after publication. An outside copy of the log is saved to the Internet Archive after each deploy.

## The Problem

*   Visitors see six "buy HD" cards in six days and cannot tell that it is one trade.
*   Pick identities are paid content (decision [0008](../decisions/0008-paid-dashboard-server-side-paywall.md)). Nothing lets an outsider check that the picks shown after the fact are the picks that were published, or that no day was dropped.

## Goals

1.  Every premium pick carries `booked` (the ledger booked a new trade for it), `held_since` and `held_side` (the open or pending ledger position in that ticker, if any). Public files never carry these fields.
2.  One commitment per signal date, including days with no booked picks, appended to `docs/data/commitments.json` by the run that books them.
3.  A commitment is revealed only after its public `reveal_after` date, which is the same rule for every day: the signal date plus `H + 2` sessions, where `H` is the longest holding period in the config (`max(momentum_horizon, max_half_life)`). By then every pick of that day has passed its exit date, so a reveal never names a pick that is still open or still paid. `missed` picks follow the same rule.
4.  Reveals are read only from the committed text stored at commit time, never from the ledger, so later ledger changes (split rescaling, re-walks) cannot break verification.
5.  The log is append-only: the writer refuses to change or remove any earlier entry.
6.  Nothing here changes a trade. The ledger, the signals' existing fields and the config hash are unchanged.

## Non-Goals

*   The copier record itself (Steps 2 and 3 of the copier design).
*   Proving picks existed **before the open**. Under today's schedule runs often land after the open, so a commitment proves the picks were **not edited after publication**. The site says exactly that. "Before the open" can be claimed later, per day, once publishing is punctual.
*   Fingerprinting trade outcomes. Outcomes can be recomputed by anyone from the revealed picks and public daily prices.
*   Fingerprinting repeat picks. Only booked picks are committed; repeats are labelled instead.

## Technical Plan

### Repeat labels

A pure helper `paper.booking_status(ledger, signals)` sits next to `append_signals` and uses the same `(ticker, signal_date)` key. For each signal record it returns `booked` (a ledger row exists for that key, any status), and, if the ticker has another `open` or `pending` row, `held_since` (that row's `entry_date`, or its `signal_date` while pending) and `held_side`. `stocks_etl.main` merges these into the premium signals only. `PUBLIC_PICK_FIELDS` is unchanged, so the public file is unaffected.

The trade card shows, for a pick with `booked == false`:
*   same side as `held_side`: "Already holding since <held_since>. Not a new trade."
*   opposite side: "The model now leans <side>, but the <held_side> position from <held_since> stays open until its exit. Not a new trade."
*   no held position: "Not booked by the model portfolio."

### Commit-reveal

Module `stocks_etl/commitments.py`, pure functions plus two file paths:
*   **Committed line** for one booked row: `signal_date|ticker|side|tp|sl|exit_by|size` with `side` as `+1`/`-1`, `tp`/`sl` to 4 decimals, `size` to 6 decimals, dates as `YYYY-MM-DD`.
*   **Committed text** for a day: `"v1\n"` + the day's committed lines sorted and joined with `"\n"`. A day with no booked rows has text `"v1\n"`.
*   **Fingerprint:** hex SHA-256 of the UTF-8 bytes of `text + "\n" + salt`, where `salt` is `secrets.token_hex(16)`.
*   **Public log** `docs/data/commitments.json`: `{"version": 1, "commits": [...], "reveals": [...]}`.
    *   commit: `{signal_date, seq, committed_utc, n, fingerprint, reveal_after}`.
    *   reveal: `{signal_date, seq, text, salt, revealed_utc}`.
*   **Salt file** `docs/data/history/commit_salts.csv` (gated): `signal_date, seq, text, salt`. It is written **before** the public log, so a published fingerprint always has its salt.
*   **Re-runs:** if the booked rows of a date already committed are unchanged, nothing is written. If a re-run booked extra rows, a supplementary commit with `seq + 1` covers only the new rows.
*   **Reveal:** on every run, each commit whose `reveal_after` is on or before the last completed session and that has no reveal gets one, copied from the salt file.
*   **Append-only check:** before writing, the new log must start with every earlier commit and reveal unchanged; otherwise the step fails.

The step runs in `stocks_etl.main` right after `run_paper`, in its own `try` block, only when `report.commitments.enabled` is true (read with default `False`). Any error is logged and recorded as `manifest.commitments.health = "degraded"`; the picks still publish.

### Workflow

Two steps after "Commit & push data" in `etl-stocks-cron.yml`, both only when the manifest has a `commitments` section:
1.  **Archive commitments:** poll `https://trading.oceandatagroup.ai/data/commitments.json` every 20 s for up to 10 min until it contains the run's last commit, then request `https://web.archive.org/save/<that URL>`. Any failure is a `::warning::`, never a failed job.
2.  **Commitments health:** fail the job when `manifest.commitments.health == "degraded"`, so GitHub's failure email is the alert.

### Web

*   `Signal` gains optional `booked`, `held_since`, `held_side`; the trade card renders the labels above.
*   A FAQ entry "How can I check the picks weren't changed?" links to `/data/commitments.json`, its Wayback history, and gives the recompute steps (copy `text`, append a newline and `salt`, SHA-256, compare). It says "not edited after publication", not "before the open".

## Alternatives Considered

*   **One fingerprint per pick.** Each pick checkable sooner, but needs per-pick reveal rules that can leak open picks, an ordering rule, and twice the schema. Rejected by author on 2026-12-09.
*   **Reveal when the ledger closes a row.** Reveals `missed` picks the night they are booked, while still paid; and ties verification to a ledger that rescales levels on splits. Rejected in review (critic design-r1-2, zoom-out-s8-2).
*   **Cloudflare API for visibility.** Not needed: the archive step's poll already observes the deploy. Removed with its two secrets.
*   **OpenTimestamps.** Stronger anchor; still a candidate later. Deferred.

## Implementation

| File | Change |
|---|---|
| `stocks_etl/paper.py` | Add pure `booking_status(ledger, signals)`. |
| `stocks_etl/commitments.py` | New: committed line/text, fingerprint, `commit_day`, `reveal_due`, `assert_append_only`, `run_commitments(ledger, as_of, docs_dir, cfg, now)`. |
| `stocks_etl/stocks_etl.py` | Merge `booking_status` into premium signals; call `run_commitments` in its own `try` when enabled; write `manifest.commitments`. |
| `stocks_etl/config.yaml` | `report.commitments.enabled: false`. |
| `.github/workflows/etl-stocks-cron.yml` | Archive and health steps. |
| `tests/test_commitments.py` | Golden hash; empty day; re-run no-op and supplementary seq; reveal only after `reveal_after` (including `missed`); reveal text independent of later ledger edits; salts written before the log; append-only rejects edits. |
| `tests/test_paper.py` | `booking_status` cases: booked, repeat same side, reversal, no held row. |
| `tests/test_paywall_redaction.py` | Public signals lack the three fields; the public log holds no ticker before `reveal_after`. |
| `web/src/lib/data.ts`, `web/src/components/dashboard/trade-cards.tsx`, `web/src/app/page.tsx` | Types, labels, FAQ entry. |
| `documentation/decisions/0009-commit-reveal.md` + index | Decision record. |
| `documentation/data.md`, `configuration.md`, `operations.md`, `dashboard.md`, `INTERNAL.md`, `designs/SITEMAP.md` | Document the files, switch, workflow steps, labels and module. |

## Verification

*   `python -m pytest tests -q` green.
*   `offline-repro` with `report.commitments.enabled: true`: `commitments.json` gets one commit; `check_json` passes; ledger and existing signal fields unchanged versus a run with it off.
*   `cd web && npm run lint && npm run build`.
*   After enabling in CI: one commit per trading day in the live log, the archive step reports a capture, and a hand recompute of the first reveal matches.
