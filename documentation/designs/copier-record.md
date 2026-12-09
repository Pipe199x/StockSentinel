# Copier record

*   **Author:** Pipe199x
*   **Status:** Proposed; Step 1 split out to [commit-reveal-and-repeat-labels](commit-reveal-and-repeat-labels.md). Steps 2-3 wait on the offline fill measurement and designs A and B
*   **Date:** 2026-12-09

--------------------------------------------------------------------------------

## Overview

The site sells daily stock picks. Behind the paywall, a paying visitor sees each pick's ticker, side, size, take-profit, stop and exit date, and can copy it in their own broker.

The copier record is a second ledger, computed every night from the same prices and the same picks. For each pick it answers two questions:
- Could a visitor have copied it in time?
- If so, what would they have earned, trading it the way a person actually can?

It also publishes a fingerprint of each pick before the market opens and reveals the pick after its trade closes. Anyone can then check that the published history was not edited after the fact.

The record is reporting only:
- It places no orders.
- It changes no ledger decision.
- It does not touch the strategy settings (`quant:`).
- It does not depend on which data vendor the pipeline uses.

## The Problem

**The ledger shows ideal execution, not what a copier gets.** The paper ledger (`stocks_etl/paper.py`, `_walk`) fills under rules no person can match exactly:
- The stop fills exactly at the stop price when the day's low touches it. A real stop order becomes a market order at that moment and fills at the next trade, often worse.
- The take-profit fills exactly at the target price when the day's high touches it.
- A pick counts as "on time" if the run *started* before the entry session's open (`_published_after_open`, `paper.py:71`). The pick only reaches the site after the ETL, the commit, the push and the Cloudflare deploy. And a person needs time to read it and place a market-on-open order before the 09:28 ET cutoff.
- The site lists every pick with a size, including picks in tickers the ledger already holds. The ledger skips those (`append_signals`, `paper.py:229-238`), so a visitor who copies "every pick on the site" trades a different set than the ledger records.

So no one, including the owner, can say how much of the ledger's result a paying visitor could have captured.

**The published history cannot be checked from outside.**
- Tickers of open picks are paid content (decision 0008). They become public only after the trade closes, through `recent_closed`.
- Nothing proves that a closed pick shown today was the pick published before that open.
- Nothing proves that no pick was silently dropped.
- The ledger re-walks every row from entry on every run (decision 0004). That is right for correctness, but it means published closed results can change, and a visitor cannot tell a correction from an edit.

**The strategy has no proven edge, and proof is years away.**
- The Deflated Sharpe is below 0.95.
- The edge test, Gate 1 (`stocks_etl/metrics.py:229`), needs about 800 independent trades. At about 8 trades a month, that is roughly 8 years.

The owner decided the product sells **transparency, not proof**. That requires two things the site does not have today:
- an honest measure of what copying costs;
- a history that outsiders can verify.

## Goals

1. **One copier row per booked pick.** Every new trade the ledger books gets a copier row in a gated history file. Repeat signals in tickers already held are labelled on the site instead (see the population decision under Open Questions). The row has a status from a closed set:
   - `copied`;
   - `missed_late` (the ledger filled it, a copier could not);
   - `missed` (the ledger missed it too);
   - `visibility_unknown`;
   - `data_missing`.

   It also records the time the pick became visible on the site. For copied picks it records the entry, the exit, the exit reason and the net return.
2. **Copyable means a person had time.** A pick is copyable only if it was visible on the live site at least **60 minutes before the 09:28 ET market-on-open cutoff** of its entry session. Visibility is measured from the deployed site, not from `published_utc`.
3. **Copier exits follow the orders a person would place:**
   - entry at the official open (market-on-open);
   - the take-profit as a resting limit order;
   - the stop as a resting stop order, filled at the first trade past the stop, not at the stop price;
   - on the exit date, a market-on-close sale.

   The copier uses the ledger's gap, dividend and cost rules unchanged, so the only differences from the ledger are the ones listed in this document.
4. **The execution verdict is computed for every copied trade.** Its formula is copier net return minus ledger net return, paired by pick. The mean and its 95% confidence interval are published continuously. It is judged once there are at least **30 closed copied trades** under the current config hash.
5. **The edge verdict stays with Gate 1.** The site states that the edge is unproven, and it shows progress toward Gate 1 next to the copier record. Neither the copier record nor Gate 0 is ever presented as proof of an edge.
6. **Every trading day is committed before the open:**
   - Each trading day, the public files carry a SHA-256 fingerprint for each of that day's picks, in an append-only public log.
   - A day with no picks gets an explicit empty commitment.
   - When a pick's trade closes, the pick and its salt are revealed in the same log, and anyone can recompute the fingerprint.
   - A missing day or a fingerprint that never gets revealed is visible in the log itself.
7. **Paid content stays paid.** No public file names the ticker, levels or size of a pick while its ledger row or copier row is pending or open. `tests/test_paywall_redaction.py` enforces this.
8. **No trade changes.** The copier code only reads the ledger and the price frame. The ledger, the signals and the config hash are byte-identical with the copier on or off, and an invariance test checks it.
9. **Vendor-independent.** It runs on the price frame and ledger the pipeline already produces: Massive today, Alpaca after design doc A. It reads no vendor directly, except the minute bars needed for stop fills, which go through one replaceable function.

## Non-Goals

*   **Placing orders.** There is no broker and no Alpaca paper account in this design. A paper broker can be added later as an audit witness, in its own design.
*   **Proving an edge**, or changing anything under `quant:`. The config hash does not move, and this is not a trial.
*   **The data source switch** (design doc A) and **punctual publishing** (design doc B). This design records late picks honestly whatever the schedule. Making picks arrive earlier is doc B's job.
*   **Market impact, borrow fees and short-sale availability.** The copier uses the ledger's flat round-trip cost (10 bps, `cost_bps`), and the site says so.
*   **Share rounding for small accounts.** Returns are per trade and do not depend on size. The equity curve uses the ledger's sizes as fractions of equity.
*   **Clearing the data licence or the legality of selling signals.** These are owner actions, tracked outside this document.
*   **Rewriting how the ledger walks positions.** The ledger stays the strategy's record; the copier record sits next to it.

## Open Questions

*   ~~**Which picks count (population).**~~ **Resolved (2026-12-09), option C.** The Elephant chose it at the author's explicit request.
    *   The copier record covers the ledger's booked rows only.
    *   The premium picks gain a `booked` flag plus the date the held position started, and the dashboard labels repeats: "already in this trade since <date>, not a new trade".
    *   Evidence: from 2026-11-11 to 2026-12-08 the site showed 31 picks and the ledger booked 8. The other 23 (74%) were daily repeats of tickers already held (HD six days in a row; also MCD, NEE, JPM).
    *   Rejected: A (same record, but the site silently invites repeat buys the record never measures); B (31 rows, with up to six stacked positions per ticker that no reasonable copier holds, and only 8 paired with the ledger).
    *   Consequence: `booked` is a new published field, so it follows the `new-published-field` skill. It is premium-only, and trades don't change.
*   ~~**Stop fill price.**~~ **Resolved (2026-12-09).** The Elephant chose this at the author's request.
    *   On a day the daily bar touches the stop, the copier reads that day's minute bars and finds the first minute that trades at or past the stop.
    *   If that minute *opened* past the stop, the fill is the minute's open. Otherwise the fill is the minute's close, but never better than the stop.
    *   Why: a stop order turns into a market order when touched and fills a moment later. The close of the trigger minute is a pessimistic, simple proxy for "a moment later". A sales record should err pessimistic, which matches the ledger's own "stop first" rule.
    *   The take-profit is a limit order, which fills only if price trades *through* the target (minute high above a long's target), not just touches it.
    *   When both barriers are touched on one day, the minute bars decide which came first.
    *   Minute bars are fetched only for touch days of copied positions, about 8 to 16 calls a month, through one replaceable function. Today that function is `MassiveClient.minute_bars` (`etl_common/massive.py:87`); doc A swaps it.
    *   If minute data is missing, the fill falls back to the ledger's price and the row is flagged `fill_model=daily_fallback`. The verdict counts these rows separately.
    *   Rejected: minute low or high (too pessimistic); the stop itself (identical to the ledger, so the comparison would measure nothing).
*   ~~**Measuring visibility time.**~~ **Resolved (2026-12-09).** The Elephant chose this at the author's request.
    *   Each nightly run asks Cloudflare's Pages deployment API (a read-only token) when the *previous* data commit finished deploying, and records that time as the picks' `visible_utc`.
    *   Copyability is judged a day late, which is fine: the entry is the next open anyway, and copier rows are recomputed every run.
    *   If the token is missing or the API fails, the status is `visibility_unknown`. Those rows are excluded from the copyable share and shown as a health warning.
    *   Rejected: polling the live site after the push (it needs a second commit to store the time, which triggers another Pages build); push time plus a fixed allowance (a guess, not a measurement).
*   ~~**Commit-reveal storage.**~~ **Resolved (2026-12-09).** The Elephant chose this at the author's request.
    *   **Public log.** `docs/data/commitments.json` is a public append-only log. The writer loads the previous version, refuses to change any earlier entry, and appends one entry per signal date. An empty list counts as an entry.
    *   **Outside witness.** After each push, the workflow asks the Internet Archive to snapshot that file (`web.archive.org/save/...`, best effort), so an outside party holds a dated copy. Visitors check it with a Wayback link and need no special software.
    *   **Fingerprint.** It is SHA-256 of the UTF-8 text `v1|signal_date|ticker|side|tp|sl|exit_by|size|salt`, with fixed decimals. The salt is 16 random bytes.
    *   **Salts until the reveal.** Salts are kept in gated `docs/data/history/commit_salts.csv`. Paying visitors can already see open picks, so the salt reveals nothing new to them.
    *   **Reveal.** When the ledger row closes or is missed, its fields and salt are added to the log.
    *   Rejected: the site alone (the owner could rewrite it, so it proves nothing); OpenTimestamps (a stronger anchor, but visitors can't check it without a tool; listed under Future Improvements).
*   ~~**Back-fill.**~~ **Resolved (2026-12-09).** The Elephant decided this as a mechanical choice: the copier record starts on a declared `copier.start_date`. Earlier rows have no visibility time, so their copyability can't be judged.

## Critical User Journeys (CUJs)

### CUJ 1: A paying visitor copies a new pick

*   **Given**: The nightly run booked a new ledger row for MCD (signal date Tuesday). The data commit finished deploying at 22:10 UTC Tuesday.
*   **When**: The visitor opens the premium dashboard on Tuesday evening.
*   **Then**: The pick card shows "New trade. Place a market-on-open buy before 09:28 ET Wednesday, then a take-profit at X and a stop at Y, and sell at the close on <exit date>." On Wednesday night the copier record shows the row as `copied`, entered at Wednesday's official open.

### CUJ 2: A visitor sees a repeat signal

*   **Given**: HD has been held since 11-12, and the model still likes it on 11-13.
*   **When**: The visitor opens the dashboard.
*   **Then**: The HD card says "Already in this trade since 11-12. Not a new trade." No copier row is created for it.

### CUJ 3: A pick reaches the site too late

*   **Given**: A delayed run deployed at 13:50 UTC Wednesday. Wednesday's market-on-open cutoff is 14:28 UTC, so the deploy landed 38 minutes before it.
*   **When**: The next nightly run builds the copier record.
*   **Then**: The row is `missed_late`. The ledger may still have filled it at the open; the copier did not. The copyable share drops, and the public summary shows the count.

### CUJ 4: Anyone verifies a closed pick

*   **Given**: On 11-16 the public log held two fingerprints. Both trades have closed, and the log now shows their fields and salts.
*   **When**: Anyone recomputes SHA-256 of the revealed text and compares it with the fingerprint in the Wayback copy dated 11-16.
*   **Then**: The fingerprints match, so the pick existed before its open and was not changed. If a fingerprint never gets revealed, that is visible too.

### CUJ 5: The owner reads the verdicts

*   **Given**: 31 closed copied trades under the current config hash.
*   **When**: The owner opens the copier summary.
*   **Then**: It shows the execution verdict: mean copier-minus-ledger return per trade, the 95% interval, n, and how many rows fell back to daily fills. Next to it is Gate 1 progress ("n of about 800 trades"), and the line "the edge is not proven".

## Technical Plan (Architecture)

The copier record is a **reporting stage** that runs after the ledger has made today's decisions. It reads three inputs and writes four outputs. It never writes to the ledger, the signals or anything under `quant:`.

```text
                 nightly ETL (stocks_etl.main)
                              |
     prices frame ----> run_paper (UNCHANGED) ----> ledger rows, signals
          |                                              |
          |       +--------------------------------------+
          v       v
   +--------------------------------------------------------------+
   |  copier stage (new, read-only; off unless copier.enabled)    |
   |                                                              |
   |  visibility  <- Cloudflare Pages API (previous data commit)  |
   |  copyable()  -> copied | missed_late | missed |              |
   |                 visibility_unknown | data_missing            |
   |  copier_walk() = ledger walk rules, except:                  |
   |     - stop: minute-bar fill (cached once per touch day)      |
   |     - take-profit: needs a trade through the target          |
   |     - both touched: minute order decides                     |
   |  execution_verdict(): paired copier - ledger, CI, n          |
   |  commitments: commit today, reveal closed, append-only check |
   +--------------------------------------------------------------+
          |                 |                 |                |
          v                 v                 v                v
   history/            premium/ +        commitments.json   manifest.copier
   copier_trades.csv   public copier_    (public log)       (health, counts,
   commit_salts.csv    summary.json                          trigger)
   copier_minute_fills.csv (cache)
          |
   workflow, after push: Wayback snapshot of commitments.json (best effort)
```

**Where it runs.** Inside `stocks_etl.main`, after `run_paper` and before the publish calls (`stocks_etl/stocks_etl.py:257-283`).
- It is wrapped so that any exception is logged and recorded in `manifest.copier.health`, and never stops the picks from publishing.
- It is controlled by a new top-level `copier:` block in `stocks_etl/config.yaml`, outside `quant:`, with `enabled: false` by default. Under the AGENTS.md rule it gets an invariance test.

**The copier walk is a sibling of `_walk`, not a fork of the ledger.**
- `copier_walk` takes a ledger row (entry date, side, take-profit, stop, exit date) and the same daily bars.
- It applies the same rules: entry at the open, a gap past a barrier fills at the open, dividends via `div_cash`, the time exit at the close, and the same `cost_bps`.
- Only the three listed points differ. The copier calls the ledger's own `paper._walk` through one new optional argument, `intraday`, so no rule is copied and a future change to the ledger's rules flows into the copier automatically.
- With `intraday=None`, the ledger's default, `_walk` behaves byte-for-byte as today. The parity and paper tests guard this.

**Minute fills are cached, because they never change.** A minute bar for a past day is final. The first time a copied position's daily bar touches a barrier, the stage fetches that day's minute bars, computes the fill, and appends one row to gated `history/copier_minute_fills.csv`, keyed by ticker, date, side, take-profit and stop. Every later run re-walks from that cache, so the record stays a pure function of its inputs (decision 0004 spirit) with no repeat API calls.

**Visibility is measured one run later.**
- The stage finds the previous data commit: the last commit that changed `docs/data/premium/signals_latest.json`.
- It asks the Cloudflare Pages API for the first successful production deployment of that commit or a later one, and stores its end time as `visible_utc` for that signal date in `history/copier_trades.csv`.
- Copyable means `visible_utc` is at or before the 09:28 ET cutoff of the entry session, minus 60 minutes. The open comes from `etl_common/sessions.session_open_utc`, so daylight saving time and half days are handled.

**Population and labels (decision C).**
- The copier covers booked ledger rows from `copier.start_date` on.
- Premium `signals_latest.json` gains `booked` (true or false) and `held_since` (a date or null). The public copy keeps neither, because they would reveal held positions by elimination.
- The dashboard renders "already in this trade since <date>" for unbooked picks.

**Commit-reveal.**
- At publish time, each booked row of today's signal date gets a salt, kept in gated `commit_salts.csv`, and a fingerprint, added to `commitments.json`.
- When a row is closed or missed, its revealed fields and salt are added to its entry.
- Before writing, the writer checks that every earlier entry is unchanged, and fails the copier stage if not. Picks still publish, and the health flag turns red.

**The verdict.**
- `execution_verdict` pairs each closed copied row with its ledger twin under the current config hash. It reports the mean difference in net return, its 95% interval, n, and the number of `daily_fallback` fills.
- Its status is "collecting" below 30 trades and "judged" from 30 on.
- Gate 1 progress is read from the existing `metrics.gate1` output; it is not recomputed.

**Public and premium split.**
- Public: the copier summary has counts by status, the copyable share, the verdict numbers, Gate 1 progress, and the equity curve. It has no tickers.
- Premium: full rows.
- `commitments.json` is public by design. It reveals tickers only for closed or missed rows, which is already the policy for `recent_closed`.

**Workflow.** Two additions to `.github/workflows/etl-stocks-cron.yml`, which the owner approves with this design:
- Read-only Cloudflare secrets for the ETL step.
- A best-effort step after the push that asks the Internet Archive to snapshot `https://trading.oceandatagroup.ai/data/commitments.json`.

**Health.** `manifest.copier` holds:
- the last run;
- counts by status;
- the number of `visibility_unknown` rows;
- the number of `daily_fallback` fills;
- the append-only check result.

A degraded health state fails a final workflow step after publishing, so GitHub's failure email becomes the alert.

The Wayback step runs after the push, so it can't write to the manifest. A failed snapshot shows as a warning annotation on the run, not a failure, because the Internet Archive is often slow or down.

## Alternatives Considered

### Alternative A: an Alpaca paper broker as the record

*   **Pros**: Real orders through a real broker API, which allows a "broker-verified" label. It also rehearses a later real-money step.
*   **Cons**: Alpaca paper fills are themselves a simulation, so the label claims more than the evidence supports. It needs the order lifecycle the Goldfish review found unworkable with one nightly run:
    *   barriers unprotected on the entry day;
    *   cancel-then-market-on-close races that can open an accidental short;
    *   broker runs cancelled silently in the shared `publish-data` concurrency group.

    It also adds trading keys, a separate workflow, and reconciliation against order history.
*   **Reason for Rejection**: Rejected by author (brainstorm decision 1 (b), 2026-12-09). Fills derived from market data measure the same copier effects with no keys and no orders. A paper broker can be added later as an audit witness in its own design.

### Alternative B: no copier fills, only a copyable flag and cost sensitivity

*   **Pros**: The smallest change. It adds a `copyable` flag to ledger rows and the expected return per trade at 1x, 2x and 4x `cost_bps`. It needs no minute data and no new outputs beyond a report block.
*   **Cons**: It measures nothing about how stops and limits actually fill, so the "execution verdict" would cover only missed picks and a cost guess.
*   **Reason for Rejection**: Rejected by author (brainstorm decision 1). The owner wants the record to show what a copier would have earned, which needs per-trade copier fills.

### Alternative C: a record of the ledger's ideal execution

*   **Pros**: It already exists (`paper_summary.json`), so there is nothing to build.
*   **Cons**: It counts a pick as on time when the run started before the open, fills stops exactly at the stop price, and fills take-profits on a touch. A visitor can match none of these exactly.
*   **Reason for Rejection**: Rejected by author (brainstorm, 2026-12-09). The record must show what a paying visitor would have earned. The ledger stays as the strategy's record; the copier sits beside it.

### Alternative D: other populations (every pick on the site, or ledger rows without labels)

*   **Pros**: "Every pick" matches the literal wording of copying the site. "Ledger rows without labels" needs no site change.
*   **Cons**: 23 of the 31 picks shown from 2026-11-11 to 2026-12-08 were repeats of tickers already held.
    *   Counting them would stack up to six positions per ticker that no reasonable copier holds, and only 8 rows would pair with the ledger.
    *   Leaving the site unlabelled keeps inviting repeat buys that the record never measures.
*   **Reason for Rejection**: Rejected by author. The Elephant decided this at the author's request: option C (booked rows plus repeat labels) was chosen.

### Alternative E: other stop-fill models

*   **Pros**: Filling at the stop price needs no minute data. Filling at the minute low (for a long) is the most pessimistic bound.
*   **Cons**: The stop price is identical to the ledger, so the paired difference would be zero by construction. The minute low assumes the worst price of the minute on every stop, which overstates the cost.
*   **Reason for Rejection**: Rejected by author. The Elephant decided this at the author's request: the close of the first minute that trades past the stop, never better than the stop.

### Alternative F: other ways to measure visibility

*   **Pros**: Polling the live site after the push measures exactly what a visitor sees. Push time plus a fixed allowance needs no credentials.
*   **Cons**: Polling needs a second commit to store its result, which triggers another Pages build every night. A fixed allowance is a guess, not a measurement.
*   **Reason for Rejection**: Rejected by author. The Elephant decided this at the author's request: the Cloudflare Pages deployment API, read one run later.

### Alternative G: other ways to make the history verifiable

*   **Pros**:
    *   The site alone is the simplest.
    *   OpenTimestamps anchors each fingerprint in a public blockchain, the strongest proof.
    *   Revealing picks after close without fingerprints matches today's `recent_closed`.
    *   Aggregates-only reveals nothing.
*   **Cons**:
    *   The owner controls the site, so a log only on the site proves nothing to outsiders.
    *   OpenTimestamps needs a command-line tool that most visitors won't run.
    *   Reveal without a fingerprint cannot show a pick existed before its open.
    *   Aggregates-only gives outsiders nothing to check.
*   **Reason for Rejection**: Rejected by author:
    *   commit-reveal was chosen in brainstorm decision 8;
    *   the Elephant chose the public append-only log plus an Internet Archive witness at the author's request;
    *   OpenTimestamps is kept under Future Improvements.

### Alternative H: Gate 0 at 30 trades as the strategy verdict

*   **Pros**: The code already exists (`paper.gate0`). It gives an answer in about 4 months.
*   **Cons**: Gate 0 is a consistency check, not an edge test. With zero edge it passes about half the time at 30 trades. Presenting it as a verdict would break REVIEW_CRITERIA section 6.
*   **Reason for Rejection**: Rejected by author (brainstorm decision 5). The verdict is split: execution at 30 copied trades, and the edge stays with Gate 1. More trades per month (a `quant:` trial) and no sales until Gate 1 (years) were also rejected.

### Alternative I: running the copier in its own workflow

*   **Pros**: Its failures are fully isolated from the ETL, and it has its own schedule.
*   **Cons**: It needs another checkout, install and commit on `main`, which means more Actions minutes, another Pages build, and another member of the `publish-data` concurrency group. The Goldfish review asked for isolation because of broker keys and orders, and this design has neither.
*   **Reason for Rejection**: Rejected by author. The Elephant decided this at the author's request: a read-only stage inside `stocks_etl.main`, wrapped so it can never block publishing.

## Non-Functional Requirements

*   **Security and privacy.** There is one new secret: a Cloudflare API token limited to reading Pages deployments of this project. It is stored as a GitHub Actions secret, read from the environment only, and never logged. Salts and full copier rows sit only under gated paths, and the redaction test enforces it.
*   **Performance and cost.** The copier makes about 8 to 16 minute-bar calls a month (cached), plus one Cloudflare call and one Internet Archive call per run. It adds seconds to the job, and it adds no workflow runs or Pages builds.
*   **Rollout and rollback.**
    *   `copier.enabled: false` by default. Turning it on is a config change outside `quant:`, so the hash does not move.
    *   Rollback means setting it back to false. The gated history files and `commitments.json` stay as an append-only record.
    *   The start date is declared in config before the first enabled run.

### Future Improvements

*   **OpenTimestamps anchor.** Add a blockchain timestamp for each day's fingerprints, for visitors who want proof that doesn't depend on the Internet Archive.
*   **Alpaca paper witness.** Add a paper account that places the copier's orders, as a cross-check of the market-data fills, in its own design.
*   **Back-filled copier history.** Run `copier_walk` through the 24-month replay (`research/replay/`) to estimate the copier gap before live data accumulates. It must be labelled as replay, not live.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Work happens on a branch off `main` (for example `feat/copier-record`). The current local branch `web/hide-method` carries unrelated uncommitted work and must not be mixed in. Everything below ships with `copier.enabled: false`. Turning it on is a separate one-line config PR that also sets `copier.start_date`.

### Target Files to Create/Modify

#### 1. `stocks_etl/paper.py` (Modify)

*   **Type / Scope**: Python, the ledger walk.
*   **Proposed Changes**: Add one optional parameter to `_walk(row, bars, cost, intraday=None)`.
    *   When `intraday` is given and the day's bar touches a barrier (the existing `hit_tp` / `hit_sl` tests, on any day including the entry day, after the open-gap checks), call `intraday(row, day, side, tp, sl)`. It returns one of:
        *   `(price, reason, "minute")`, which is used as the exit;
        *   `(None, None, "minute")`, meaning no fill that day, so the walk continues;
        *   `None`, meaning no minute data, so the existing daily rule is used and the row is marked `fill_model="daily_fallback"`.
    *   `walk_ledger`, `update_ledger` and `run_day` do not pass the parameter, so ledger output is unchanged.
    *   Also add `fill_model` to the outcome dict only when `intraday` is given, so `paper_trades.csv` columns stay unchanged.
*   **Why**: It shares every gap, dividend, time-exit and cost rule with the copier without copying code.

#### 2. `stocks_etl/copier.py` (Create)

*   **Type / Scope**: Python, a pure reporting module (no network except through injected callables).
*   **Proposed Changes**:
    *   `entry_cutoff_utc(signal_date, cal) -> Timestamp`: the open of `next_session(signal_date)` (`etl_common/sessions.py`) minus 2 minutes, which is 09:28 ET.
    *   `copyable(visible_utc, signal_date, window_min, cal) -> bool | None`: true if `visible_utc <= cutoff - window_min`; `None` if `visible_utc` is unknown.
    *   `minute_resolver(fills_cache, fetch_minutes, budget) -> callable`: returns the `intraday` hook for `_walk`.
        *   **Cache first.** It looks up `(ticker, date, side, tp, sl)` in the cache.
        *   **Fetch on a miss.** On a miss, while the budget allows, it calls `fetch_minutes(ticker, date)` and stores the result in the cache.
        *   **Stop rule.** For a long, the stop triggers at the first minute with `low <= sl`. If that minute's `open < sl`, the fill is the open. Otherwise it is `min(sl, close)`. Shorts mirror this.
        *   **Take-profit rule.** For a long, it needs the first minute with `high > tp`, strictly above. The fill is `tp`.
        *   **Both touched.** When both barriers are touched, the earlier minute wins. If both happen in the same minute, the stop wins, matching the ledger's conservatism.
        *   **No data or no budget.** If there are no bars or the budget is spent, it returns `None`.
    *   `build_copier(ledger, prices, visibility, fills_cache, fetch_minutes, cfg, now_utc) -> (rows_df, new_cache_rows, health)`:
        *   It takes ledger rows with `signal_date >= copier.start_date`.
        *   It assigns the status: `missed` if the ledger missed the row; `visibility_unknown` if visibility is missing; `missed_late` if the row was not copyable; `data_missing` if there are no bars after the signal date; otherwise `copied`, walked with `paper._walk(..., intraday=resolver)`.
        *   For `copied` rows it records entry, exit, reason, `ret_net`, `fill_model`, `ledger_ret_net` and `diff = ret_net - ledger_ret_net`.
    *   `execution_verdict(rows, config_hash, min_trades) -> dict`: covers closed `copied` rows of the current hash. It returns n, the mean diff, the 95% CI from a t interval on the paired diffs, `n_daily_fallback`, and status `collecting` (n < min_trades) or `judged`.
    *   `summarize(rows, verdict, gate1, as_of) -> dict`: counts by status, `copyable_share = copied / (copied + missed_late)`, the verdict, Gate 1 progress copied from `paper["gate1"]`, and a copier equity curve built from ledger sizes.
    *   `redact_copier(summary) -> dict`: drops per-row lists and every ticker, level and size.
*   **Why**: All copier logic sits in one module of pure, testable functions.

#### 3. `stocks_etl/commitments.py` (Create)

*   **Type / Scope**: Python, the commit-reveal log.
*   **Proposed Changes**:
    *   `TEXT_V1 = "v1|{signal_date}|{ticker}|{side:+d}|{tp:.4f}|{sl:.4f}|{exit_by}|{size:.6f}|{salt}"`.
    *   `new_salt()` returns 32 hex characters from `secrets.token_hex(16)`.
    *   `fingerprint(row, salt)` returns the hex of SHA-256 over the UTF-8 text.
    *   The log schema is `{"version": 1, "commits": [...], "reveals": [...]}`. Both lists are append-only.
        *   **Commit entry:** `{signal_date, committed_utc, n, fingerprints}`. A day with no booked picks gets `n: 0`.
        *   **Reveal entry:** `{fingerprint, signal_date, ticker, side, tp, sl, exit_by, size, salt, status, revealed_utc}`.
    *   `commit_day(log, salts, as_of, booked_rows, now)` adds one commit entry if none exists for `as_of`, so re-runs are no-ops. It also adds salt rows.
    *   `reveal_closed(log, salts, ledger, now)` adds reveal entries for closed or missed rows not yet revealed.
    *   `assert_append_only(old, new)` raises if any earlier commit or reveal changed or disappeared.
*   **Why**: It is the verifiable history (brainstorm decision 8).

#### 4. `etl_common/visibility.py` (Create)

*   **Type / Scope**: Python, a read-only Cloudflare Pages client.
*   **Proposed Changes**:
    *   `pages_deployments(account_id, project, token, timeout=20) -> list[dict] | None`:
        *   It calls `GET https://api.cloudflare.com/client/v4/accounts/{account_id}/pages/projects/{project}/deployments`, with the token sent only as a header.
        *   It returns `None` on any error and never raises.
    *   `visible_utc(deployments, since_utc) -> str | None`:
        *   It finds the first production deployment whose `deployment_trigger.metadata.commit_message` starts with `"data: stocks"` and that was created at or after `since_utc`.
        *   It returns the earliest `latest_stage.ended_on` among successful production deployments created at or after that one.
    *   The caller passes `since_utc` = the previous run's `manifest.stocks.last_updated_utc`, read before this run overwrites it.
*   **Why**: It measures when picks actually reached the site. Keeping it as a separate module keeps the vendor call out of `copier.py`.

#### 5. `stocks_etl/stocks_etl.py` (Modify)

*   **Type / Scope**: Python, the daily entry point.
*   **Proposed Changes**: After `run_paper` (line 257) and before the publish calls, if `cfg["copier"]["enabled"]`, call a new `run_copier(...)` inside `try/except Exception`.
    *   **On error:** log it, set `manifest.copier.health = "degraded"` with the error class, and continue publishing.
    *   **What `run_copier` does:**
        1. It reads the previous `last_updated_utc` from the manifest. It looks up visibility for the previous signal date and appends it to `history/copier_visibility.csv`.
        2. It loads `history/copier_minute_fills.csv`, builds the copier with `fetch_minutes` bound to `MassiveClient.minute_bars` (`etl_common/massive.py:87`). The budget is `copier.minute_fetch_budget` calls and `copier.minute_time_budget_s` seconds, measured with `time.monotonic`. It appends the new cache rows.
        3. It writes `history/copier_trades.csv`, a full rewrite since it is a pure function of its inputs.
        4. It runs `commit_day` and `reveal_closed`, then `assert_append_only` against the file on disk. It writes `commitments.json` and `history/commit_salts.csv`.
        5. It writes `copier_summary.json` through `write_public_and_premium(..., redact_copier)`.
        6. It writes `update_manifest(..., "copier", {...health, counts, last_run})`.
    *   Also annotate the premium signals with `booked` and `held_since` (item 6) before `write_public_and_premium` (line 270).
    *   Nothing here runs when the copier is disabled.
*   **Why**: This is the single wiring point, and it never blocks the picks.

#### 6. `stocks_etl/publish_json.py` (Modify)

*   **Type / Scope**: Python, the publishers.
*   **Proposed Changes**:
    *   `annotate_booked(records, ledger, cal) -> list`: sets `booked=True` when `(ticker, as_of)` has a ledger row, else `False` with `held_since` = the `entry_date` (or `signal_date` if pending) of that ticker's open or pending row. For every record it also sets:
        *   `entry_session = next_session(as_of)`;
        *   `opg_cutoff_utc = session_open_utc(entry_session) - 2 min`.

        Both come from `etl_common/sessions.py`, which knows holidays and DST.
    *   `PUBLIC_PICK_FIELDS` stays unchanged, so the four new fields never reach the public file.
    *   Add `write_commitments(log, path)` (a strict JSON writer via `write_json`) and `write_history_csv(df, path)`.
*   **Why**: It implements decision C and the new outputs through the existing paywall split.

#### 7. `stocks_etl/config.yaml` (Modify)

*   **Type / Scope**: Config, a new top-level block **outside `quant:`**.
*   **Proposed Changes**:
    ```yaml
    copier:
      enabled: false
      start_date: null            # set in the enabling PR, a future trading day
      copy_window_min: 60
      min_trades_verdict: 30
      minute_fetch_budget: 20     # minute-bar calls per run
      minute_time_budget_s: 120
      pages_project: ""           # Cloudflare Pages project name, set by the owner
      site_url: "https://trading.oceandatagroup.ai"
    ```
*   **Why**: Off by default. The config hash is untouched (`validation.py:134` hashes `quant:` only).

#### 8. `.github/workflows/etl-stocks-cron.yml` (Modify)

*   **Type / Scope**: CI. The owner approves this design, which covers the change.
*   **Proposed Changes**:
    *   Add `CF_PAGES_TOKEN: ${{ secrets.CF_PAGES_TOKEN }}` and `CF_ACCOUNT_ID: ${{ secrets.CF_ACCOUNT_ID }}` to the ETL step's `env`.
    *   After "Commit & push data", add an "Archive commitments" step. It runs `curl -s -m 60 -o /dev/null -w '%{http_code}'` against `https://web.archive.org/save/<site>/data/commitments.json` and emits `::warning::` on anything other than 200 or 302. Exit code 0 always.
    *   Add a final "Copier health" step that runs `python -m stocks_etl.copier_health docs/data/manifest.json` and exits 1 when `copier.health == "degraded"`.
*   **Why**: The secrets are needed for visibility, the archive step provides the outside witness, and the health step turns a degraded copier into GitHub's failure email.

#### 9. `stocks_etl/copier_health.py` (Create)

*   **Type / Scope**: Python, a tiny CLI that uses the standard library only.
*   **Proposed Changes**: It reads the manifest, prints the copier health and counts, and exits 1 if degraded. It exits 0 when the copier section is absent (disabled).
*   **Why**: Workflow logic stays testable Python instead of inline shell.

#### 10. `tests/test_copier.py` (Create)

*   **Type / Scope**: Unit tests, with no network (fake `fetch_minutes`).
*   **Proposed Changes**: Cases:
    *   **Copyability:** exactly 60 minutes before the cutoff is copyable, one minute later is not; a DST-switch week and a half day give the right cutoffs; unknown visibility gives `visibility_unknown`.
    *   **Walk without touches:** with no barrier touch, the copier equals the ledger exactly; open gaps and `entry_gap` equal the ledger; the time exit equals the ledger close; dividends equal `div_cash`.
    *   **Stop and take-profit fills:** the stop minute closes below the stop, so the fill is the close; the minute opened past the stop, so the fill is the open; the fill is never better than the stop; a touched-but-not-traded-through take-profit gives no fill and the walk continues; with both touched, the minute order decides; with both in the same minute, the stop wins; a short side mirrors all of this.
    *   **Missing data and budget:** no minute data gives `daily_fallback` equal to the ledger price; once the budget is exhausted, later rows fall back and are retried next run (the cache grows).
    *   **Verdict and dates:** the verdict math on a fixture is checked; `collecting` below 30, `judged` at 30; other config hashes are excluded; the `start_date` filter is applied.
*   **Why**: It locks every copier rule.

#### 11. `tests/test_commitments.py` (Create)

*   **Type / Scope**: Unit tests.
*   **Proposed Changes**:
    *   A golden SHA-256 for a fixed row and salt; the exact v1 text.
    *   An empty day gives `n: 0`.
    *   A re-run of the same day is a no-op.
    *   A reveal recomputes to the committed fingerprint.
    *   `assert_append_only` rejects an edited commit, a removed reveal, and reordered entries.
    *   Salts never appear in `commitments.json` before the reveal.
*   **Why**: The proof only works if these hold.

#### 12. `tests/test_visibility.py` (Create)

*   **Type / Scope**: Unit tests with a recorded deployments JSON fixture.
*   **Proposed Changes**:
    *   It picks the first successful production deployment at or after the data commit.
    *   It skips failed and preview deployments.
    *   A superseded data deployment resolves to the next successful one.
    *   An API error or bad JSON returns `None` without raising.
*   **Why**: Visibility drives copyability.

#### 13. `tests/test_reporting_invariance.py` (Modify)

*   **Type / Scope**: Invariance test.
*   **Proposed Changes**: Run the pipeline on the existing fixture with `copier.enabled` false and then true, with a fake minute fetcher and fake visibility. Assert that `paper_trades.csv`, the signals (ignoring `booked`, `held_since`, `entry_session`, `opg_cutoff_utc`), `paper_summary.json` and the config hash are identical.
*   **Why**: The AGENTS.md rule for new options, and the "never changes a trade" goal.

#### 14. `tests/test_paywall_redaction.py` (Modify)

*   **Type / Scope**: Paywall test.
*   **Proposed Changes**:
    *   The public `copier_summary.json` has no ticker, tp, sl, size or per-row list.
    *   The public `signals_latest.json` has none of `booked`, `held_since`, `entry_session` or `opg_cutoff_utc`.
    *   `commitments.json` reveals only closed or missed rows.
    *   `copier_trades.csv`, `commit_salts.csv`, `copier_minute_fills.csv` and `copier_visibility.csv` are written under `history/` (gated by `functions/data/_middleware.ts:10`).
*   **Why**: Decision 0008.

#### 15. `tests/test_copier_health.py` (Create)

*   **Type / Scope**: Unit test.
*   **Proposed Changes**: Exit codes for healthy, degraded and absent sections.
*   **Why**: It is the alert path.

#### 16. `web/src/lib/data.ts` (Modify)

*   **Type / Scope**: TypeScript types and the loader. Read `web/AGENTS.md` first (Next 16).
*   **Proposed Changes**:
    *   `Signal` gains `booked?: boolean; held_since?: string | null`.
    *   Add the types `CopierSummary` and `Commitments`.
    *   `useDashboard` loads `premium/copier_summary.json`, falls back to `copier_summary.json`, and loads the public `commitments.json`.
    *   All new fields are optional, so older JSON still renders.
*   **Why**: The dashboard reads the new files.

#### 17. `web/src/components/dashboard/trade-cards.tsx` (Modify)

*   **Type / Scope**: React component.
*   **Proposed Changes**:
    *   For `booked === false`, show "Already in this trade since <held_since>. Not a new trade" and hide the copy instructions.
    *   For booked picks, show the copy plan: "Market-on-open buy/sell before 09:28 ET <entry_session>; take-profit <tp>; stop <sl>; sell at the close on <exit date>". `entry_session` and `opg_cutoff_utc` come from Python (item 6), so holidays and DST are correct. The browser formats the cutoff in the visitor's local time as well as ET.
    *   Both sit behind the existing `Locked` paywall component.
*   **Why**: Decision C and the visitor copy plan (Goldfish Major 12).

#### 18. `web/src/components/dashboard/copier-record.tsx` (Create)

*   **Type / Scope**: React panel.
*   **Proposed Changes**:
    *   It shows the copyable share, counts by status, and the execution verdict (mean difference, 95% interval, n, daily-fallback count, collecting or judged).
    *   It always shows the line: "This measures the cost of copying, not whether the strategy has an edge. The edge is unproven."
    *   It links to the Gate 1 progress already rendered in `track-record.tsx:225-228`.
    *   It has a "Verify a pick" box: a link to `/data/commitments.json`, a link to its Wayback history, and three steps for recomputing a fingerprint.
    *   Formatting uses `web/src/lib/format.ts`.
*   **Why**: The visible product.

#### 19. `web/src/app/page.tsx` (Modify)

*   **Type / Scope**: Page layout and FAQ.
*   **Proposed Changes**:
    *   Mount `CopierRecord` after `TrackRecord`.
    *   Replace the FAQ text "buys at the next day's open" with the copier rules.
    *   Add a FAQ entry "How can I check the picks weren't changed?".
    *   Keep "not a recommendation" (line 142).
*   **Why**: Visitors must be told the rules the record measures.

#### 20. `documentation/decisions/0009-copier-record-and-commit-reveal.md` (Create), plus `documentation/decisions/README.md` (Modify)

*   **Type / Scope**: Decision record.
*   **Proposed Changes**:
    *   **Copier record:** fills derived from market data, decision C population, and the three fill and visibility rules.
    *   **Verdict:** the split verdict.
    *   **Commit-reveal:** with the Internet Archive as witness.
    *   **Scope:** reporting only, not a trial.
    *   Add it to the index.
*   **Why**: These choices shape the product for years.

#### 21. `documentation/paper-trading.md`, `documentation/data.md`, `documentation/configuration.md`, `documentation/operations.md`, `documentation/dashboard.md` (Modify)

*   **Type / Scope**: Docs.
*   **Proposed Changes**:
    *   **paper-trading:** a "Copier record" section and the `_walk(intraday=...)` hook.
    *   **data:** add `commitments.json`, `copier_summary.json` (public and premium), the four new `history/` files, and `booked`/`held_since` to the file table.
    *   **configuration:** the `copier:` block, which is not a trial.
    *   **operations:**
        *   the two Cloudflare secrets, with the token scoped to read Pages deployments of one project and its expiry date recorded;
        *   the archive and health steps;
        *   runbook rows: token expired → `visibility_unknown`; no minute data → `daily_fallback`; append-only failure → investigate, never hand-edit `commitments.json`.
    *   **dashboard:** the new panel and labels.
*   **Why**: Docs follow behaviour (the `ship-pr` rule).

#### 22. `INTERNAL.md` (Modify)

*   **Type / Scope**: Internal notes, the Architecture module list (near line 50).
*   **Proposed Changes**: Add `copier.py`, `commitments.py`, `copier_health.py` and `etl_common/visibility.py` with one line each. No "numbers moved" entry: nothing published changes while the copier is disabled.
*   **Why**: Keeps the module map current.

#### 23. `documentation/designs/copier-record.md` (Create) and `documentation/designs/SITEMAP.md` (Modify)

*   **Type / Scope**: This design, finalized.
*   **Proposed Changes**: The final copy of this draft, and a sitemap row.
*   **Why**: EGM finalization; specs live in `documentation/designs/`, never `docs/designs/`.

**Files deliberately not changed:**
*   `etl_common/massive.py`: `minute_bars` already exists.
*   `functions/data/_middleware.ts`: `history/` is already gated, and `commitments.json` is meant to be public.
*   `.env.example`: the Cloudflare secrets are CI-only, and local runs leave the copier off.
*   Everything under `quant:`.

### Verification Plan

*   **Unit tests**: `python -m pytest tests -q`, all green, including the five new or extended test files and the unchanged parity tests (`test_portfolio_parity.py`, `test_paper.py`, `test_live_barrier.py`).
*   **Strict JSON**: `python -m etl_common.check_json docs/data` on an `offline-repro` output with `copier.enabled: true`. Offline, the statuses are `visibility_unknown` and `daily_fallback`, which is expected.
*   **Invariance by diff**: run `offline-repro` twice, with the copier off and on, into two scratch folders. `paper_trades.csv`, `paper_summary.json` and `manifest.stocks.config_hash` must be byte-identical.
*   **Web**: `cd web && npm run lint && npm run build`. Then `npm run dev` with the scratch JSON copied into `web/public/data`, to view the panel, the repeat labels and the copy plan, both locked and unlocked.
*   **First live week (after the enabling PR)**:
    *   Each run's `manifest.copier.health` is "ok".
    *   `copier_visibility.csv` gains one row per run, with a deploy time after the push.
    *   `commitments.json` gains one commit per trading day.
    *   The Wayback step shows 200 or 302 on most days.
    *   One manual fingerprint recomputation from a revealed row matches.

--------------------------------------------------------------------------------

