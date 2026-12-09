# 0009 — Publish a fingerprint of each day's picks, reveal it after the holding period

- **Status:** Accepted
- **Date:** 2026-12-09

## Context
Pick identities are paid (decision [0008](0008-paid-dashboard-server-side-paywall.md)), so outsiders cannot check that the picks shown after the fact are the ones that were published, or that no day was dropped. The ledger also re-walks rows (decision [0004](0004-complete-sessions-only.md)), so a visitor cannot tell a correction from an edit. Design: [commit-reveal-and-repeat-labels](../designs/commit-reveal-and-repeat-labels.md), Step 1 of the reviewed [copier record](../designs/copier-record.md).

## Decision
- Each run commits one SHA-256 fingerprint covering all of that signal date's booked ledger rows (an empty day too) to the public, append-only `docs/data/commitments.json`. Text and salt are stored first in gated `history/commit_salts.csv`.
- A commitment is revealed (text and salt copied into the log) only after `reveal_after` = signal date + longest holding period + 2 sessions, the same rule for every day, so no revealed pick is still open or paid. `missed` rows follow the same rule.
- Reveals read only the stored text, never the ledger.
- After each push the workflow waits for the deploy and asks the Internet Archive for a dated copy (best effort).
- Off unless `report.commitments.enabled`. `stocks_etl/commitments.py`.

## Consequences
- Anyone can verify, after the fact, that the picks were not edited after publication. Until publishing is reliably before the open, it does not prove a pick existed before its open, and the site does not claim that.
- A pick becomes verifiable only when its whole day is revealed (about a month later).
- The log must never be edited by hand; the writer refuses to change earlier entries (`tests/test_commitments.py`).
- Not a trial: `quant:` and the config hash are unchanged, and no trade changes.
