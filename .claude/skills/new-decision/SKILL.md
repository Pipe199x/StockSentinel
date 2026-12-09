---
name: new-decision
description: Write a numbered decision record in documentation/decisions/ for StockSentinel. Use for "record this decision", "write an ADR", "document why we chose X", or when a trial goes live, a fix sets a lasting rule, or an earlier decision is reversed.
---

# New decision record

## Steps

1. **Pick the next number.** List `documentation/decisions/` and add 1 to the highest `NNNN-*.md`. Never reuse or renumber.
2. **Copy** `documentation/decisions/0000-template.md` to `documentation/decisions/NNNN-short-kebab-title.md`. Use an imperative title ("Use complete sessions only").
3. **Fill it in from facts only**:
   - **Status**: `Proposed` or `Accepted`. **Date**: the absolute date (YYYY-MM-DD).
   - **Context**: the evidence (runs, incidents, numbers from `INTERNAL.md` or a measured `offline-repro`), with links to code paths.
   - **Decision**: stated so a reader can check the code against it. Include the config keys and modules.
   - **Consequences**: trade-offs; the tests that enforce it; whether it is a trial (did the config hash change?).
4. **Superseding**: if this reverses an earlier record, set the old one's status to `Superseded by NNNN` and link it from the new one. Don't delete the old record.
5. **Index it**: add a row to the table in `documentation/decisions/README.md`.
6. If a topic doc (`documentation/*.md`) now says something outdated, fix it too.

## Style
Short: about 15–30 lines. English. No speculation; if something is unknown, write "unknown" rather than guess. No AI attribution.
