# Design specs (sitemap)

Approved design specs for StockSentinel, written and reviewed with the Elephant-Goldfish Model (EGM) plugin. This folder is the EGM design directory. The EGM default, `docs/designs/`, must not be used: `docs/` is the served dashboard and `npm run publish:docs` wipes it.

- Review criteria (pass them to every review): [REVIEW_CRITERIA.md](REVIEW_CRITERIA.md)
- Workflow: see "Design specs (EGM)" in [`../../AGENTS.md`](../../AGENTS.md)

| Spec | Status | Date | Related decision |
|---|---|---|---|
| [Alpaca data source](alpaca-data-source.md): prices, dividends and news from Alpaca | Approved | 2026-12-10 | [0010](../decisions/0010-alpaca-data-source.md) |
| [Commit-reveal and repeat labels](commit-reveal-and-repeat-labels.md): Step 1 of the copier record | Approved | 2026-12-09 | [0009](../decisions/0009-commit-reveal.md) |
| [Copier record](copier-record.md): what a paying visitor who copies each pick would have earned, plus commit-reveal of picks (reporting only, not a trial). Author: Pipe199x | Proposed; reviewed 2026-12-09, findings open in `.dev/egm/` | 2026-12-09 | 0009 (to be written; see 0008) |
