# 0002 — CI is the only publisher of `docs/data`

- **Status:** Accepted
- **Date:** 2026-11 (recorded 2026-11-14)

## Context
The same config on the same prices gave DSR 0.817 on Windows / Python 3.13 and 0.577 on the Linux CI runner. The paper ledger and the trial log are stateful: a local run can append rows that CI would never produce.

## Decision
Only GitHub Actions (`ubuntu-24.04`, Python 3.11) writes and commits `docs/data`. Locally generated `docs/data` is never committed. Local experiments publish into a scratch folder (`--docs-dir`) and log trials to a copy (`--trials`). Official research evaluations, such as the advisor packages, also run in CI.

## Consequences
- Every published number is reproducible from one environment, and `validation_report.json → environment` records it.
- Local and published numbers can differ; that is expected.
- Gaps (a failed run) are filled by re-running the workflow, never by a local commit.
