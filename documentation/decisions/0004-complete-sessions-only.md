# 0004 — Use complete sessions only; re-walk paper positions from entry

- **Status:** Accepted
- **Date:** 2026-11-14

## Context
On 2026-11-13 the 07:00 UTC backup run started at 14:59 UTC, 29 minutes after the open, because GitHub delayed it. It published signals from a **partial** daily bar and marked every open paper position as checked for the whole day.

## Decision
- A daily bar is used only once its session closed at least 30 minutes ago (`etl_common/sessions.py`, using the exchange calendar for half days).
- The backup cron moved to 04:00 UTC, and the freshness guard skips runs that are already covered (`etl_common/freshness.py`).
- The paper ledger re-walks every position from its entry on every run (`paper.walk_ledger`), and closed rows are re-verified. The ledger is a pure function of stored entries and complete bars.

## Consequences
- A late or partial run can't corrupt the ledger permanently: the next run corrects it and reports the revision.
- Published numbers moved once on 2026-11-14 (listed in `INTERNAL.md`). This was not a trial.
- Enforced by `tests/test_sessions.py` and `tests/test_paper.py`.
