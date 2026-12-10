# 0011 — Mirror the paper ledger into an Alpaca paper account

- **Status:** Accepted
- **Date:** 2026-12-10

## Context
The owner wants the picks executed in a real brokerage paper account and the result shown on the site. The ledger (`stocks_etl/paper.py`) simulates fills from daily bars. An Alpaca paper account sends real orders to Alpaca's paper engine at real market prices. Its fills are still Alpaca's simulation, not exchange executions.

## Decision
- **`stocks_etl/broker.py`** runs inside the nightly ETL, after the ledger, when `report.broker.enabled` is true. It only mirrors the ledger and never decides a trade:
  - **Entry:** each pick booked for the next open becomes a market **bracket** order (take-profit limit and stop) queued overnight. Size is the ledger size × account equity / last close, rounded down to whole shares. Under 1 share, or a run past the open, means skip; the ledger misses late picks too.
  - **Exit:** the night before the exit date, the bracket legs are cancelled and a market-on-close order is queued. A position past its exit date is closed at the next open.
  - The ledger's 7 positions open on 2026-12-10 are not copied, because entering trades already running is not allowed. The account starts with the next new pick.
- **Safety:**
  - paper endpoint only;
  - orders are sent only from GitHub Actions (anywhere else is a dry run);
  - a deterministic `client_order_id` per order, so re-runs never duplicate;
  - any error goes to `manifest.broker` and the workflow health step, and never blocks the picks.
- **Publishing:**
  - `broker_summary.json` is public: equity, return, curve, position count;
  - `premium/broker_summary.json` adds positions and orders;
  - `history/broker_equity.csv` and `history/broker_fills.csv` are gated.

## Consequences
- The site shows a real brokerage paper account next to the model portfolio. Differences from the ledger (fill prices, whole-share rounding, bracket timing) become visible over time.
- Not a trial: `quant:`, the ledger and the config hash are unchanged.
- The keys are the existing `ALPACA_KEY_ID` / `ALPACA_SECRET`, which are paper keys. Real-money trading is out of scope.
