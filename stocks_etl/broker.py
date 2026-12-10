"""Alpaca paper account that mirrors the paper ledger (decision 0011). It never decides a trade.

Each nightly run, after the ledger has booked today's picks:
  - entry: a pick booked for the next open becomes a market bracket order (take-profit limit +
    stop) queued overnight, so it fills at the open with both exits already live;
  - time exit: the night before a position's exit date, its bracket legs are cancelled and a
    market-on-close order is queued; a position past its exit date is closed at the next open;
  - the account's equity, positions and fills are published (tickers only in premium/history).

Safety: paper endpoint only; orders are sent only from GitHub Actions (or BROKER_ALLOW_LOCAL=1),
otherwise the run is a dry run. Every order has a deterministic client_order_id, so re-runs never
duplicate. Any failure is reported in manifest.broker and never blocks the picks.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

from etl_common.sessions import next_session, session_open_utc

PAPER_URL = "https://paper-api.alpaca.markets"
START_EQUITY = 100_000.0


# ---------------------------------------------------------------- pure planning (tested offline)
def entry_id(row) -> str:
    return f"ss-{row['signal_date']}-{row['ticker']}"


def exit_id(row) -> str:
    return f"ss-x-{row['signal_date']}-{row['ticker']}"


def plan(ledger: pd.DataFrame, positions: Dict[str, float], equity: float, last_close: Dict[str, float],
         as_of: str, now: pd.Timestamp, cal: str = "NYSE") -> List[dict]:
    """Orders that bring the paper account in line with the ledger. positions: {symbol: signed qty}."""
    actions: List[dict] = []
    nxt = next_session(as_of, cal)
    nxt_s = str(nxt.date()) if nxt is not None else None
    opening = session_open_utc(nxt, cal) if nxt is not None else None
    rows = ledger.to_dict("records") if len(ledger) else []

    # Entries: rows booked this run for the next open.
    for r in rows:
        if r["status"] != "pending" or str(r["signal_date"]) != as_of:
            continue
        a = {"kind": "entry", "client_order_id": entry_id(r), "symbol": r["ticker"], "side": int(r["side"])}
        px = last_close.get(r["ticker"])
        if opening is not None and now >= opening - pd.Timedelta(minutes=2):
            actions.append({**a, "skip": "late"})          # the open already passed: the ledger misses it too
            continue
        qty = math.floor(float(r["size"]) * equity / px) if px and px > 0 else 0
        if qty < 1:
            actions.append({**a, "skip": "zero_shares"})
            continue
        actions.append({**a, "qty": qty, "tp": round(float(r["tp"]), 2), "sl": round(float(r["sl"]), 2)})

    # Exits: each held symbol follows the latest ledger row booked in that ticker.
    for sym, qty in positions.items():
        if not qty:
            continue
        mine = sorted((r for r in rows if r["ticker"] == sym and r["status"] in ("open", "closed")),
                      key=lambda r: str(r["signal_date"]))
        if not mine:
            actions.append({"kind": "orphan", "symbol": sym, "qty": qty})
            continue
        r = mine[-1]
        exit_by = str(r["exit_by"])[:10]
        base = {"kind": "exit", "client_order_id": exit_id(r), "symbol": sym, "qty": abs(qty),
                "side": -1 if qty > 0 else 1}
        if exit_by <= as_of:
            actions.append({**base, "tif": "day", "reason": "late_exit"})   # past its exit date
        elif nxt_s is not None and exit_by == nxt_s:
            actions.append({**base, "tif": "cls", "reason": "time"})       # market-on-close on the exit date
    return actions


def redact(summary: Dict) -> Dict:
    """Public view: account totals and curve; no symbol, quantity or order."""
    out = {k: v for k, v in summary.items() if k not in ("positions", "actions", "fills")}
    out["n_positions"] = len(summary.get("positions") or [])
    return out


# ---------------------------------------------------------------- Alpaca paper trading API
class PaperBroker:
    def __init__(self, headers: Dict[str, str], base_url: str = PAPER_URL):
        if "paper-api" not in base_url:
            raise SystemExit("broker: refusing a non-paper Alpaca endpoint")
        self.base = base_url.rstrip("/")
        self.s = requests.Session()
        self.s.headers.update(headers)

    def _req(self, method: str, path: str, **kw):
        r = self.s.request(method, self.base + path, timeout=30, **kw)
        if r.status_code == 404:
            return None
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> HTTP {r.status_code}: {r.text[:200]}")
        return r.json() if r.text else {}

    def account(self):
        return self._req("GET", "/v2/account")

    def positions(self):
        return self._req("GET", "/v2/positions") or []

    def open_orders(self):
        return self._req("GET", "/v2/orders", params={"status": "open", "limit": 500, "nested": "true"}) or []

    def order_by_client_id(self, cid: str):
        return self._req("GET", "/v2/orders:by_client_order_id", params={"client_order_id": cid})

    def submit(self, payload: Dict):
        return self._req("POST", "/v2/orders", json=payload)

    def cancel(self, order_id: str):
        return self._req("DELETE", f"/v2/orders/{order_id}")

    def fills(self, after: str):
        return self._req("GET", "/v2/account/activities/FILL", params={"after": after, "page_size": 100}) or []


def execute(broker: PaperBroker, actions: List[dict], live: bool) -> List[dict]:
    done = []
    open_orders = broker.open_orders() if live else []
    for a in actions:
        if a.get("skip") or a["kind"] == "orphan":
            done.append({**a, "result": a.get("skip", "orphan")})
            continue
        if broker.order_by_client_id(a["client_order_id"]):
            done.append({**a, "result": "exists"})
            continue
        side = "buy" if a["side"] > 0 else "sell"
        if a["kind"] == "entry":
            payload = {"symbol": a["symbol"], "qty": str(a["qty"]), "side": side, "type": "market",
                       "time_in_force": "gtc", "order_class": "bracket", "client_order_id": a["client_order_id"],
                       "take_profit": {"limit_price": f"{a['tp']:.2f}"}, "stop_loss": {"stop_price": f"{a['sl']:.2f}"}}
        else:
            payload = {"symbol": a["symbol"], "qty": str(a["qty"]), "side": side, "type": "market",
                       "time_in_force": a["tif"], "client_order_id": a["client_order_id"]}
        if not live:
            done.append({**a, "result": "dry_run"})
            continue
        try:
            if a["kind"] == "exit":   # free the shares held by the bracket legs first
                for o in open_orders:
                    if o.get("symbol") == a["symbol"]:
                        broker.cancel(o["id"])
            o = broker.submit(payload)
            done.append({**a, "result": "submitted", "order_id": (o or {}).get("id")})
        except RuntimeError as exc:
            done.append({**a, "result": "rejected", "error": str(exc)[:160]})
    return done


def run_broker(ledger: pd.DataFrame, prices: pd.DataFrame, as_of: str, docs_dir: str, now: pd.Timestamp,
               cal: str = "NYSE", broker: Optional[PaperBroker] = None) -> Dict:
    live = os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("BROKER_ALLOW_LOCAL") == "1"
    if broker is None:
        from etl_common.alpaca import load_keys
        broker = PaperBroker(load_keys())
    acct = broker.account() or {}
    equity = float(acct.get("equity") or START_EQUITY)
    pos = broker.positions()
    held = {p["symbol"]: float(p["qty"]) for p in pos}
    day = pd.to_datetime(prices["date"])
    day = day.dt.tz_convert("UTC").dt.tz_localize(None) if day.dt.tz is not None else day
    last = prices[day.dt.normalize() == pd.Timestamp(as_of)]
    closes = dict(zip(last["ticker"], last["close"].astype(float)))
    actions = execute(broker, plan(ledger, held, equity, closes, as_of, now, cal), live)

    hist = Path(docs_dir) / "history"
    hist.mkdir(parents=True, exist_ok=True)
    eq_path = hist / "broker_equity.csv"
    today = pd.DataFrame([{"date": as_of, "equity": equity, "cash": float(acct.get("cash") or 0.0)}])
    eq = pd.read_csv(eq_path, dtype={"date": str}) if eq_path.exists() else None
    eq = today if eq is None or eq.empty else pd.concat([eq[eq["date"] != as_of], today])
    eq = eq.sort_values("date")
    eq.to_csv(eq_path, index=False)
    fills = broker.fills((pd.Timestamp(now) - pd.Timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    pd.DataFrame([{k: f.get(k) for k in ("transaction_time", "symbol", "side", "qty", "price", "order_id")}
                  for f in fills]).to_csv(hist / "broker_fills.csv", index=False)
    return {
        "as_of": as_of, "updated_utc": pd.Timestamp(now).isoformat(), "mode": "live" if live else "dry_run",
        "equity": equity, "cash": float(acct.get("cash") or 0.0), "start_equity": START_EQUITY,
        "total_return": equity / START_EQUITY - 1, "tracking_since": str(eq["date"].iloc[0]) if len(eq) else as_of,
        "equity_curve": [{"date": d, "equity": float(e)} for d, e in zip(eq["date"], eq["equity"])],
        "positions": [{"symbol": p["symbol"], "qty": float(p["qty"]), "side": p.get("side"),
                       "avg_entry_price": float(p.get("avg_entry_price") or 0),
                       "market_value": float(p.get("market_value") or 0),
                       "unrealized_pl": float(p.get("unrealized_pl") or 0)} for p in pos],
        "actions": actions,
        "n_orders_today": sum(1 for a in actions if a.get("result") == "submitted"),
        "fills": [{k: f.get(k) for k in ("transaction_time", "symbol", "side", "qty", "price")} for f in fills[:20]],
    }
