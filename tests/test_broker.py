"""Alpaca paper bot (decision 0011): it mirrors the ledger and never decides a trade."""
import json

import pandas as pd
import pytest

from stocks_etl.broker import PaperBroker, execute, plan, redact

# 2026-12-09 (Wed) closed; the next session is Thu 2026-12-10, opening 14:30 UTC.
NIGHT = pd.Timestamp("2026-12-10T01:30:00Z")


def _row(ticker, status="pending", date="2026-12-09", side=1, size=0.02, exit_by="2027-01-08"):
    return {"ticker": ticker, "signal_date": date, "side": side, "size": size, "tp": 110.123, "sl": 95.456,
            "exit_by": exit_by, "status": status}


def test_booked_pick_becomes_a_bracket_entry_sized_from_equity():
    led = pd.DataFrame([_row("AAA")])
    (a,) = plan(led, {}, 100_000, {"AAA": 100.0}, "2026-12-09", NIGHT)
    assert (a["kind"], a["client_order_id"], a["qty"], a["tp"], a["sl"]) == ("entry", "ss-2026-12-09-AAA", 20, 110.12, 95.46)


def test_late_run_and_tiny_size_are_skipped_not_traded():
    led = pd.DataFrame([_row("AAA"), _row("BBB", size=0.0001)])
    late = plan(led, {}, 100_000, {"AAA": 100.0, "BBB": 500.0}, "2026-12-09", pd.Timestamp("2026-12-10T15:00:00Z"))
    assert {a["skip"] for a in late} == {"late"}
    early = {a["symbol"]: a for a in plan(led, {}, 100_000, {"AAA": 100.0, "BBB": 500.0}, "2026-12-09", NIGHT)}
    assert early["BBB"]["skip"] == "zero_shares" and "skip" not in early["AAA"]


def test_old_or_missed_rows_never_enter():
    led = pd.DataFrame([_row("AAA", date="2026-12-08"), _row("BBB", status="missed")])
    assert plan(led, {}, 100_000, {"AAA": 1.0, "BBB": 1.0}, "2026-12-09", NIGHT) == []


def test_time_exit_on_close_the_night_before_and_late_exit_after():
    led = pd.DataFrame([_row("AAA", status="open", date="2026-11-12", exit_by="2026-12-10"),
                        _row("SSS", status="closed", date="2026-11-12", side=-1, exit_by="2026-12-08")])
    acts = {a["symbol"]: a for a in plan(led, {"AAA": 20, "SSS": -5}, 100_000, {}, "2026-12-09", NIGHT)}
    assert (acts["AAA"]["tif"], acts["AAA"]["side"], acts["AAA"]["qty"]) == ("cls", -1, 20)
    assert (acts["SSS"]["tif"], acts["SSS"]["side"], acts["SSS"]["reason"]) == ("day", 1, "late_exit")


def test_position_without_ledger_row_is_reported_not_traded():
    (a,) = plan(pd.DataFrame([_row("AAA", status="open")]), {"ZZZ": 3}, 100_000, {}, "2026-12-09", NIGHT)
    assert a["kind"] == "orphan"


class _Fake:
    def __init__(self, existing=()):
        self.existing, self.sent, self.cancelled = set(existing), [], []

    def open_orders(self):
        return [{"id": "leg1", "symbol": "AAA"}, {"id": "leg2", "symbol": "BBB"}]

    def order_by_client_id(self, cid):
        return {"id": "x"} if cid in self.existing else None

    def submit(self, payload):
        self.sent.append(payload)
        return {"id": "new"}

    def cancel(self, oid):
        self.cancelled.append(oid)


def test_execute_is_idempotent_and_cancels_legs_before_exit():
    entry = {"kind": "entry", "client_order_id": "ss-2026-12-09-BBB", "symbol": "BBB", "side": -1, "qty": 3,
             "tp": 90.0, "sl": 105.0}
    exit_ = {"kind": "exit", "client_order_id": "ss-x-2026-11-12-AAA", "symbol": "AAA", "side": -1, "qty": 20,
             "tif": "cls", "reason": "time"}
    fake = _Fake(existing={"ss-2026-12-09-BBB"})
    done = execute(fake, [entry, exit_], live=True)
    assert [d["result"] for d in done] == ["exists", "submitted"]
    assert fake.cancelled == ["leg1"] and fake.sent[0]["time_in_force"] == "cls"
    fresh = _Fake()
    execute(fresh, [entry], live=True)
    p = fresh.sent[0]
    assert p["order_class"] == "bracket" and p["side"] == "sell" and p["stop_loss"]["stop_price"] == "105.00"


def test_dry_run_sends_nothing_and_paper_only():
    fake = _Fake()
    execute(fake, [{"kind": "entry", "client_order_id": "c", "symbol": "AAA", "side": 1, "qty": 1, "tp": 2.0,
                    "sl": 1.0}], live=False)
    assert fake.sent == []
    with pytest.raises(SystemExit):
        PaperBroker({}, base_url="https://api.alpaca.markets")


def test_public_summary_names_no_position():
    s = {"equity": 100_100.0, "positions": [{"symbol": "NEE", "qty": 10}], "actions": [{"symbol": "NEE"}],
         "fills": [{"symbol": "NEE"}], "equity_curve": []}
    out = redact(s)
    assert "NEE" not in json.dumps(out) and out["n_positions"] == 1
