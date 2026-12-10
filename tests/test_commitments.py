"""Commit-reveal log (decision 0009): a fingerprint per signal date, revealed after the holding period."""
import hashlib
import json

import pandas as pd
import pytest

from stocks_etl.commitments import (assert_append_only, committed_line, committed_text, fingerprint, load_log,
                                    load_salts, reveal_after, run_commitments, update)
from stocks_etl.paper import booking_status
from stocks_etl.publish_json import redact_signals


def _row(ticker="AAA", date="2026-11-16", side=1, tp=110.0, sl=95.0, exit_by="2026-12-15", size=0.05,
         status="pending", entry_date=None):
    return {"ticker": ticker, "signal_date": date, "side": side, "tp": tp, "sl": sl, "exit_by": exit_by,
            "size": size, "status": status, "entry_date": entry_date}


def _salts():
    n = iter(range(100))
    return lambda: f"salt{next(n)}"


def test_golden_fingerprint_and_text_format():
    line = committed_line(_row())
    assert line == "2026-11-16|AAA|+1|110.0000|95.0000|2026-12-15|0.050000"
    text = committed_text([committed_line(_row("BBB", side=-1)), line])
    assert text == "v1\n2026-11-16|AAA|+1|110.0000|95.0000|2026-12-15|0.050000\n" \
                   "2026-11-16|BBB|-1|110.0000|95.0000|2026-12-15|0.050000"
    assert fingerprint(text, "s") == hashlib.sha256((text + "\ns").encode()).hexdigest()
    assert committed_text([]) == "v1"


def test_empty_day_is_committed_and_rerun_is_a_noop():
    salts, log = update({}, [], [], "2026-11-16", 20, "NYSE", "t1", _salts())
    assert len(log["commits"]) == 1 and log["commits"][0]["n"] == 0
    salts2, log2 = update(log, salts, [], "2026-11-16", 20, "NYSE", "t2", _salts())
    assert log2 == log and salts2 == salts


def test_rerun_booking_new_rows_adds_a_supplementary_commit():
    salts, log = update({}, [], [_row()], "2026-11-16", 20, "NYSE", "t1", _salts())
    salts, log = update(log, salts, [_row(), _row("BBB")], "2026-11-16", 20, "NYSE", "t2", _salts())
    assert [(c["seq"], c["n"]) for c in log["commits"]] == [(1, 1), (2, 1)]
    assert "BBB" in salts[1]["text"] and "AAA" not in salts[1]["text"]


def test_no_reveal_before_deadline_then_reveal_from_stored_text():
    day = [_row(), _row("BBB", status="missed")]
    salts, log = update({}, [], day, "2026-11-16", 20, "NYSE", "t1", _salts())
    due = log["commits"][0]["reveal_after"]
    assert due == reveal_after("2026-11-16", 20, "NYSE") and due > "2026-12-15"
    # Before the deadline nothing is revealed, missed rows included.
    salts, log = update(log, salts, [], "2026-12-15", 20, "NYSE", "t2", _salts())
    assert log["reveals"] == []
    assert "BBB" not in json.dumps(log) and "AAA" not in json.dumps(log)
    # At the deadline the stored text is revealed and verifies, whatever the ledger says now.
    salts, log = update(log, salts, [], due, 20, "NYSE", "t3", _salts())
    r = log["reveals"][0]
    assert fingerprint(r["text"], r["salt"]) == log["commits"][0]["fingerprint"]
    assert "110.0000" in r["text"]  # a later split rescaling the ledger's tp does not matter


def test_append_only_rejects_edits_and_removals():
    _, log = update({}, [], [_row()], "2026-11-16", 20, "NYSE", "t1", _salts())
    edited = json.loads(json.dumps(log))
    edited["commits"][0]["fingerprint"] = "0" * 64
    with pytest.raises(ValueError):
        assert_append_only(log, edited)
    with pytest.raises(ValueError):
        assert_append_only(log, {"commits": [], "reveals": []})


def test_files_salts_first_and_republish_lost_commit(tmp_path):
    led = pd.DataFrame([_row()])
    run_commitments(led, "2026-11-16", str(tmp_path), 20, "NYSE", "t1")
    salts = load_salts(str(tmp_path / "history" / "commit_salts.csv"))
    public = (tmp_path / "commitments.json").read_text(encoding="utf-8")
    assert len(salts) == 1 and salts[0]["salt"] not in public and "AAA" not in public
    # A run that saved the salt but crashed before the log: the next run republishes it.
    (tmp_path / "commitments.json").unlink()
    run_commitments(led, "2026-11-17", str(tmp_path), 20, "NYSE", "t2")
    log = load_log(str(tmp_path / "commitments.json"))
    assert [c["signal_date"] for c in log["commits"]] == ["2026-11-16", "2026-11-17"]


def test_booking_status_labels_repeats_and_stays_out_of_public_file():
    ledger = pd.DataFrame([_row("HD", "2026-11-12", status="open", entry_date="2026-11-13"),
                           _row("MCD", "2026-11-13", side=-1, status="pending"),
                           _row("NEE", "2026-11-13")])
    recs = [{"ticker": t, "as_of": "2026-11-13", "side": s, "kelly_size": 0.02}
            for t, s in [("HD", 1), ("MCD", 1), ("NEE", 1), ("KO", 1)]]
    out = {r["ticker"]: r for r in booking_status(ledger, recs)}
    assert (out["HD"]["booked"], out["HD"]["held_since"], out["HD"]["held_side"]) == (False, "2026-11-13", 1)
    assert out["MCD"]["booked"] and out["MCD"]["held_since"] is None      # booked today, nothing else held
    assert out["NEE"]["booked"]
    assert (out["KO"]["booked"], out["KO"]["held_since"]) == (False, None)
    assert out["NEE"]["entry_session"] == "2026-11-16"            # Fri 11-13 -> next session Mon 11-16
    assert out["NEE"]["opg_cutoff_utc"].startswith("2026-11-16T14:28")  # 9:28 ET (winter)
    public = json.dumps(redact_signals(list(out.values())))
    for k in ("booked", "held_since", "held_side", "entry_session", "opg_cutoff_utc"):
        assert k not in public
