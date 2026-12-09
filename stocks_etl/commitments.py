"""Commit-reveal log: proof that published picks were not edited afterwards.

Design: documentation/designs/commit-reveal-and-repeat-labels.md (decision 0009).

Each run commits one SHA-256 fingerprint covering all of that signal date's booked ledger
rows (an empty day too) to the public, append-only docs/data/commitments.json. The text and
salt go to the gated history/commit_salts.csv FIRST, so a published fingerprint always has
its salt. After a fixed number of sessions (longer than any holding period, so no revealed
pick is still open or paid) the text and salt are copied into the log. Reveals read only the
stored text, never the ledger, so later ledger changes (split rescaling, re-walks) cannot
break verification. Reporting only: nothing here changes a trade.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import secrets
from typing import Dict, Iterable, List

import pandas as pd

from stocks_etl.meta_model import _nth_trading_day

VERSION = 1
HEADER = "v1"
SALT_COLS = ["signal_date", "seq", "text", "salt"]


def committed_line(row: Dict) -> str:
    """One booked pick, in a fixed format anyone can rebuild from the revealed fields."""
    return (f"{row['signal_date']}|{row['ticker']}|{int(row['side']):+d}|{float(row['tp']):.4f}|"
            f"{float(row['sl']):.4f}|{str(row['exit_by'])[:10]}|{float(row['size']):.6f}")


def committed_text(lines: Iterable[str]) -> str:
    return "\n".join([HEADER, *sorted(lines)])


def text_lines(text: str) -> List[str]:
    return [x for x in text.split("\n")[1:] if x]


def fingerprint(text: str, salt: str) -> str:
    return hashlib.sha256(f"{text}\n{salt}".encode("utf-8")).hexdigest()


def reveal_after(signal_date: str, horizon: int, cal: str = "NYSE") -> str:
    """Same rule for every day: past the longest holding period, so revealing names no open pick."""
    return _nth_trading_day(pd.Timestamp(signal_date), int(horizon) + 2, cal)


def load_log(path: str) -> Dict:
    if not os.path.exists(path):
        return {"version": VERSION, "commits": [], "reveals": []}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_salts(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", newline="") as fh:
        return [{**r, "seq": int(r["seq"])} for r in csv.DictReader(fh)]


def write_salts(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SALT_COLS)
        w.writeheader()
        w.writerows({k: r[k] for k in SALT_COLS} for r in rows)
    os.replace(tmp, path)


def assert_append_only(old: Dict, new: Dict) -> None:
    """Every earlier commit and reveal must still be there, unchanged and in order."""
    for key in ("commits", "reveals"):
        before, after = old.get(key) or [], new.get(key) or []
        if after[:len(before)] != before:
            raise ValueError(f"commitments.json: earlier {key} were changed or removed")


def update(log: Dict, salts: List[Dict], day_rows: List[Dict], as_of: str, horizon: int,
           cal: str, now: str, new_salt=lambda: secrets.token_hex(16)):
    """Pure core: returns (salts, log) after committing `as_of` and revealing what is due."""
    salts = [dict(s) for s in salts]
    mine = [s for s in salts if s["signal_date"] == as_of]
    have = {line for s in mine for line in text_lines(s["text"])}
    fresh = {committed_line(r) for r in day_rows} - have
    if not mine or fresh:   # first commit of the day (possibly empty), or rows booked by a re-run
        salts.append({"signal_date": as_of, "seq": len(mine) + 1, "text": committed_text(fresh),
                      "salt": new_salt()})

    out = {"version": VERSION, "commits": list(log.get("commits") or []),
           "reveals": list(log.get("reveals") or [])}
    logged = {(c["signal_date"], int(c["seq"])) for c in out["commits"]}
    for s in salts:   # also republishes a salt whose log write failed on an earlier run
        if (s["signal_date"], s["seq"]) not in logged:
            out["commits"].append({"signal_date": s["signal_date"], "seq": s["seq"], "committed_utc": now,
                                   "n": len(text_lines(s["text"])), "fingerprint": fingerprint(s["text"], s["salt"]),
                                   "reveal_after": reveal_after(s["signal_date"], horizon, cal)})
    by_key = {(s["signal_date"], s["seq"]): s for s in salts}
    revealed = {(r["signal_date"], int(r["seq"])) for r in out["reveals"]}
    for c in out["commits"]:
        key = (c["signal_date"], int(c["seq"]))
        if key not in revealed and c["reveal_after"] <= as_of and key in by_key:
            s = by_key[key]
            out["reveals"].append({"signal_date": s["signal_date"], "seq": s["seq"], "text": s["text"],
                                   "salt": s["salt"], "revealed_utc": now})
    assert_append_only(log, out)
    return salts, out


def run_commitments(ledger: pd.DataFrame, as_of: str, docs_dir: str, horizon: int, cal: str = "NYSE",
                    now: str = "") -> Dict:
    log_path = os.path.join(docs_dir, "commitments.json")
    salt_path = os.path.join(docs_dir, "history", "commit_salts.csv")
    day = ledger[ledger["signal_date"].astype(str) == as_of] if len(ledger) else ledger
    log = load_log(log_path)
    salts, out = update(log, load_salts(salt_path), day.to_dict("records"), as_of, horizon, cal, now)
    write_salts(salt_path, salts)               # salts first: a published fingerprint always has its salt
    from stocks_etl.publish_json import write_json
    write_json(out, log_path)
    return {"last_signal_date": as_of, "commits": len(out["commits"]), "reveals": len(out["reveals"])}
