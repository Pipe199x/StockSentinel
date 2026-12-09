"""Stage 0: Alpaca (free plan) vs Massive, offline, before designing the data switch.

Compares, for the 25 live tickers, over the Massive history already published:
  1. daily bars (split-adjusted, SIP): open/high/low/close/volume differences and missing days;
  2. cash dividends and splits (Alpaca corporate actions vs history/dividends.csv);
  3. news volume and sources for a few ticker-years (Alpaca news vs history/news_sentiment.csv);
  4. the paper ledger re-walked on Alpaca bars: which rows would change;
  5. a finality sample: the last session's Alpaca bar and when it was fetched (run again later to compare).

Research only: reads published files, writes research/alpaca/out/, never touches docs/data.
Keys: ALPACA_KEY_ID / ALPACA_SECRET from the environment or .env (sent as headers, never printed).

    python -m research.alpaca.stage0 --history <dir with prices_history.csv, dividends.csv,
        news_sentiment.csv, paper_trades.csv>
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

DATA = "https://data.alpaca.markets"
OUT = Path(__file__).parent / "out"
NEWS_SAMPLE = [("AAPL", 2025), ("JPM", 2025), ("KO", 2025)]


def _keys() -> dict:
    env = {}
    if Path(".env").exists():
        for line in Path(".env").read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    kid = os.getenv("ALPACA_KEY_ID") or env.get("ALPACA_KEY_ID")
    sec = os.getenv("ALPACA_SECRET") or env.get("ALPACA_SECRET")
    if not kid or not sec:
        raise SystemExit("ALPACA_KEY_ID / ALPACA_SECRET not set")
    return {"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec}


def _get(path: str, params: dict, headers: dict) -> dict:
    for attempt in range(6):
        r = requests.get(DATA + path, params=params, headers=headers, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def _pages(path: str, params: dict, headers: dict, key: str):
    params = dict(params)
    while True:
        d = _get(path, params, headers)
        yield d.get(key)
        tok = d.get("next_page_token")
        if not tok:
            return
        params["page_token"] = tok


def alpaca_bars(symbols, start, end, headers) -> pd.DataFrame:
    rows = []
    for page in _pages("/v2/stocks/bars", {"symbols": ",".join(symbols), "timeframe": "1Day", "start": start,
                                          "end": end, "adjustment": "split", "feed": "sip", "limit": 10000},
                       headers, "bars"):
        for t, bars in (page or {}).items():
            rows += [{"date": b["t"][:10], "ticker": t, "open": b["o"], "high": b["h"], "low": b["l"],
                      "close": b["c"], "volume": b["v"]} for b in bars]
    return pd.DataFrame(rows)


def compare_bars(m: pd.DataFrame, a: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    j = m.merge(a, on=["date", "ticker"], how="outer", suffixes=("_m", "_a"), indicator=True)
    both = j[j["_merge"] == "both"].copy()
    per = []
    for t, g in both.groupby("ticker"):
        rec = {"ticker": t, "days": len(g)}
        for c in ("open", "high", "low", "close"):
            rel = (g[f"{c}_a"] / g[f"{c}_m"] - 1).abs()
            rec[f"{c}_med_bp"] = round(float(rel.median() * 1e4), 2)
            rec[f"{c}_pct_gt_10bp"] = round(float((rel > 1e-3).mean() * 100), 2)
        rec["vol_ratio_med"] = round(float((g["volume_a"] / g["volume_m"]).median()), 4)
        rec["only_massive"] = int(((j["ticker"] == t) & (j["_merge"] == "left_only")).sum())
        rec["only_alpaca"] = int(((j["ticker"] == t) & (j["_merge"] == "right_only")).sum())
        per.append(rec)
    per = pd.DataFrame(per)
    worst = both.assign(rel=(both["close_a"] / both["close_m"] - 1).abs()).nlargest(10, "rel")
    summary = {
        "days_compared": int(len(both)),
        "only_massive": int((j["_merge"] == "left_only").sum()),
        "only_alpaca": int((j["_merge"] == "right_only").sum()),
        "close_med_bp": round(float((both["close_a"] / both["close_m"] - 1).abs().median() * 1e4), 3),
        "close_pct_gt_10bp": round(float(((both["close_a"] / both["close_m"] - 1).abs() > 1e-3).mean() * 100), 3),
        "open_pct_gt_10bp": round(float(((both["open_a"] / both["open_m"] - 1).abs() > 1e-3).mean() * 100), 3),
        "vol_ratio_med": round(float((both["volume_a"] / both["volume_m"]).median()), 4),
        "worst_close": worst[["date", "ticker", "close_m", "close_a"]].to_dict("records"),
    }
    return per, summary


def alpaca_actions(symbols, start, end, headers) -> pd.DataFrame:
    rows, y0, y1 = [], int(start[:4]), int(end[:4])
    for y in range(y0, y1 + 1):   # one calendar year per request window
        s, e = max(start, f"{y}-01-01"), min(end, f"{y}-12-31")
        for page in _pages("/v1/corporate-actions", {"symbols": ",".join(symbols), "start": s, "end": e,
                                                     "types": "cash_dividend,forward_split,reverse_split",
                                                     "limit": 1000}, headers, "corporate_actions"):
            for kind, items in (page or {}).items():
                for it in items:
                    rows.append({"kind": kind, "ticker": it.get("symbol"), "ex_date": it.get("ex_date"),
                                 "rate": it.get("rate"), "new_rate": it.get("new_rate"),
                                 "old_rate": it.get("old_rate")})
    return pd.DataFrame(rows)


def compare_dividends(m: pd.DataFrame, a: pd.DataFrame, start: str) -> dict:
    m = m[(m["ex_date"] >= start) & (m["dividend_type"].fillna("CD") == "CD")]
    ad = a[a["kind"] == "cash_dividends"] if len(a) else a
    j = m.merge(ad, on=["ticker", "ex_date"], how="outer", indicator=True)
    both = j[j["_merge"] == "both"]
    # Massive cash_amount is per share at the ex-date (not split-adjusted); compare like with like.
    amt = (both["rate"].astype(float) / both["cash_amount"].astype(float) - 1).abs()
    splits = a[a["kind"].isin(["forward_splits", "reverse_splits"])] if len(a) else a
    return {"massive": int(len(m)), "alpaca": int(len(ad)), "matched": int(len(both)),
            "only_massive": int((j["_merge"] == "left_only").sum()),
            "only_alpaca": int((j["_merge"] == "right_only").sum()),
            "amount_mismatch_gt_1pct": int((amt > 0.01).sum()),
            "only_massive_sample": j[j["_merge"] == "left_only"][["ticker", "ex_date"]].head(8).to_dict("records"),
            "only_alpaca_sample": j[j["_merge"] == "right_only"][["ticker", "ex_date"]].head(8).to_dict("records"),
            "splits": splits[["ticker", "ex_date", "kind", "new_rate", "old_rate"]].to_dict("records") if len(splits) else []}


def alpaca_news_count(ticker: str, year: int, headers) -> dict:
    n, sources = 0, Counter()
    for page in _pages("/v1beta1/news", {"symbols": ticker, "start": f"{year}-01-01T00:00:00Z",
                                         "end": f"{year}-12-31T23:59:59Z", "limit": 50, "sort": "asc"},
                       headers, "news"):
        for art in page or []:
            n += 1
            sources[art.get("source")] += 1
    return {"alpaca": n, "alpaca_sources": dict(sources.most_common(6))}


def ledger_rewalk(ledger: pd.DataFrame, prices_m: pd.DataFrame, prices_a: pd.DataFrame, cost_bps: float) -> dict:
    from stocks_etl.paper import walk_ledger
    out = {}
    for name, px in (("massive", prices_m), ("alpaca", prices_a)):
        px = px.assign(date=pd.to_datetime(px["date"]).dt.tz_localize("UTC"))
        out[name] = walk_ledger(ledger.copy(), px, cost_bps)
    cols = ["status", "entry_price", "exit_price", "exit_reason", "ret_net"]
    a, m = out["alpaca"], out["massive"]
    diff = []
    for i in range(len(m)):
        changed = {c: (m.at[i, c], a.at[i, c]) for c in cols
                   if not (pd.isna(m.at[i, c]) and pd.isna(a.at[i, c]))
                   and (m.at[i, c] != a.at[i, c] if isinstance(m.at[i, c], str)
                        else not np.isclose(float(m.at[i, c] or np.nan), float(a.at[i, c] or np.nan), rtol=1e-4,
                                            equal_nan=True))}
        if changed:
            diff.append({"ticker": m.at[i, "ticker"], "signal_date": m.at[i, "signal_date"], **{k: list(map(str, v)) for k, v in changed.items()}})
    return {"rows": int(len(m)), "changed": len(diff), "changes": diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", required=True, help="folder with the published history files")
    ap.add_argument("--config", default="stocks_etl/config.yaml")
    a = ap.parse_args()
    h = Path(a.history)
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    symbols = [t for ts in cfg["universe"].values() for t in ts]
    headers = _keys()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"run_utc": pd.Timestamp.now(tz="UTC").isoformat()}

    pm = pd.read_csv(h / "prices_history.csv")
    pm = pm[pm["ticker"].isin(symbols)]
    start, end = pm["date"].min(), pm["date"].max()
    pa = alpaca_bars(symbols, start, end, headers)
    pa.to_csv(OUT / "alpaca_bars.csv", index=False)
    per, report["bars"] = compare_bars(pm, pa)
    per.to_csv(OUT / "bars_by_ticker.csv", index=False)
    print("[BARS]", json.dumps({k: v for k, v in report["bars"].items() if k != "worst_close"}))

    acts = alpaca_actions(symbols, start, end, headers)
    acts.to_csv(OUT / "alpaca_actions.csv", index=False)
    report["dividends"] = compare_dividends(pd.read_csv(h / "dividends.csv"), acts, start)
    print("[DIVIDENDS]", json.dumps({k: v for k, v in report["dividends"].items() if not k.endswith("sample") and k != "splits"}))

    ns = pd.read_csv(h / "news_sentiment.csv", usecols=["ticker", "published_utc"])
    ns["year"] = ns["published_utc"].str[:4].astype(int)
    report["news"] = []
    for t, y in NEWS_SAMPLE:
        rec = {"ticker": t, "year": y, "massive": int(((ns["ticker"] == t) & (ns["year"] == y)).sum()),
               **alpaca_news_count(t, y, headers)}
        report["news"].append(rec)
        print("[NEWS]", json.dumps(rec))

    if (h / "paper_trades.csv").exists():
        led = pd.read_csv(h / "paper_trades.csv")
        divs = pm[["date", "ticker", "dividends"]]
        report["ledger"] = ledger_rewalk(led, pm, pa.merge(divs, on=["date", "ticker"], how="left"),
                                         float(cfg["quant"].get("cost_bps", 5)))
        print("[LEDGER]", report["ledger"]["rows"], "rows,", report["ledger"]["changed"], "would change")

    last = pa["date"].max()
    report["finality_sample"] = {"fetched_utc": report["run_utc"], "last_bar_date": last,
                                 "last_bars": pa[pa["date"] == last].head(5).to_dict("records")}
    (OUT / "stage0_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"[DONE] {OUT / 'stage0_report.json'}")


if __name__ == "__main__":
    main()
