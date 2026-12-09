"""Evaluate the pre-declared advisor packages ONCE and apply the pre-declared guard.

    python -m research.advisor.run_packages --snapshot docs/data --trials docs/data/history/trials_log.csv

Offline, on the published snapshot (history/prices_history.csv, dividends.csv, news_sentiment.csv),
for V4 (the live config, reference only) and the packages C1, C2, C3 (research/advisor/packages.py):
  - purged K-fold + CPCV + Deflated Sharpe, each package logged ONCE as a trial in --trials;
  - the 24-month replay of the live bot (research/replay, stocks_etl.paper.run_day: the same
    portfolio admission as the backtest);
  - calendar-time metrics of the out-of-sample trades (Sharpe, Sortino, max drawdown).

The guard, written before any run (the advisor's own rule: reject negative expected value after
costs): live = the deepest package (C3, else C2, else C1) whose out-of-sample EV/trade after costs,
from the portfolio simulation, AND whose replay EV/trade are both > 0. If none passes, the live
config is not switched. This is a filter against obvious harm, not proof of an edge (Gate 1 is).

Outputs (--out, gitignored): results.json, RESULTS.md (aggregates only: no Massive data) and the
YAML block to paste into stocks_etl/config.yaml.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from etl_common.corporate_actions import refresh_dividends
from etl_common.validation import validate_prices
from research.advisor.packages import DECLARED, LABELS, PACKAGES, config_for
from research.replay.paper_replay import run_replay
from stocks_etl.meta_model import make_signals
from stocks_etl.metrics import calendar_returns, calendar_stats, daily_pnl
from stocks_etl.pipeline import build_feature_frame
from stocks_etl.portfolio import admission_counts
from stocks_etl.validation import deflated_sharpe, read_trials
from stocks_etl.stocks_etl import _utc_now, load_prices_offline, universe_symbols

ORDER = ["C3", "C2", "C1"]   # deepest first


def _feature_key(q: dict) -> tuple:
    """Packages that do not change any feature option share one (slow) feature build."""
    return tuple((k, json.dumps(q.get(k), sort_keys=True)) for k in
                 ("ffd_pit", "garch_model", "mr_adf_pvalue", "news_missing", "extra_features", "z_entry"))


def evaluate_package(name, qcfg, feats, meta, prices, cal, sectors, trials, months):
    print(f"\n=== {name}: CPCV / DSR ===")
    _, report, internals = make_signals(feats, meta, qcfg, cal_name=cal, trials_path=trials,
                                        return_internals=True, sectors=sectors)
    trades = internals["meta_trades"]
    sessions = pd.to_datetime(prices["date"]).dt.tz_localize(None).dt.normalize().unique()
    cal_stats = calendar_stats(calendar_returns(daily_pnl(trades, prices, qcfg.get("cost_bps", 5)), sessions), trades)
    print(f"=== {name}: {months}-month replay ===")
    rep = run_replay(feats, meta, prices, qcfg, cal, months=months, tag=f"advisor_{name}", sectors=sectors,
                     report=report)
    m = report["meta"]
    return {
        "config_hash": report["config_hash"], "label": LABELS.get(name, name),
        "n_trades": m.get("n_trades"), "win_rate": m.get("win_rate"), "expected_value": m.get("expected_value"),
        "sr_per_trade": m.get("sr_per_trade"), "sr_annualized": m.get("sr_annualized"), "dsr": m.get("dsr"),
        "skew": m.get("skew"), "kurtosis": m.get("kurtosis"),
        "n_trials": report["n_trials"], "cpcv_path_sr": report["cpcv_path_sr"],
        "calendar": {k: cal_stats.get(k) for k in ("sharpe", "sortino", "max_drawdown", "cagr", "time_in_market")},
        "admission": admission_counts(trades) if "admission" in trades else {},
        "replay": {"closed": rep["counts"]["closed"], "expected_value": rep["expected_value"],
                   "win_rate": rep["win_rate"], "gate0": rep["gate0"]["status"], "total_return": rep["total_return"]},
    }


def deflate_at_final_count(results: dict, trials_path: str) -> None:
    """The packages are logged one after another (C1 sees 15 trials, C3 17): re-deflate every
    Sharpe with the final count, so all of them pay for all the attempts."""
    n, var = read_trials(trials_path)
    for r in results.values():
        if (r.get("n_trades") or 0) > 1 and var > 0 and r.get("sr_per_trade") is not None:
            r["dsr_final"] = deflated_sharpe(r["sr_per_trade"], n, var, r["skew"], r["kurtosis"], r["n_trades"])
            r["n_trials_final"] = n


def choose_live(results: dict):
    """The pre-declared guard: deepest package with OOF EV > 0 and replay EV > 0."""
    for name in ORDER:
        r = results.get(name)
        if r and (r["expected_value"] or 0) > 0 and (r["replay"]["expected_value"] or 0) > 0:
            return name
    return None


def _pct(v, d=3):
    return "-" if v is None else f"{v * 100:+.{d}f}%"


def _num(v, d=3):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def write_results(results: dict, chosen, out: Path, base_quant: dict, as_of: str):
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"as_of": as_of, "declared": DECLARED, "chosen": chosen,
                                                  "results": results}, indent=2, default=str), encoding="utf-8")
    lines = [f"# Advisor packages: one evaluation ({as_of}, declared {DECLARED})", "",
             "| Config | Hash | Trades | Win | EV/trade | SR ann. | DSR (final trials) | Cal. Sharpe | Sortino | Max DD | "
             "Replay trades | Replay EV | Gate 0 |", "|" + "---|" * 13]
    for name, r in results.items():
        c, p = r["calendar"], r["replay"]
        lines.append(f"| {name} | `{r['config_hash']}` | {r['n_trades']} | {_pct(r['win_rate'], 1)} | "
                     f"{_pct(r['expected_value'])} | {_num(r['sr_annualized'], 2)} | "
                     f"{_num(r.get('dsr_final', r['dsr']))} ({r.get('n_trials_final', r['n_trials'])}) | "
                     f"{_num(c.get('sharpe'), 2)} | {_num(c.get('sortino'), 2)} | {_pct(c.get('max_drawdown'), 1)} | "
                     f"{p['closed']} | {_pct(p['expected_value'])} | {p['gate0']} |")
    lines += ["", "Guard (pre-declared): the deepest package whose out-of-sample EV/trade after costs and 24-month "
                  "replay EV/trade are both positive.", "",
              f"**Decision: {chosen or 'none passes - keep the current live config'}**"]
    if chosen:
        q = config_for(base_quant, chosen)
        lines += ["", "```yaml", f'strategy_label: "{LABELS[chosen]}"', "quant:",
                  *[f"  {k}: {json.dumps(v)}" for k, v in q.items()], "```"]
    for name, r in results.items():
        if r.get("admission"):
            lines.append(f"\n{name} admission decisions on the out-of-sample trades: {r['admission']}")
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="stocks_etl/config.yaml")
    ap.add_argument("--snapshot", default="docs/data", help="published docs/data folder (offline inputs)")
    ap.add_argument("--trials", default="docs/data/history/trials_log.csv", help="trial log the packages are added to")
    ap.add_argument("--out", default="research/advisor/out")
    ap.add_argument("--now", default=None, help="run as if the clock were this UTC time (ISO 8601)")
    ap.add_argument("--months", type=int, default=24)
    ap.add_argument("--only", nargs="*", default=None, help="subset of V4 C1 C2 C3")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    base = dict(cfg.get("quant") or {}, mc_paths=1000)
    cal = cfg.get("calendar") or "NYSE"
    symbols = universe_symbols(cfg)
    sectors = {t: s for s, ts in (cfg.get("universe") or {}).items() for t in ts}
    now = _utc_now(a.now)
    hist = os.path.join(a.snapshot, "history")
    prices = load_prices_offline(os.path.join(hist, "prices_history.csv"), cfg, symbols, now)
    prices, quality = validate_prices(prices, cal, now, base.get("benchmark", "SPY"))
    if quality.fatal:
        raise SystemExit("fatal data-quality problems: " + " | ".join(quality.fatal))
    prices, div = refresh_dividends(prices, symbols, os.path.join(hist, "dividends.csv"), offline=True)
    if not div["rows"]:   # the live labels credit dividends: judging the packages without them would not be the same test
        raise SystemExit("no history/dividends.csv in the snapshot: let the stocks ETL publish it in CI first")
    print(f"[ADVISOR] snapshot {prices['date'].max().date()} dividends={div}")

    configs = {"V4": base, **{n: config_for(base, n) for n in PACKAGES}}
    wanted = a.only or list(configs)
    feature_cache = {}
    results = {}
    for name in [n for n in ("V4", "C1", "C2", "C3") if n in wanted]:
        q = configs[name]
        key = _feature_key(q)
        if key not in feature_cache:
            print(f"\n[ADVISOR] features for {name} (point-in-time GARCH/HMM refits: the slow part)")
            feature_cache[key] = build_feature_frame(prices, q, a.snapshot, verbose=False)
        feats, meta = feature_cache[key]
        results[name] = evaluate_package(name, q, feats, meta, prices, cal, sectors, a.trials, a.months)
    deflate_at_final_count(results, a.trials)
    chosen = choose_live({k: v for k, v in results.items() if k != "V4"})
    write_results(results, chosen, Path(a.out), base, str(prices["date"].max().date()))


if __name__ == "__main__":
    main()
