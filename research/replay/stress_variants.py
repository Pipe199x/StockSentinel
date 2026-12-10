"""Stress-filter review: pre-declared variants, each backtested AND replayed, each logged as a trial.

    python -m research.replay.stress_variants

Why: the live rule opens no trade while the market-mood model says "stress" (stocks_etl/primary.py),
so the site has shown no picks since 2026-11-20. Written down 2026-12-10, before any run:

  L0 live                 the live config, unchanged (baseline; same hash as live, not a new trial)
  S1 trade_in_stress      stress_gate false: stress days produce candidates, full size
  S2 half_size_in_stress  stress_gate false + stress_size 0.5: stress trades at half the size

Guard (applied as written, never re-tuned): a variant passes only if its out-of-sample backtest
EV/trade after costs is ABOVE L0's on this same harness AND its 24-month replay EV/trade is > 0.
Stress-day replay trades are reported separately so the effect is visible.

Trials go to research/replay/out/trials_log.csv (a copy of the live log), never the real one.
Outputs: research/replay/out/stress_variants.json and stress_variants.md.
"""
import json
import os
import shutil

import yaml

from etl_common.corporate_actions import refresh_dividends
from research.replay.paper_replay import OUT, run_replay
from stocks_etl.pipeline import build_feature_frame
from stocks_etl.stocks_etl import load_prices_offline, universe_symbols

SNAPSHOT = "docs/data"   # the published prices, dividends and news: the same inputs the live model uses

VARIANTS = {
    "L0_live": {},
    "S1_trade_in_stress": {"stress_gate": False},
    "S2_half_size_in_stress": {"stress_gate": False, "stress_size": 0.5},
}


def _pct(v, d=3):
    return "-" if v is None else f"{v * 100:+.{d}f}%"


def _num(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


def main():
    cfg = yaml.safe_load(open("stocks_etl/config.yaml", encoding="utf-8"))
    qcfg = dict(cfg.get("quant") or {}, mc_paths=1000)
    cal = cfg.get("calendar")
    OUT.mkdir(parents=True, exist_ok=True)
    trials = OUT / "trials_log.csv"
    if not trials.exists():
        shutil.copy("docs/data/history/trials_log.csv", trials)

    hist = os.path.join(SNAPSHOT, "history")
    prices = load_prices_offline(os.path.join(hist, "prices_history.csv"), cfg, universe_symbols(cfg))
    prices, _ = refresh_dividends(prices, universe_symbols(cfg), os.path.join(hist, "dividends.csv"), offline=True)
    feats, meta = build_feature_frame(prices, qcfg, SNAPSHOT, verbose=False)

    results = {}
    for name, over in VARIANTS.items():
        print(f"\n=== {name}: {over} ===")
        s = run_replay(feats, meta, prices, dict(qcfg, **over), cal, trials_path=str(trials), tag=name)
        d = s["diagnostics"]
        results[name] = {"overrides": over, "backtest": s["backtest"],
                         "replay": {"closed": s["counts"]["closed"], "expected_value": s["expected_value"],
                                    "sr_per_trade": s["sr_per_trade"], "total_return": s["total_return"],
                                    "gate0": s["gate0"]["status"]},
                         "replay_by_market_regime": d.get("by_market_regime", {})}
        (OUT / "stress_variants.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    base_ev = results["L0_live"]["backtest"]["expected_value"]
    lines = ["| Variant | Backtest trades | Backtest EV/trade | DSR | Replay trades | Replay EV/trade | "
             "Replay stress trades | Replay stress EV/trade | Guard |", "|" + "---|" * 9]
    for name, r in results.items():
        b, p = r["backtest"], r["replay"]
        st = r["replay_by_market_regime"].get("stress", {})
        passes = "baseline" if name == "L0_live" else (
            "PASS" if (b["expected_value"] or -1) > (base_ev or 0) and (p["expected_value"] or -1) > 0 else "fail")
        lines.append(f"| {name} | {b['n_trades']} | {_pct(b['expected_value'])} | {_num(b['dsr'])} | {p['closed']} | "
                     f"{_pct(p['expected_value'])} | {st.get('n_trades', 0)} | {_pct(st.get('expected_value'))} | {passes} |")
    (OUT / "stress_variants.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
