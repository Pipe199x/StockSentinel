"""The key PR 4 guarantee: the backtest (portfolio.simulate) and the live bot replayed day by day
(paper.run_day -> portfolio.admit_live) admit the same trades, sizes and outcomes."""
import numpy as np
import pandas as pd

from stocks_etl.meta_model import build_events, position_size
from stocks_etl.paper import COLUMNS, run_day
from stocks_etl.portfolio import Ctx, simulate

CFG = {"portfolio": True, "strategies": ["momentum"], "barrier_mode": "live", "regime_source": "market",
       "momentum_horizon": 10, "k_tp": 1.5, "k_sl": 1.5, "cost_bps": 5, "kelly_fraction": 0.5,
       "target_vol": 0.20, "max_es_loss": 0.01, "max_gross": 0.25, "max_sector_gross": 0.15,
       "max_portfolio_es": 0.004, "streak_window": 30, "streak_alpha": 0.05, "streak_cooldown": 10,
       "sl_cooldown": 5, "post_shock_drop": -0.03, "post_shock_sessions": 10, "post_shock_scale": 0.5}
SECTORS = {"T0": "A", "T1": "A", "T2": "B", "T3": "B"}


def _feats(n=420, seed=7):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n, tz="UTC")
    regime = rng.choice([0, 1], n)
    out = []
    for k in range(4):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.017, n)))
        o = c * np.exp(rng.normal(0, 0.006, n))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.008, n)))
        l = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.008, n)))
        df = pd.DataFrame({"date": days, "ticker": f"T{k}", "open": o, "high": h, "low": l, "close": c,
                           "volume": 1e6, "dividends": 0.0})
        lp = np.log(df["close"])
        df["log_ret_1"], df["log_ret_20"] = lp.diff(), lp.diff(20)
        df["sigma_garch"] = df["log_ret_1"].rolling(20, min_periods=10).std()
        df["garch_nu"] = 6.0
        df["hurst"] = rng.uniform(0.45, 0.75, n)
        df["zscore"] = rng.normal(0, 1.2, n)
        df["half_life"] = rng.uniform(3, 30, n)
        df["regime"] = regime
        df["mkt_regime"] = regime
        out.append(df.iloc[25:])
    return pd.concat(out, ignore_index=True)


def test_backtest_and_live_replay_admit_identically():
    feats = _feats()
    ev, _ = build_events(feats, CFG)
    rng = np.random.default_rng(1)
    prob = rng.uniform(0.45, 0.85, len(ev))
    b = np.ones(len(ev))
    ctx = Ctx.from_feats(feats, "T0", SECTORS)
    bt = simulate(ev, prob, b, CFG, ctx)
    assert len(bt) > 20 and bt["admission"].str.contains("max_gross|max_sector|portfolio_es").any()

    # the same events as the live bot sees them, one session at a time
    pos = {t: pd.DatetimeIndex(g.sort_values("date")["date"]) for t, g in feats.groupby("ticker")}
    sig = []
    for r, p in zip(ev.itertuples(), prob):
        days = pos[r.ticker]
        i = days.get_loc(pd.Timestamp(r.start).tz_localize("UTC"))
        size, _ = position_size(p, r.sigma_garch, r.garch_nu, r.t_max, CFG)
        sig.append({"ticker": r.ticker, "as_of": str(r.start.date()), "side": int(r.side), "p_success": p,
                    "payoff_b": 1.0, "kelly_size_raw": size, "kelly_size": round(size, 4),
                    "sigma_garch": r.sigma_garch, "garch_nu": r.garch_nu, "t_max_days": int(r.t_max),
                    "market_p_stress_10": np.nan,
                    "tp": r.close * (1 + r.side * 1.5 * r.sigma_event), "sl": r.close * (1 - r.side * 1.5 * r.sigma_event),
                    "t_max_date": str((days[i + int(r.t_max)] if i + int(r.t_max) < len(days)
                                       else days[-1] + pd.offsets.BDay(i + int(r.t_max) - len(days) + 1)).date())})
    sig = pd.DataFrame(sig)
    prices = feats[["date", "ticker", "open", "high", "low", "close", "dividends"]]
    sessions = sorted(pd.to_datetime(feats["date"]).dt.tz_localize(None).dt.normalize().unique())
    ledger = pd.DataFrame(columns=COLUMNS)
    by_day = {d: g for d, g in sig.groupby("as_of")}
    for d in sessions:
        today = by_day.get(str(pd.Timestamp(d).date()), sig.iloc[0:0])
        upto = prices[pd.to_datetime(prices["date"]).dt.tz_localize(None) <= d]
        ledger, _ = run_day(ledger, upto, today, CFG, ctx, (), "h")

    # compare away from the end of the sample (positions still open there are not labelled events)
    cutoff = str(pd.Timestamp(sessions[-40]).date())
    live = ledger[(ledger["signal_date"] <= cutoff) & (ledger["status"] != "missed")]
    back = bt[bt["start"].dt.strftime("%Y-%m-%d") <= cutoff]
    k_live = {(r.ticker, r.signal_date): r for r in live.itertuples()}
    k_back = {(r.ticker, r.start.strftime("%Y-%m-%d")): r for r in back.itertuples()}
    assert set(k_live) == set(k_back)
    for k, r in k_back.items():
        lr = k_live[k]
        assert abs(float(lr.size) - r.size) < 1e-12                      # the ledger books the exact size
        assert lr.status == "closed" and abs(float(lr.ret_net) - r.ret_net) < 1e-12
