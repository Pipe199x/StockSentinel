"""Meta-labeling + validación honesta + señales del día.

Capa 1 (primary.py): dice el lado (comprar / vender / nada).
Capa 2 (aquí): un XGBClassifier estima P(la señal primaria acierta tras costos) y esa
probabilidad define el tamaño con Kelly fraccionado. Toda la evaluación es fuera de
muestra con Purged K-Fold + embargo y CPCV; el Deflated Sharpe castiga los intentos.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from xgboost import XGBClassifier

from stocks_etl.features import MODEL_FEATURES
from stocks_etl.labeling import triple_barrier, triple_barrier_live, triple_barrier_ohlc
from stocks_etl.primary import STRATEGY_NAMES, in_stress, primary_side
from stocks_etl.regime import REGIME_NAMES
from stocks_etl.risk import (
    cornish_fisher_var, es_cap, expected_max_losing_streak, kelly_fraction, max_losing_streak,
    mc_t_paths, streak_drawdown, var_es_t, vol_target_scale,
)
from stocks_etl.validation import (
    PurgedKFold, config_hash, cpcv_paths, cpcv_splits, deflated_sharpe, log_trial, min_sample_size, sharpe,
)

FEATURES = MODEL_FEATURES + ["side", "strategy"]


def feature_cols(cfg: dict) -> List[str]:
    """Meta-model inputs: the fixed list plus research-only extras (cfg['extra_features'])."""
    return FEATURES + [c for c in (cfg.get("extra_features") or []) if c not in FEATURES]


def _model(seed: int) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
        min_child_weight=5, random_state=seed, n_jobs=1, eval_metric="logloss",
    )


def _payoff_cfg(cfg: dict) -> float:
    return float(cfg.get("k_tp", 1.5)) / float(cfg.get("k_sl", 1.5))


@dataclass
class MetaFit:
    """A trained meta-model: XGBoost, an optional isotonic calibration and the payoff b that Kelly
    uses per strategy. With every advisor flag off it is exactly `_model(seed).fit(X, y)` and
    b = k_tp / k_sl, so nothing changes."""
    model: XGBClassifier
    cols: List[str]
    iso: Optional[object] = None
    payoff: Dict[int, float] = field(default_factory=dict)
    default_b: float = 1.0

    def predict(self, X: pd.DataFrame, strategy=None) -> Tuple[np.ndarray, np.ndarray]:
        p = self.model.predict_proba(X[self.cols])[:, 1]
        if self.iso is not None:
            p = np.asarray(self.iso.predict(p), dtype=float)
        s = np.zeros(len(X), dtype=int) if strategy is None else np.asarray(strategy, dtype=int)
        return p, np.array([self.payoff.get(int(k), self.default_b) for k in s], dtype=float)


def label_uniqueness(ev: pd.DataFrame) -> np.ndarray:
    """AFML average uniqueness of each label among the concurrent labels of the same ticker,
    normalized to mean 1: overlapping labels share information and should weigh less."""
    from stocks_etl.metrics import average_uniqueness
    grid = pd.DatetimeIndex(sorted(set(pd.to_datetime(ev["start"]).dt.normalize())
                                   | set(pd.to_datetime(ev["end"]).dt.normalize())))
    u = np.ones(len(ev))
    for _, idx in ev.groupby("ticker").indices.items():
        g = ev.iloc[idx]
        u[idx] = average_uniqueness(g["start"], g["end"], grid)
    return u / u.mean()


def _fit(X, y, seed: int, w=None) -> XGBClassifier:
    return _model(seed).fit(X, y) if w is None else _model(seed).fit(X, y, sample_weight=w)


def _isotonic(ev_train: pd.DataFrame, cfg: dict, seed: int, w):
    """Isotonic calibration on probabilities from an INNER purged K-fold of the training set
    only: the outer test fold never informs it (no leakage). None with too little data."""
    from sklearn.isotonic import IsotonicRegression
    if len(ev_train) < 200:
        return None
    cols = feature_cols(cfg)
    X, y = ev_train[cols], ev_train["label"].to_numpy()
    starts, ends = ev_train["start"].to_numpy(), ev_train["end"].to_numpy()
    inner = np.full(len(ev_train), np.nan)
    folds = PurgedKFold(int(cfg.get("calibration_folds", 3)), float(cfg.get("embargo_pct", 0.01)))
    for tr, te in folds.split(starts, ends):
        if len(tr) < 100 or len(np.unique(y[tr])) < 2:
            continue
        inner[te] = _fit(X.iloc[tr], y[tr], seed, None if w is None else w[tr]).predict_proba(X.iloc[te])[:, 1]
    ok = np.isfinite(inner)
    if ok.sum() < 200:
        return None
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(inner[ok], y[ok])


def _empirical_payoff(ev_train: pd.DataFrame, default_b: float) -> Dict[int, float]:
    """b per strategy = average winning ret_net / average losing |ret_net| on the training events
    (Kelly with the real reward/risk, not the barrier ratio: 16 Oct video)."""
    out = {}
    for s, g in ev_train.groupby("strategy"):
        r = g["ret_net"].astype(float)
        win, loss = r[r > 0], r[r < 0]
        out[int(s)] = float(win.mean() / -loss.mean()) if len(win) >= 20 and len(loss) >= 20 else default_b
    return out


def train_meta(ev_train: pd.DataFrame, cfg: dict, seed: int) -> MetaFit:
    """The one way every path trains the meta-model (OOF, CPCV, final, replay, stress test)."""
    cols = feature_cols(cfg)
    w = label_uniqueness(ev_train) if cfg.get("sample_weights") == "uniqueness" else None
    model = _fit(ev_train[cols], ev_train["label"].to_numpy(), seed, w)
    iso = _isotonic(ev_train, cfg, seed, w) if cfg.get("calibration") == "isotonic" else None
    b = _payoff_cfg(cfg)
    payoff = _empirical_payoff(ev_train, b) if cfg.get("payoff") == "empirical" else {}
    return MetaFit(model, cols, iso, payoff, b)


def build_events(feats: pd.DataFrame, cfg: dict, resolver=None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Une señal primaria + triple barrera. Devuelve (eventos etiquetados, última fila por ticker).

    cfg['barrier_mode'] (por defecto 'live', la ejecución del bot de paper trading):
      - 'live': entrada a la apertura siguiente, barreras intradía (triple_barrier_live);
      - 'intraday': entrada al cierre, barreras sobre máximos/mínimos (triple_barrier_ohlc);
        ``resolver(ticker, date, tp_price, sl_price, side)`` desempata días con doble toque;
      - 'close': entrada y barreras sobre cierres (triple_barrier).
    Columna ``eligible`` en feats (investigación): solo se generan eventos en días en que el
    ticker pertenecía al universo point-in-time (sin sesgo de supervivencia).
    """
    k_tp, k_sl = float(cfg.get("k_tp", 1.5)), float(cfg.get("k_sl", 1.5))
    cost = 2 * float(cfg.get("cost_bps", 5)) / 1e4
    mode = cfg.get("barrier_mode", "live")
    intraday = mode == "intraday"
    global_last = feats["date"].max()
    events, latest = [], []
    for tkr, f in feats.groupby("ticker", sort=False):
        f = f.sort_values("date").reset_index(drop=True)
        f = pd.concat([f, primary_side(f, cfg)], axis=1)
        f["sigma_event"] = f["sigma_garch"] * np.sqrt(f["t_max"])
        latest.append(f.iloc[[-1]])
        mask = f["side"].to_numpy() != 0
        if "eligible" in f.columns:
            mask &= f["eligible"].fillna(False).to_numpy(dtype=bool)
        pos = np.flatnonzero(mask)
        if len(pos) == 0:
            continue
        args = (pos, f["side"].to_numpy()[pos], f["sigma_event"].to_numpy()[pos], k_tp, k_sl,
                f["t_max"].to_numpy()[pos])
        if mode == "live":
            # cash dividends (split-adjusted) with ex-date in (entry, exit]: longs receive them, shorts pay
            div = f["dividends"].to_numpy(dtype=float) if "dividends" in f else None
            tb = triple_barrier_live(f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy(),
                                     f["close"].to_numpy(), *args,
                                     series_ended=bool(f["date"].iloc[-1] < global_last), div=div)
        elif intraday:
            dates = f["date"].to_numpy()
            resolve = None
            if resolver is not None:
                resolve = (lambda p, tp_px, sl_px, s, _t=tkr, _d=dates:
                           resolver(_t, pd.Timestamp(_d[p]), tp_px, sl_px, s))
            tb = triple_barrier_ohlc(f["open"].to_numpy(), f["high"].to_numpy(), f["low"].to_numpy(),
                                     f["close"].to_numpy(), *args, resolve=resolve,
                                     series_ended=bool(f["date"].iloc[-1] < global_last))
        else:
            tb = triple_barrier(f["close"].to_numpy(), *args)
        ev = f.iloc[pos].reset_index(drop=True)
        ev["start"] = ev["date"]
        ev["end"] = f["date"].to_numpy()[tb["end_pos"].to_numpy()]
        ev["ret"] = tb["ret"].to_numpy()
        ev["barrier"] = tb["barrier"].to_numpy()
        if "ambiguous" in tb:
            ev["ambiguous"] = tb["ambiguous"].to_numpy()
        for k in ("entry_px", "exit_px", "div"):
            if k in tb:
                ev[k] = tb[k].to_numpy()
        events.append(ev)
    ev = pd.concat(events, ignore_index=True) if events else pd.DataFrame()
    if not ev.empty:
        ev = ev[ev["barrier"] != "open"].copy()
        ev["start"] = ev["start"].dt.tz_localize(None)
        ev["end"] = pd.to_datetime(ev["end"]).dt.tz_localize(None)
        ev["ret_net"] = ev["ret"] - cost
        ev["label"] = (ev["ret_net"] > 0).astype(int)
        ev = ev.sort_values(["start", "ticker"]).reset_index(drop=True)
    return ev, pd.concat(latest, ignore_index=True)


KELLY_FRACTION_MAX = 0.5   # never full Kelly (advisor, 16 Oct video): a hard guard, not a setting


def position_size(p: float, sigma: float, nu: float, t_max: float, cfg: dict,
                  payoff: Optional[float] = None, stress: bool = False) -> Tuple[float, str]:
    """½ Kelly × objetivo de volatilidad, recortado para que el Expected Shortfall (1%) de la
    operación no cueste más de `max_es_loss` del capital. Devuelve (tamaño, límite activo).
    payoff: b de Kelly (por defecto k_tp / k_sl)."""
    b = float(payoff) if payoff is not None else _payoff_cfg(cfg)
    frac = min(float(cfg.get("kelly_fraction", 0.5)), KELLY_FRACTION_MAX)
    size = kelly_fraction(p, b, frac) * vol_target_scale(sigma, float(cfg.get("target_vol", 0.20)))
    if stress:   # only reachable with stress_gate: false (opt-in); 1.0 keeps the size unchanged
        size *= float(cfg.get("stress_size", 1.0))
    max_loss = cfg.get("max_es_loss")
    if max_loss and size > 0:
        cap = es_cap(sigma, nu, t_max, float(max_loss))
        if cap < size:
            return cap, "es"
    return size, "kelly"


# Crisis windows inside the traded history (Massive's rolling 10-year window starts in
# 2016 and the first 500 sessions are training only, so 2008 cannot be tested here).
STRESS_WINDOWS = {
    "COVID crash": ("2020-02-19", "2020-04-30"),
    "2022 bear market": ("2022-01-03", "2022-10-12"),
    "April 2025 sell-off": ("2025-04-02", "2025-04-30"),
}


def _stress_windows(trades: pd.DataFrame, feats: pd.DataFrame, bench: str) -> Dict:
    """Operaciones fuera de muestra que empezaron dentro de cada crisis, y el retorno del
    benchmark en ese periodo como contexto. Una ventana sin datos se marca covered=False."""
    spy = feats.loc[feats["ticker"] == bench, ["date", "close"]].copy()
    spy["date"] = pd.to_datetime(spy["date"]).dt.tz_localize(None)
    spy = spy.set_index("date")["close"]
    out = {}
    for name, (a, b) in STRESS_WINDOWS.items():
        a, b = pd.Timestamp(a), pd.Timestamp(b)
        px = spy[(spy.index >= a) & (spy.index <= b)]
        row = {"from": str(a.date()), "to": str(b.date()), "covered": bool(len(px) > 1),
               "benchmark_return": float(px.iloc[-1] / px.iloc[0] - 1) if len(px) > 1 else None,
               "n_trades": 0, "win_rate": None, "expected_value": None, "pnl_sum": 0.0}
        if not trades.empty:
            t = trades[(trades["start"] >= a) & (trades["start"] <= b)]
            if len(t):
                wins = t["ret_net"] > 0
                row.update({"n_trades": int(len(t)), "win_rate": float(wins.mean()),
                            "expected_value": float(t["ret_net"].mean()), "pnl_sum": float(t["pnl"].sum())})
        out[name] = row
    return out


def sequential_trades(ev: pd.DataFrame, prob: np.ndarray, cfg: dict, use_meta: bool = True,
                      payoff: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Backtest sin solapamiento: por ticker, una posición a la vez hasta tocar barrera.

    Con meta-modelo: se opera si Kelly > 0 (p > 1 / (1 + b); con b = 1, p > 0.5) y el tamaño es
    Kelly fraccionado × objetivo de volatilidad. Sin él (línea base primaria): tamaño 1.
    """
    rows = []
    d = ev.assign(prob=prob, kelly_b=payoff if payoff is not None else _payoff_cfg(cfg))
    if "garch_nu" not in d:
        d["garch_nu"] = np.nan
    for tkr, g in d.groupby("ticker", sort=False):
        busy_until = None
        for r in g.sort_values("start").itertuples():
            if busy_until is not None and r.start <= busy_until:
                continue
            if use_meta:
                if not np.isfinite(r.prob) or kelly_fraction(r.prob, r.kelly_b, 1.0) <= 0:
                    continue
                size, _ = position_size(r.prob, r.sigma_garch, r.garch_nu, r.t_max, cfg, payoff=r.kelly_b,
                                        stress=in_stress(r, cfg))
                if size <= 0:
                    continue
            else:
                size = 1.0
            rows.append({"ticker": tkr, "start": r.start, "end": r.end, "side": r.side, "strategy": r.strategy,
                         "regime": r.mkt_regime, "size": size, "ret_net": r.ret_net, "pnl": size * r.ret_net,
                         "barrier": r.barrier, "entry_px": getattr(r, "entry_px", np.nan),
                         "exit_px": getattr(r, "exit_px", np.nan), "div": getattr(r, "div", 0.0)})
            busy_until = r.end
    return pd.DataFrame(rows)


def _trade_stats(trades: pd.DataFrame) -> Dict:
    if trades.empty:
        return {"n_trades": 0}
    pnl = trades["pnl"].to_numpy()
    years = max((trades["end"].max() - trades["start"].min()).days / 365.25, 1e-9)
    sr = sharpe(pnl)
    wins = (trades["ret_net"] > 0).to_numpy()
    win_rate = float(wins.mean())
    avg_win = float(trades.loc[wins, "ret_net"].mean()) if wins.any() else 0.0
    avg_loss = float(-trades.loc[~wins, "ret_net"].mean()) if (~wins).any() else 0.0
    return {
        "n_trades": int(len(trades)),
        "years": round(years, 2),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        # esperanza matemática por trade: P(ganar)·ganancia media - P(perder)·pérdida media
        "expected_value": win_rate * avg_win - (1 - win_rate) * avg_loss,
        "sr_per_trade": sr,
        "sr_annualized": sr * math.sqrt(len(trades) / years),
        "skew": float(skew(pnl)) if len(pnl) > 2 else 0.0,
        "kurtosis": float(kurtosis(pnl, fisher=False)) if len(pnl) > 3 else 3.0,
        "max_losing_streak": max_losing_streak(wins),
    }


def trades_for(ev: pd.DataFrame, prob: np.ndarray, payoff: np.ndarray, cfg: dict, ctx=None) -> pd.DataFrame:
    """The backtest engine: the portfolio rules (C1+) when `portfolio` is on, otherwise the legacy
    per-ticker backtest (unchanged)."""
    if cfg.get("portfolio"):
        from stocks_etl.portfolio import simulate
        return simulate(ev, prob, payoff, cfg, ctx)
    return sequential_trades(ev, prob, cfg, payoff=payoff)


def evaluate(ev: pd.DataFrame, cfg: dict, ctx=None) -> Tuple[Dict, np.ndarray]:
    """Purged K-Fold (OOF) + CPCV. Devuelve (informe, probabilidades OOF)."""
    seed = int(cfg.get("seed", 42))
    y = ev["label"].to_numpy()
    starts, ends = ev["start"].to_numpy(), ev["end"].to_numpy()
    emb = float(cfg.get("embargo_pct", 0.01))
    strat = ev["strategy"].to_numpy()

    oof = np.full(len(ev), np.nan)
    pay = np.full(len(ev), _payoff_cfg(cfg))
    folds = []
    for tr, te in PurgedKFold(int(cfg.get("n_splits", 5)), emb).split(starts, ends):
        fit = train_meta(ev.iloc[tr], cfg, seed)
        oof[te], pay[te] = fit.predict(ev.iloc[te], strat[te])
        fold_trades = trades_for(ev.iloc[te], oof[te], pay[te], cfg, ctx)
        folds.append({
            "test_from": str(pd.Timestamp(starts[te[0]]).date()),
            "test_to": str(pd.Timestamp(starts[te[-1]]).date()),
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "accuracy": float(((oof[te] > 0.5) == y[te]).mean()),
            "sr_per_trade": sharpe(fold_trades["pnl"]) if not fold_trades.empty else 0.0,
        })

    # CPCV: muchos caminos históricos en lugar de uno solo -> distribución de Sharpe
    n_groups, k_test = int(cfg.get("cpcv_groups", 6)), int(cfg.get("cpcv_k", 2))
    split_results = []
    for tr, te, test_groups, group_of in cpcv_splits(starts, ends, n_groups, k_test, emb):
        fit = train_meta(ev.iloc[tr], cfg, seed)
        p, b = fit.predict(ev.iloc[te], strat[te])
        per_group = {g: (te[group_of[te] == g], p[group_of[te] == g], b[group_of[te] == g]) for g in test_groups}
        split_results.append((test_groups, per_group))
    path_srs = []
    for path in cpcv_paths(split_results, n_groups, k_test):
        idx = np.concatenate([path[g][0] for g in sorted(path)])
        prob = np.concatenate([path[g][1] for g in sorted(path)])
        b = np.concatenate([path[g][2] for g in sorted(path)])
        t = trades_for(ev.iloc[idx], prob, b, cfg, ctx)
        path_srs.append(sharpe(t["pnl"]) if not t.empty else 0.0)

    meta_trades = trades_for(ev, oof, pay, cfg, ctx)
    base_trades = sequential_trades(ev, np.ones(len(ev)), cfg, use_meta=False)
    return {"folds": folds, "cpcv_path_sr": path_srs,
            "meta": _trade_stats(meta_trades), "primary": _trade_stats(base_trades),
            "_meta_trades": meta_trades, "_oof_payoff": pay}, oof


def _nth_trading_day(as_of: pd.Timestamp, n: int, cal_name: Optional[str]) -> str:
    """n-ésima sesión bursátil estrictamente posterior a as_of (festivos excluidos)."""
    start = (as_of + pd.Timedelta(days=1)).date()
    end = (as_of + pd.Timedelta(days=n * 2 + 14)).date()
    if cal_name:
        try:
            import pandas_market_calendars as mcal
            sched = mcal.get_calendar(cal_name).schedule(start_date=start, end_date=end)
            if len(sched) >= n:
                return sched.index[n - 1].strftime("%Y-%m-%d")
        except Exception:
            pass
    return (as_of + pd.offsets.BDay(n)).strftime("%Y-%m-%d")


def _risk_row(f_hist: pd.DataFrame, garch: Dict, cfg: dict) -> Dict:
    """Next-day risk from the point-in-time GARCH that also sizes the trade (sigma_next is its
    one-step forecast; the sigma_t used for barriers and size is published as sigma_garch)."""
    sigma, nu, mu = garch["sigma_next"], garch["nu"], garch["mu"]
    r = f_hist["log_ret_1"].dropna().iloc[-252:]
    v95 = var_es_t(sigma, nu, 0.05, mu)
    v99 = var_es_t(sigma, nu, 0.01, mu)
    horizon = int(cfg.get("mc_horizon", 20))
    paths = mc_t_paths(mu, sigma, nu, horizon, int(cfg.get("mc_paths", 10000)), int(cfg.get("seed", 42)))
    return {
        "sigma_next": sigma,
        "garch_persistence": garch["persistence"],
        "garch_nu": nu,
        "var_95": v95["var"],
        "es_99": v99["es"],
        "var_95_cornish_fisher": cornish_fisher_var(sigma, float(skew(r)), float(kurtosis(r)), 0.05, mu),
        "mc_horizon_days": horizon,
        "mc_p05": float(np.percentile(paths, 5)),
        "mc_p50": float(np.percentile(paths, 50)),
        "mc_p95": float(np.percentile(paths, 95)),
        "mc_prob_loss_10pct": float((paths <= -0.10).mean()),
    }


def _oof_probs(ev: pd.DataFrame, cfg: dict, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Out-of-fold probabilities (and Kelly payoffs) with Purged K-Fold for a given model seed."""
    starts, ends = ev["start"].to_numpy(), ev["end"].to_numpy()
    oof = np.full(len(ev), np.nan)
    pay = np.full(len(ev), _payoff_cfg(cfg))
    strat = ev["strategy"].to_numpy()
    for tr, te in PurgedKFold(int(cfg.get("n_splits", 5)), float(cfg.get("embargo_pct", 0.01))).split(starts, ends):
        oof[te], pay[te] = train_meta(ev.iloc[tr], cfg, seed).predict(ev.iloc[te], strat[te])
    return oof, pay


def stability(ev: pd.DataFrame, cfg: dict, seeds, n_trials: int, var_sr: float, ctx=None) -> Dict:
    """How much the headline numbers move with the model seed alone (not trials: nothing is
    logged). The same config on the same prices also moved between Windows and Linux CI."""
    runs = []
    for sd in seeds:
        st = _trade_stats(trades_for(ev, *_oof_probs(ev, cfg, int(sd)), cfg, ctx))
        dsr = (deflated_sharpe(st["sr_per_trade"], n_trials, var_sr, st["skew"], st["kurtosis"], st["n_trades"])
               if st.get("n_trades", 0) > 1 else None)
        runs.append({"seed": int(sd), "n_trades": st.get("n_trades"), "sr_per_trade": st.get("sr_per_trade"),
                     "expected_value": st.get("expected_value"), "dsr": dsr})
    vals = lambda k: [r[k] for r in runs if r[k] is not None]  # noqa: E731
    return {"runs": runs, "sr_range": [min(vals("sr_per_trade")), max(vals("sr_per_trade"))] if vals("sr_per_trade") else None,
            "dsr_range": [min(vals("dsr")), max(vals("dsr"))] if vals("dsr") else None}


def _thesis(r, p: float) -> str:
    """The advisor's first question: can you explain simply how the profit is generated?"""
    reg = REGIME_NAMES.get(int(r.mkt_regime)) if pd.notna(r.mkt_regime) else "unknown"
    if int(r.strategy) == 1:
        return (f"Momentum: 20-session return {np.expm1(r.log_ret_20):+.1%} with Hurst {r.hurst:.2f} >= 0.5 "
                f"(moves tend to persist); market regime {reg}; meta-model P(success after costs) {p:.0%}.")
    return (f"Mean reversion: z-score {r.zscore:+.2f} with half-life {r.half_life:.0f} sessions and Hurst "
            f"{r.hurst:.2f} < 0.5 (moves tend to revert); market regime {reg}; P(success after costs) {p:.0%}.")


def make_signals(feats: pd.DataFrame, meta: Dict[str, Dict], cfg: dict, cal_name: Optional[str] = None,
                 trials_path: Optional[str] = None, resolver=None, return_internals: bool = False,
                 sectors: Optional[Dict[str, str]] = None):
    """Punto de entrada: devuelve (señales del día por ticker, informe de validación).

    return_internals=True añade un tercer elemento {events, meta_trades, ctx, oof_wins} para la
    capa de medición y la admisión en vivo; las señales y el informe no cambian."""
    seed = int(cfg.get("seed", 42))
    ev, latest = build_events(feats, cfg, resolver=resolver)
    if len(ev) < 200:
        raise SystemExit(f"Solo {len(ev)} eventos etiquetados: muestra insuficiente para validar")
    ctx = None
    if cfg.get("portfolio"):
        from stocks_etl.portfolio import Ctx
        ctx = Ctx.from_feats(feats, cfg.get("benchmark", "SPY"), sectors)
    report, oof = evaluate(ev, cfg, ctx)
    meta_trades = report.pop("_meta_trades")
    report.pop("_oof_payoff", None)

    cols = feature_cols(cfg)
    final = train_meta(ev, cfg, seed)
    importance = dict(sorted(zip(cols, final.model.feature_importances_.astype(float)), key=lambda kv: -kv[1]))

    k_tp, k_sl = float(cfg.get("k_tp", 1.5)), float(cfg.get("k_sl", 1.5))
    rows = []
    for r in latest.itertuples():
        as_of = pd.Timestamp(r.date)
        last_close = float(r.close)
        side = int(r.side)
        p, b = None, _payoff_cfg(cfg)
        size, limit = 0.0, None
        if side != 0 and pd.notna(r.sigma_event):
            x = pd.DataFrame([{c: getattr(r, c) for c in cols}])
            pp, bb = final.predict(x, [int(r.strategy)])
            p, b = float(pp[0]), float(bb[0])
            nu = getattr(r, "garch_nu", np.nan)
            size, limit = position_size(p, r.sigma_garch, nu if pd.notna(nu) else meta[r.ticker]["garch"]["nu"],
                                        r.t_max, cfg, payoff=b, stress=in_stress(r, cfg))
        regime = int(r.regime) if pd.notna(r.regime) else None
        row = {
            "ticker": r.ticker,
            "as_of": as_of.strftime("%Y-%m-%d"),
            "last_close": last_close,
            "regime": REGIME_NAMES.get(regime),
            "p_stress": float(r.p_stress) if pd.notna(r.p_stress) else None,
            "market_regime": REGIME_NAMES.get(int(r.mkt_regime)) if pd.notna(r.mkt_regime) else None,
            "market_p_stress": float(r.mkt_p_stress) if pd.notna(r.mkt_p_stress) else None,
            "hurst": float(r.hurst) if pd.notna(r.hurst) else None,
            "half_life": float(r.half_life) if pd.notna(r.half_life) else None,
            "zscore": float(r.zscore) if pd.notna(r.zscore) else None,
            "strategy": STRATEGY_NAMES[int(r.strategy)],
            "side": side,
            "p_success": p,
            "payoff_b": b,
            "kelly_size_raw": float(size),
            "kelly_size": round(size, 4),
            "size_limit": limit if size > 0 else None,
            "tp": last_close * (1 + side * k_tp * r.sigma_event) if side else None,
            "sl": last_close * (1 - side * k_sl * r.sigma_event) if side else None,
            "t_max_days": int(r.t_max) if side else None,
            "t_max_date": _nth_trading_day(as_of, int(r.t_max), cal_name) if side else None,
        }
        row.update(_risk_row(feats[feats["ticker"] == r.ticker], meta[r.ticker]["garch"], cfg))
        row["sigma_garch"] = float(r.sigma_garch) if pd.notna(r.sigma_garch) else None  # sizes the trade
        # The advisor's four questions before any investment: how is the profit made (thesis),
        # what do I lose in the worst case (stop and Expected Shortfall as % of equity), which
        # system is behind it (rule + config hash in the report), and who else bears the risk
        # (nobody: paper trading). Informational: size and side do not change.
        traded = bool(side and size > 0)
        nu_t = getattr(r, "garch_nu", np.nan)
        nu_t = nu_t if pd.notna(nu_t) else meta[r.ticker]["garch"]["nu"]
        row.update({
            "thesis": _thesis(r, p) if side and p is not None else None,
            "risk_to_stop_pct_equity": float(size * k_sl * r.sigma_event) if traded else 0.0,
            "es_trade_pct_equity": (float(size * var_es_t(r.sigma_garch * np.sqrt(float(r.t_max)), nu_t, 0.01)["es"])
                                    if traded else 0.0),
            "market_p_stress_10": (float(r.mkt_p_stress_10) if "mkt_p_stress_10" in latest
                                   and pd.notna(r.mkt_p_stress_10) else None),
        })
        rows.append(row)
    signals = pd.DataFrame(rows)

    m = report["meta"]
    model_cfg = {k: cfg.get(k) for k in sorted(cfg) if k not in ("mc_paths",)}
    n_trials, var_sr_trials = (log_trial(trials_path, model_cfg, m.get("sr_per_trade", 0.0), m.get("n_trades", 0),
                                         str(feats["date"].max().date())) if trials_path else (1, 0.0))
    var_sr = var_sr_trials if n_trials > 1 and var_sr_trials > 0 else float(np.var(report["cpcv_path_sr"], ddof=1))
    if m.get("n_trades", 0) > 1:
        m["dsr"] = deflated_sharpe(m["sr_per_trade"], n_trials, var_sr, m["skew"], m["kurtosis"], m["n_trades"])
        m["expected_streak"] = expected_max_losing_streak(m["win_rate"], m["n_trades"])
        m["streak_drawdown_1pct"] = streak_drawdown(m["expected_streak"], 0.01)
        m["streak_drawdown_5pct"] = streak_drawdown(m["expected_streak"], 0.05)
        m["min_trades_for_edge"] = min_sample_size(max(m["win_rate"], 0.501))

    by_regime = meta_trades.groupby("regime").size() if not meta_trades.empty else pd.Series(dtype=int)
    report.update({
        "config_hash": config_hash(model_cfg),
        "n_events": int(len(ev)),
        "n_trials": n_trials,
        "var_sr_used": var_sr,
        "dsr_threshold": 0.95,
        "edge_is_significant": bool(m.get("dsr", 0) > 0.95),
        "trades_by_regime": {REGIME_NAMES.get(int(k), str(k)): int(v) for k, v in by_regime.items()},
        # el estrés no se opera por diseño; la cobertura que importa es la de los regímenes operados
        "regimes_undercovered": [REGIME_NAMES[k] for k in (0, 1) if int(by_regime.get(k, 0)) < 30],
        "feature_importance": importance,
        "correlation": _correlation_regimes(feats, cfg.get("benchmark", "SPY")),
        "stress_windows": _stress_windows(meta_trades, feats, cfg.get("benchmark", "SPY")),
        "config": model_cfg,
        # lo que esta validación NO cubre; se publica para no vender un backtest perfecto
        "limitations": [
            ("Survivorship bias: the live universe is 21 companies alive today plus 4 ETFs. A point-in-time test "
             "including delisted stocks (research/massive, M2) did not reach DSR 0.95."),
            ("History is Massive's rolling 10-year window (it starts in late 2016 and moves forward daily): the 2008 "
             "crisis is not tested."),
            ("GARCH and HMM parameters are refitted once a year using only earlier data (point-in-time); "
             "the first %d sessions are training only and are never traded." % int(cfg.get("pit_min_train", 500)))
            if cfg.get("pit_refit") else
            "GARCH and HMM parameters are fitted on the full history; the volatility and regime series themselves are filtered (past-only).",
            "The per-asset HMM can switch between two near-equally likely fits as data arrives; only the market (SPY) regime gates trading, and it is stable.",
            "Daily bars only: no volume bars, order book or intraday sessions.",
            ("Trades enter at the next session's open and barriers use intraday highs/lows, exactly like the paper ledger; a day that touches both counts as the stop." if cfg.get("barrier_mode") == "live" else "Barriers are checked on daily closes, not intraday highs/lows."),
            "With few trials the DSR is close to a Probabilistic Sharpe Ratio against zero.",
        ],
    })
    if return_internals:
        done = meta_trades[meta_trades["barrier"] != "entry_gap"] if len(meta_trades) else meta_trades
        oof_wins = (done["ret_net"] > 0).tolist() if len(done) else []
        return signals, report, {"events": ev, "meta_trades": meta_trades, "ctx": ctx, "oof_wins": oof_wins}
    return signals, report


def _correlation_regimes(feats: pd.DataFrame, bench: str) -> Dict:
    """Correlación media entre activos en días normales vs días de estrés del mercado.

    En crisis las correlaciones se disparan: la diversificación que importa es la de ese día.
    """
    wide = feats.pivot(index="date", columns="ticker", values="log_ret_1").dropna(how="all")

    def avg_corr(w: pd.DataFrame) -> Optional[float]:
        if len(w) < 20:
            return None
        c = w.corr().to_numpy()
        return float(c[~np.eye(len(c), dtype=bool)].mean())

    out = {"all_days": avg_corr(wide)}
    if bench in wide.columns:
        reg = feats[feats["ticker"] == bench].set_index("date")["regime"].reindex(wide.index)
        out["market_stress_days"] = avg_corr(wide[reg == 2])
        out["market_calm_days"] = avg_corr(wide[reg == 0])
        out["n_stress_days"] = int((reg == 2).sum())
    return out
