"""Portfolio-level risk discipline (advisor package C1).

One admission core, `admit_day`, decides every new position in the backtest (`simulate`, used by
the out-of-fold and every CPCV path), the live paper ledger and the replay (`admit_live`), so the
three apply identical rules to identical inputs. Active only when the quant config sets
`portfolio: true`; otherwise the legacy per-ticker backtest is used and nothing changes.

Each day, after closing every position that exited, candidates are ranked by P(success) and:
  1. busy        one position per ticker at a time;
  2. sl_cooldown no re-entry for `sl_cooldown` sessions after a stop-loss on that ticker
                 (no revenge trading, 15 Sep video);
  3. breaker     the statistically calibrated losing-streak circuit breaker: pause new entries
                 for `streak_cooldown` sessions when the current run of losses would happen less
                 than `streak_alpha` of the time within `streak_window` trades at the estimated
                 win rate (exact Markov DP, stocks_etl.metrics.p_run_at_least);
  4. size        1/2 Kelly x volatility target, per-trade Expected Shortfall cap (as before),
                 x `post_shock_scale` in the `post_shock_sessions` after a benchmark day <= -4%
                 (8 Nov video), x (1 - P(stress within 10 sessions)) when `stress_haircut_horizon`
                 is set (C3);
  5. caps        gross exposure <= `max_gross`, per bucket (sector / broad equity / gold / rates)
                 <= `max_sector_gross`, and the portfolio's 1-day Expected Shortfall (99%) under
                 market-stress correlations <= `max_portfolio_es` (closed form, 21 Oct video).
Every decision records which rule bound it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from stocks_etl.book import risk_bucket
from stocks_etl.metrics import streak_threshold
from stocks_etl.risk import var_es_t

MIN_SIZE = 1e-4


@dataclass(frozen=True)
class Rules:
    enabled: bool = False
    max_gross: float = 1.0
    max_sector_gross: float = 0.30
    max_portfolio_es: Optional[float] = 0.03
    streak_alpha: float = 0.05
    streak_window: int = 30
    streak_cooldown: int = 10
    sl_cooldown: int = 5
    post_shock_drop: float = -0.04
    post_shock_sessions: int = 10
    post_shock_scale: float = 0.5
    stress_haircut: bool = False
    prior_n: int = 50
    p0: float = 0.5          # break-even win rate 1 / (1 + k_tp / k_sl): the breaker's prior

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Rules":
        b = float(cfg.get("k_tp", 1.5)) / float(cfg.get("k_sl", 1.5))
        return cls(
            enabled=bool(cfg.get("portfolio", False)),
            max_gross=float(cfg.get("max_gross", 1.0)),
            max_sector_gross=float(cfg.get("max_sector_gross", 0.30)),
            max_portfolio_es=(float(cfg["max_portfolio_es"]) if cfg.get("max_portfolio_es") is not None else None),
            streak_alpha=float(cfg.get("streak_alpha", 0.05)),
            streak_window=int(cfg.get("streak_window", 30)),
            streak_cooldown=int(cfg.get("streak_cooldown", 10)),
            sl_cooldown=int(cfg.get("sl_cooldown", 5)),
            post_shock_drop=float(cfg.get("post_shock_drop", -0.04)),
            post_shock_sessions=int(cfg.get("post_shock_sessions", 10)),
            post_shock_scale=float(cfg.get("post_shock_scale", 0.5)),
            stress_haircut=cfg.get("stress_haircut_horizon") is not None,
            p0=1.0 / (1.0 + b),
        )


@dataclass
class Pos:
    ticker: str
    side: int
    size: float
    sigma: float          # daily sigma at the signal (point-in-time GARCH), for the portfolio ES
    nu: float
    bucket: str


def _day(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t).normalize()


class Ctx:
    """Market context the rules need: the session grid, the benchmark's daily returns (post-shock
    window) and point-in-time stress-day correlations (yearly, from earlier data only)."""

    def __init__(self, sessions, bench_ret: Optional[pd.Series] = None, corr_segments=None,
                 sectors: Optional[Dict[str, str]] = None):
        self.sessions = pd.DatetimeIndex(sorted({_day(d) for d in sessions}))
        self.bench = (pd.Series(bench_ret).reindex(self.sessions).to_numpy(float)
                      if bench_ret is not None else np.full(len(self.sessions), np.nan))
        self.corr_segments = corr_segments or []        # [(start_day, {ticker: i}, C)]
        self.sectors = sectors or {}
        self.sig: Dict[Tuple[str, pd.Timestamp], Tuple[float, float]] = {}   # (ticker, day) -> (sigma, nu)

    def sigma_at(self, ticker: str, day) -> Tuple[float, float]:
        return self.sig.get((ticker, _day(day)), (np.nan, np.nan))

    def sidx(self, day) -> int:
        """Index of the session on/after `day` (exact for session days)."""
        return int(self.sessions.searchsorted(_day(day), side="left"))

    def post_shock(self, di: int, rules: Rules) -> bool:
        lo = max(0, di - rules.post_shock_sessions + 1)
        w = self.bench[lo:di + 1]
        return bool(np.any(np.isfinite(w) & (w <= rules.post_shock_drop)))

    def corr(self, day, tickers: Sequence[str]) -> np.ndarray:
        n = len(tickers)
        seg = None
        d = _day(day)
        for start, index, C in self.corr_segments:
            if start <= d:
                seg = (index, C)
        if seg is None:
            return np.ones((n, n))
        index, C = seg
        out = np.ones((n, n))
        for i, a in enumerate(tickers):
            for j, b in enumerate(tickers):
                if i != j and a in index and b in index:
                    out[i, j] = C[index[a], index[b]]
        np.fill_diagonal(out, 1.0)
        return out

    @classmethod
    def from_feats(cls, feats: pd.DataFrame, bench: str = "SPY", sectors: Optional[Dict[str, str]] = None,
                   min_stress_days: int = 60, shrink: float = 0.2) -> "Ctx":
        f = feats.copy()
        f["day"] = pd.to_datetime(f["date"])
        if f["day"].dt.tz is not None:
            f["day"] = f["day"].dt.tz_convert("UTC").dt.tz_localize(None)
        f["day"] = f["day"].dt.normalize()
        sessions = f["day"].unique()
        b = f[f["ticker"] == bench].set_index("day").sort_index()
        bench_ret = np.expm1(b["log_ret_1"]) if len(b) else None
        wide = f.pivot(index="day", columns="ticker", values="log_ret_1").sort_index()
        reg = b["mkt_regime"] if "mkt_regime" in b else (b["regime"] if len(b) else None)
        segments = []
        if reg is not None and len(wide):
            years = sorted({d.year for d in wide.index})
            for y in years[1:]:
                start = wide.index[wide.index.year == y][0]
                past = wide[(wide.index < start)]
                stress = past[reg.reindex(past.index) == 2]
                if len(stress) < min_stress_days:
                    continue
                C = stress.corr().fillna(1.0).to_numpy()
                C = (1 - shrink) * C + shrink * np.ones_like(C)
                np.fill_diagonal(C, 1.0)
                segments.append((start, {t: i for i, t in enumerate(stress.columns)}, C))
        ctx = cls(sessions, bench_ret, segments, sectors)
        nu = f["garch_nu"] if "garch_nu" in f else pd.Series(np.nan, index=f.index)
        ctx.sig = {(t, d): (s, v) for t, d, s, v in zip(f["ticker"], f["day"], f["sigma_garch"], nu)}
        return ctx


@lru_cache(maxsize=4096)
def _threshold(p_hat_rounded: float, window: int, alpha: float) -> int:
    return streak_threshold(p_hat_rounded, window, alpha) or 10 ** 6


def breaker_state(prior_wins: Sequence[bool], path: Sequence[Tuple[int, bool]], di: int, rules: Rules) -> Dict:
    """Pure function of the outcome history up to session `di` (exits in order): the current
    losing streak, its calibrated threshold L* and whether new entries are paused.

    prior_wins: outcomes known before this path (live: the out-of-fold backtest trades) that only
    inform the win-rate estimate. path: (exit session, win) of the trades on this path / ledger.
    """
    # The win rate is estimated from the outcomes BEFORE the current run of losses: the question is
    # whether this run is unusual given what was known when it began (counting its own losses would
    # lower the estimate and raise the bar exactly during a bad streak).
    wins = int(sum(bool(w) for w in prior_wins))
    n = len(prior_wins)
    streak, pause_until = 0, -1

    def p_hat_now() -> float:
        return (wins + rules.prior_n * rules.p0) / (n + rules.prior_n)

    for exit_idx, win in path:
        if exit_idx > di:
            break
        if win:
            wins, n, streak = wins + 1, n + streak + 1, 0      # this win and the closed run of losses join the base
            continue
        streak += 1
        if streak >= _threshold(round(p_hat_now(), 3), rules.streak_window, rules.streak_alpha):
            pause_until = exit_idx + rules.streak_cooldown
            n, streak = n + streak, 0                                        # the triggering run joins the base
    p_hat = p_hat_now()
    return {"streak": streak, "threshold": _threshold(round(p_hat, 3), rules.streak_window, rules.streak_alpha),
            "paused": di < pause_until, "pause_until": pause_until, "p_hat": p_hat}


def _es_std(nu: float) -> float:
    return var_es_t(1.0, nu if np.isfinite(nu) else 5.0, 0.01)["es"]


def _max_size_es(book: List[Pos], cand_ticker: str, side: int, sigma: float, nu: float, h: float,
                 day, ctx: Ctx, cap: Optional[float]) -> float:
    """Largest size s with portfolio ES99 (one horizon h, stress correlations) <= cap."""
    if cap is None or not np.isfinite(sigma) or sigma <= 0:
        return math.inf
    tickers = [p.ticker for p in book] + [cand_ticker]
    C = ctx.corr(day, tickers)
    sh = math.sqrt(max(float(h), 1.0))
    x = np.array([p.size * p.side * p.sigma * sh for p in book] + [0.0])
    v = np.zeros(len(tickers))
    v[-1] = side * sigma * sh
    nus = [p.nu for p in book if np.isfinite(p.nu)] + ([nu] if np.isfinite(nu) else [])
    K = (cap / _es_std(min(nus) if nus else 5.0)) ** 2
    a, b, c = float(x @ C @ x), float(x @ C @ v), float(v @ C @ v)
    if c <= 0:
        return math.inf
    # Feasible sizes: c s^2 + 2 b s + a <= K. The quadratic is convex, so any s up to the upper
    # root r2 keeps ES <= max(current ES, cap): a position that hedges a book already over the cap
    # (b < 0) is still allowed, and the room is continuous in the book (no 0 / r2 jump at a = K).
    disc = b * b - c * (a - K)
    if disc < 0:
        return 0.0
    return max(0.0, (-b + math.sqrt(disc)) / c)


def admit_day(cands: pd.DataFrame, book: List[Pos], di: int, ctx: Ctx, rules: Rules, cfg: dict,
              prior_wins: Sequence[bool], path: Sequence[Tuple[int, bool]], last_sl: Dict[str, int]) -> List[Dict]:
    """Decide today's candidates (columns: ticker, side, p, b, sigma, nu, t_max[, p_stress_10]).
    Appends admitted positions to `book`; returns one decision per candidate."""
    from stocks_etl.meta_model import position_size   # local import: meta_model imports this module
    from stocks_etl.primary import in_stress

    out: List[Dict] = []
    if cands is None or len(cands) == 0:
        return out
    day = ctx.sessions[min(di, len(ctx.sessions) - 1)]
    brk = breaker_state(prior_wins, path, di, rules)
    shock = ctx.post_shock(di, rules)
    order = cands.assign(_p=cands["p"].fillna(-1.0)).sort_values(["_p", "ticker"], ascending=[False, True],
                                                                kind="stable")
    for r in order.itertuples():
        dec = {"ticker": r.ticker, "size_raw": 0.0, "size": 0.0, "admission": None}
        busy = {p.ticker for p in book}
        if r.ticker in busy:
            dec["admission"] = "busy"
        elif r.ticker in last_sl and di - last_sl[r.ticker] < rules.sl_cooldown:
            dec["admission"] = "sl_cooldown"
        elif brk["paused"]:
            dec["admission"] = "breaker"
        else:
            size, limit = position_size(float(r.p), float(r.sigma), float(r.nu), float(r.t_max), cfg, payoff=float(r.b),
                                        stress=in_stress(r, cfg))
            dec["size_raw"] = size
            binding = limit
            if size <= 0:
                dec["admission"] = "kelly"
            else:
                if shock:
                    size *= rules.post_shock_scale
                    binding = "post_shock"
                ps = getattr(r, "p_stress_10", np.nan)
                if rules.stress_haircut and ps is not None and np.isfinite(ps):
                    size *= max(0.0, 1.0 - float(ps))
                bucket = risk_bucket(r.ticker, ctx.sectors)
                gross = sum(p.size for p in book)
                in_bucket = sum(p.size for p in book if p.bucket == bucket)
                caps = {"max_gross": rules.max_gross - gross, "max_sector": rules.max_sector_gross - in_bucket,
                        "portfolio_es": _max_size_es(book, r.ticker, int(r.side), float(r.sigma), float(r.nu),
                                                     float(r.t_max), day, ctx, rules.max_portfolio_es)}
                for name, room in caps.items():
                    if room < size:
                        size, binding = max(room, 0.0), name
                if size < MIN_SIZE:
                    dec["admission"] = f"cap:{binding}"
                    size = 0.0
                else:
                    dec["admission"] = f"admitted:{binding}"
                    book.append(Pos(r.ticker, int(r.side), size, float(r.sigma), float(r.nu), bucket))
            dec["size"] = size
        out.append(dec)
    return out


def _wins_path(trades: Iterable[Tuple[int, str, float, str]]) -> List[Tuple[int, bool]]:
    """(exit session, win) in exit order; entry gaps and missed signals are neither."""
    rows = sorted((e, t, r) for e, t, r, bar in trades if bar not in ("entry_gap", "missed"))
    return [(e, r > 0) for e, t, r in rows]


def simulate(ev: pd.DataFrame, prob: np.ndarray, payoff: np.ndarray, cfg: dict, ctx: Ctx,
             prior_wins: Sequence[bool] = (), log: Optional[List[Dict]] = None) -> pd.DataFrame:
    """Backtest with the portfolio rules: events in signal order, positions open from the signal
    to the barrier exit, the same admission core as the live ledger."""
    rules = Rules.from_cfg(cfg)
    d = ev.assign(prob=prob, b=payoff).reset_index(drop=True)
    d = d[np.isfinite(d["prob"].to_numpy(float))]
    if d.empty:
        return pd.DataFrame()
    d["_si"] = [ctx.sidx(x) for x in d["start"]]
    d["_ei"] = [ctx.sidx(x) for x in d["end"]]
    open_: List[Tuple[Pos, dict]] = []
    closed: List[Tuple[int, str, float, str]] = []
    last_sl: Dict[str, int] = {}
    rows = []
    for si, day_events in d.groupby("_si", sort=True):
        keep = []
        for pos, tr in open_:
            if tr["_ei"] <= si:
                closed.append((tr["_ei"], tr["ticker"], tr["ret_net"], tr["barrier"]))
                if tr["barrier"] == "sl":
                    last_sl[tr["ticker"]] = max(last_sl.get(tr["ticker"], -1), tr["_ei"])
            else:
                keep.append((pos, tr))
        open_ = keep
        book = [p for p, _ in open_]
        cands = pd.DataFrame({"ticker": day_events["ticker"].to_numpy(), "side": day_events["side"].to_numpy(),
                              "p": day_events["prob"].to_numpy(float), "b": day_events["b"].to_numpy(float),
                              "sigma": day_events["sigma_garch"].to_numpy(float),
                              "nu": (day_events["garch_nu"].to_numpy(float) if "garch_nu" in day_events
                                     else np.full(len(day_events), np.nan)),
                              "t_max": day_events["t_max"].to_numpy(float),
                              "mkt_regime": (day_events["mkt_regime"].to_numpy(float) if "mkt_regime" in day_events
                                             else np.full(len(day_events), np.nan)),
                              "p_stress_10": (day_events["mkt_p_stress_10"].to_numpy(float)
                                              if "mkt_p_stress_10" in day_events else np.full(len(day_events), np.nan)),
                              "_row": day_events.index.to_numpy()})
        decisions = admit_day(cands, book, si, ctx, rules, cfg, prior_wins, _wins_path(closed), last_sl)
        if log is not None:
            log.extend({**dec, "day": ctx.sessions[si]} for dec in decisions)
        by_ticker = dict(zip(cands["ticker"], cands["_row"]))
        for dec in decisions:
            if not dec["size"]:
                continue
            r = d.loc[by_ticker[dec["ticker"]]]
            pos = book[[p.ticker for p in book].index(dec["ticker"])]
            open_.append((pos, {"_ei": int(r["_ei"]), "ticker": r["ticker"], "ret_net": float(r["ret_net"]),
                                "barrier": r["barrier"]}))
            rows.append({"ticker": r["ticker"], "start": r["start"], "end": r["end"], "side": r["side"],
                         "strategy": r["strategy"], "regime": r.get("mkt_regime"), "size": dec["size"],
                         "size_raw": dec["size_raw"], "admission": dec["admission"], "ret_net": r["ret_net"],
                         "pnl": dec["size"] * r["ret_net"], "barrier": r["barrier"],
                         "entry_px": r.get("entry_px", np.nan), "exit_px": r.get("exit_px", np.nan),
                         "div": r.get("div", 0.0)})
    return pd.DataFrame(rows)


def admit_live(signals: pd.DataFrame, ledger: pd.DataFrame, ctx: Ctx, cfg: dict, prior_wins=(),
               config_hash: Optional[str] = None) -> pd.DataFrame:
    """The paper ledger's side of the same admission core: today's signals against the book of
    open and pending rows, the current configuration's closed trades (breaker) and recent stops
    (cooldown). Returns the signals with kelly_size_raw, kelly_size (admitted) and admission."""
    rules = Rules.from_cfg(cfg)
    out = signals.copy()
    if "kelly_size_raw" not in out:
        out["kelly_size_raw"] = out["kelly_size"]
    out["admission"] = None
    live = out[(out["side"] != 0) & out["p_success"].notna()]
    if live.empty:
        return out
    day = _day(live["as_of"].iloc[0])
    di = ctx.sidx(day)
    book = []
    for r in ledger[ledger["status"].isin(["open", "pending"])].itertuples():
        s, v = ctx.sigma_at(r.ticker, r.signal_date)
        book.append(Pos(r.ticker, int(r.side), float(r.size), s, v, risk_bucket(r.ticker, ctx.sectors)))
    closed = ledger[(ledger["status"] == "closed") & ledger["exit_date"].notna()]
    mine = closed[closed["config_hash"] == config_hash] if config_hash else closed
    path = _wins_path((ctx.sidx(r.exit_date), r.ticker, float(r.ret_net), str(r.exit_reason))
                      for r in mine.itertuples())
    last_sl: Dict[str, int] = {}
    for r in closed[closed["exit_reason"] == "sl"].itertuples():
        last_sl[r.ticker] = max(last_sl.get(r.ticker, -1), ctx.sidx(r.exit_date))
    cands = pd.DataFrame({"ticker": live["ticker"].to_numpy(), "side": live["side"].to_numpy(),
                          "p": live["p_success"].to_numpy(float),
                          "b": (live["payoff_b"].to_numpy(float) if "payoff_b" in live
                                else np.full(len(live), float(cfg.get("k_tp", 1.5)) / float(cfg.get("k_sl", 1.5)))),
                          "sigma": live["sigma_garch"].to_numpy(float),
                          "nu": live["garch_nu"].to_numpy(float),
                          "t_max": live["t_max_days"].to_numpy(float),
                          "mkt_regime": (np.where(live["market_regime"] == "stress", 2.0, 0.0) if "market_regime" in live
                                         else np.full(len(live), np.nan)),
                          "p_stress_10": (live["market_p_stress_10"].to_numpy(float)
                                          if "market_p_stress_10" in live else np.full(len(live), np.nan))})
    decisions = {d["ticker"]: d for d in admit_day(cands, book, di, ctx, rules, cfg, prior_wins, path, last_sl)}
    for i in out.index:
        d = decisions.get(out.at[i, "ticker"])
        if d is not None:
            out.at[i, "kelly_size"] = round(float(d["size"]), 4)          # published (display)
            out.at[i, "kelly_size_admitted"] = float(d["size"])          # booked: the backtest's exact size
            out.at[i, "admission"] = d["admission"]
    return out


def admission_counts(trades_or_decisions) -> Dict[str, int]:
    """How often each rule bound a decision (published: notional caps rarely bind)."""
    col = trades_or_decisions["admission"] if len(trades_or_decisions) else pd.Series(dtype=str)
    return {k: int(v) for k, v in col.value_counts().items()}
