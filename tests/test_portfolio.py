"""Portfolio rules (advisor package C1): each rule in isolation on a minimal context."""
import math

import numpy as np
import pandas as pd
import pytest

from stocks_etl.metrics import streak_threshold
from stocks_etl.portfolio import Ctx, Pos, Rules, _es_std, admit_day, breaker_state

DAYS = pd.bdate_range("2026-01-05", periods=60)
BASE = {"portfolio": True, "kelly_fraction": 0.5, "target_vol": 0.20, "k_tp": 1.5, "k_sl": 1.5,
        "max_gross": 10.0, "max_sector_gross": 10.0, "max_portfolio_es": None}


def _ctx(bench=None, sectors=None):
    return Ctx(DAYS, pd.Series(bench if bench is not None else np.zeros(len(DAYS)), index=DAYS), [], sectors or {})


def _cands(ps, tickers=None, sigma=0.01, t_max=20, side=1):
    tickers = tickers or [f"T{i}" for i in range(len(ps))]
    return pd.DataFrame({"ticker": tickers, "side": side, "p": ps, "b": 1.0, "sigma": sigma, "nu": 6.0,
                         "t_max": t_max, "p_stress_10": np.nan})


def _admit(cands, cfg, ctx=None, book=None, di=30, path=(), last_sl=None, prior=()):
    return admit_day(cands, book if book is not None else [], di, ctx or _ctx(), Rules.from_cfg(cfg), cfg,
                     prior, list(path), last_sl or {})


def test_ranked_by_probability_and_gross_cap_binds():
    # sigma 1%/day -> vol target scale 1 -> size = 0.5 * (2p - 1): 0.20, 0.15, 0.10
    out = _admit(_cands([0.60, 0.70, 0.65]), {**BASE, "max_gross": 0.30})
    by = {d["ticker"]: d for d in out}
    assert [d["ticker"] for d in out] == ["T1", "T2", "T0"]                       # best probability first
    assert by["T1"]["size"] == pytest.approx(0.20) and by["T1"]["admission"] == "admitted:kelly"
    assert by["T2"]["size"] == pytest.approx(0.10) and by["T2"]["admission"] == "admitted:max_gross"
    assert by["T0"]["size"] == 0 and by["T0"]["admission"] == "cap:max_gross"


def test_sector_cap_uses_the_universe_buckets():
    ctx = _ctx(sectors={"A": "Tech", "B": "Tech", "C": "Energy"})
    out = _admit(_cands([0.70, 0.70, 0.70], ["A", "B", "C"]), {**BASE, "max_sector_gross": 0.25}, ctx)
    by = {d["ticker"]: d["size"] for d in out}
    assert by["A"] == pytest.approx(0.20) and by["B"] == pytest.approx(0.05) and by["C"] == pytest.approx(0.20)


def test_portfolio_expected_shortfall_cap_is_exact():
    cap = 0.01
    book = [Pos("X", 1, 0.02, 0.01, 6.0, "x")]                          # alone: ES well under the cap
    out = _admit(_cands([0.70], ["Y"]), {**BASE, "max_portfolio_es": cap}, book=book)
    s = out[0]["size"]
    assert 0 < s < 0.20 and out[0]["admission"] == "admitted:portfolio_es"
    x = np.array([0.02 * 0.01, s * 0.01]) * math.sqrt(20)               # all-ones stress correlation
    assert _es_std(6.0) * math.sqrt(x.sum() ** 2) == pytest.approx(cap, rel=1e-9)
    full = _admit(_cands([0.70], ["Y"]), {**BASE, "max_portfolio_es": cap},
                  book=[Pos("X", 1, 0.20, 0.01, 6.0, "x")])                 # book already over the cap
    assert full[0]["size"] == 0 and full[0]["admission"] == "cap:portfolio_es"


def test_post_shock_halves_new_sizes_for_ten_sessions():
    bench = np.zeros(len(DAYS))
    bench[25] = -0.05                                                     # a -5% benchmark day
    cfg = {**BASE, "post_shock_sessions": 10, "post_shock_scale": 0.5}
    assert _admit(_cands([0.70]), cfg, _ctx(bench), di=30)[0]["size"] == pytest.approx(0.10)
    assert _admit(_cands([0.70]), cfg, _ctx(bench), di=35)[0]["size"] == pytest.approx(0.20)   # window over


def test_stop_loss_cooldown_counts_sessions():
    cfg = {**BASE, "sl_cooldown": 5}
    assert _admit(_cands([0.70], ["A"]), cfg, last_sl={"A": 26}, di=30)[0]["admission"] == "sl_cooldown"
    assert _admit(_cands([0.70], ["A"]), cfg, last_sl={"A": 25}, di=30)[0]["admission"].startswith("admitted")


def test_busy_ticker_is_skipped():
    out = _admit(_cands([0.70], ["A"]), BASE, book=[Pos("A", 1, 0.1, 0.01, 6.0, "a")])
    assert out[0]["admission"] == "busy"


def test_calibrated_breaker_triggers_pauses_and_resets():
    rules = Rules.from_cfg({**BASE, "streak_window": 30, "streak_alpha": 0.05, "streak_cooldown": 10})
    L = streak_threshold(0.5, 30)                                           # prior centred on break-even
    path = [(i, False) for i in range(1, L + 1)]                            # L straight losses
    st = breaker_state([], path, L, rules)
    assert st["paused"] and st["pause_until"] == L + 10 and st["streak"] == 0
    assert not breaker_state([], path, L + 10, rules)["paused"]            # cooldown over
    assert not breaker_state([], path[:-1], L, rules)["paused"]            # one loss short
    assert _admit(_cands([0.70]), {**BASE, "streak_cooldown": 10}, di=L, path=path)[0]["admission"] == "breaker"


def test_entry_gaps_are_neither_wins_nor_losses():
    from stocks_etl.portfolio import _wins_path
    p = _wins_path([(3, "A", -0.001, "entry_gap"), (2, "B", -0.02, "sl"), (4, "C", 0.03, "tp")])
    assert p == [(2, False), (4, True)]


def test_kelly_fraction_is_hard_capped_at_one_half():
    from stocks_etl.meta_model import position_size
    a, _ = position_size(0.7, 0.01, 6.0, 20, {**BASE, "kelly_fraction": 0.5})
    b, _ = position_size(0.7, 0.01, 6.0, 20, {**BASE, "kelly_fraction": 1.0})   # full Kelly is never used
    assert a == b == pytest.approx(0.20)


def test_a_hedge_is_admitted_even_when_the_book_is_over_the_es_cap():
    # regression: the room used to be 0 whenever the book sat at/over the cap, even for a position
    # that reduces risk; that jump made backtest and ledger diverge on 4-decimal rounding
    cap = 0.01
    book = [Pos("X", 1, 0.20, 0.01, 6.0, "x")]                         # long, alone over the cap
    out = _admit(_cands([0.70], ["Y"], side=-1), {**BASE, "max_portfolio_es": cap}, book=book)
    s = out[0]["size"]
    assert s > 0
    es = lambda w: _es_std(6.0) * abs(0.20 * 0.01 - w * 0.01) * math.sqrt(20)   # noqa: E731 (all-ones corr)
    assert es(s) <= max(es(0.0), cap) + 1e-12
