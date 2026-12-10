"""Advisor engine options (packages C2/C3): calibration without leakage, payoff, the MTF and
mean-reversion gates, NaN news semantics. Every option is off by default."""
import numpy as np
import pandas as pd
import pytest

from etl_common.news_features import news_features
from stocks_etl.meta_model import FEATURES, label_uniqueness, train_meta
from stocks_etl.primary import primary_side


def _events(n=900, seed=0):
    rng = np.random.default_rng(seed)
    start = pd.bdate_range("2021-01-04", periods=n)
    ev = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES})
    ev["start"], ev["end"] = start, start + pd.offsets.BDay(10)
    ev["ticker"], ev["strategy"] = "AAA", 1
    ev["label"] = (ev[FEATURES[0]] + rng.normal(0, 1, n) > 0).astype(int)
    ev["ret_net"] = np.where(ev["label"] == 1, rng.uniform(0.01, 0.04, n), -rng.uniform(0.005, 0.02, n))
    return ev


def test_isotonic_calibration_never_sees_the_outer_test_fold(monkeypatch):
    import stocks_etl.meta_model as mm
    ev = _events()
    train, test = ev.iloc[:600], ev.iloc[600:]
    seen = []
    real = mm._fit

    def spy(X, y, seed, w=None):
        seen.append(set(X.index))
        return real(X, y, seed, w)

    monkeypatch.setattr(mm, "_fit", spy)
    fit = train_meta(train, {"calibration": "isotonic", "calibration_folds": 3}, 1)
    assert fit.iso is not None and all(not (s & set(test.index)) for s in seen)
    p, _ = fit.predict(test, test["strategy"])
    assert ((p >= 0) & (p <= 1)).all()


def test_empirical_payoff_and_flags_off_default():
    ev = _events()
    off = train_meta(ev, {}, 1)
    on = train_meta(ev, {"payoff": "empirical"}, 1)
    assert off.payoff == {} and off.default_b == pytest.approx(1.0)
    r = ev["ret_net"]
    assert on.payoff[1] == pytest.approx(r[r > 0].mean() / -r[r < 0].mean())


def test_uniqueness_weights_down_weight_overlapping_labels():
    ev = _events(30)
    ev["end"] = ev["start"] + pd.offsets.BDay(10)
    w = label_uniqueness(ev)
    assert w.mean() == pytest.approx(1.0) and w[0] > w[15]          # the first label overlaps less


def _f(**over):
    base = {"hurst": [0.6] * 3, "zscore": [1.0, 1.0, 2.0], "half_life": [5.0] * 3, "log_ret_20": [0.05, 0.05, 0.01],
            "log_ret_60": [0.08, -0.02, 0.0], "log_ret_120": [0.10, 0.10, 0.0], "sigma_garch": [0.01] * 3,
            "regime": [0, 0, 1], "mkt_regime": [0, 0, 0], "adf_p_ou": [np.nan, np.nan, 0.01]}
    base.update(over)
    return pd.DataFrame(base)


def test_multi_timeframe_alignment_requires_every_horizon_to_agree():
    f = _f()
    plain = primary_side(f, {"strategies": ["momentum"]})
    mtf = primary_side(f, {"strategies": ["momentum"], "mtf_horizons": [20, 60, 120]})
    assert list(plain["strategy"][:2]) == [1, 1] and list(mtf["strategy"][:2]) == [1, 0]


def test_mean_reversion_gates_regime_and_stationarity():
    f = _f(hurst=[0.4] * 3, zscore=[2.0, 2.0, 2.0], adf_p_ou=[0.20, 0.01, 0.01], regime=[0, 0, 2])
    cfg = {"strategies": ["mean_reversion"], "mr_regimes": [0, 1], "mr_adf_pvalue": 0.05}
    out = primary_side(f, cfg)
    assert list(out["strategy"]) == [0, 2, 0]           # row 0 not stationary, row 2 in asset stress


def test_news_nan_mode_marks_unknown_as_missing_not_zero():
    feats = pd.DataFrame({"date": pd.to_datetime(["2026-01-02", "2026-01-12", "2026-01-12"], utc=True),
                          "ticker": ["AAA", "AAA", "ETF"]})
    scored = pd.DataFrame({"ticker": ["AAA"], "published_utc": pd.to_datetime(["2026-01-05T10:00Z"], utc=True),
                           "sent": [0.5]})
    zero = news_features(feats, scored)
    nan = news_features(feats, scored, missing="nan")
    assert zero["news_count_5d"].tolist() == [0.0, 0.0, 0.0]
    assert np.isnan(nan.loc[0, "news_count_5d"]) and np.isnan(nan.loc[2, "news_count_5d"])   # before coverage / no coverage
    assert nan.loc[1, "news_count_5d"] == 0.0 and np.isnan(nan.loc[1, "news_sent_5d"])      # covered, quiet window
    stale = news_features(feats, scored, missing="nan", fresh_through="2026-01-12T12:00Z")
    assert np.isnan(stale.loc[1, "news_count_5d"])                                           # not fetched to the cutoff


def test_stress_gate_default_blocks_stress_and_opt_out_trades_it():
    """Stress-filter review (2026-12-10): the default keeps the live rule; stress_gate false opts in."""
    f = _f(mkt_regime=[2, 2, 0])
    live = primary_side(f, {"strategies": ["momentum"]})
    opened = primary_side(f, {"strategies": ["momentum"], "stress_gate": False})
    assert list(live["strategy"][:2]) == [0, 0]                      # default: no candidates in stress
    assert list(opened["strategy"][:2]) == list(primary_side(_f(), {"strategies": ["momentum"]})["strategy"][:2])


def test_stress_size_scales_only_stress_trades():
    from stocks_etl.meta_model import position_size
    cfg = {"stress_size": 0.5}
    base, _ = position_size(0.6, 0.015, 6.0, 20, cfg)
    half, _ = position_size(0.6, 0.015, 6.0, 20, cfg, stress=True)
    assert abs(half - 0.5 * base) < 1e-12 and position_size(0.6, 0.015, 6.0, 20, {}, stress=True)[0] == base
