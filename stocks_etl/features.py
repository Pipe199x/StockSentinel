"""Features estacionarias y de régimen (sin indicadores clásicos rezagados).

Se descartan RSI, medias móviles y niveles de precio/volumen: no son estacionarios y,
como insiste Julián, un indicador rezagado solo mira el retrovisor. En su lugar:
retornos log, diferenciación fraccionaria (estacionaria pero con memoria), volatilidad
realizada y GARCH, Hurst, distancia OU al valor justo y régimen HMM filtrado.
"""
import warnings
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from stocks_etl.regime import (fit_garch, fit_garch_pit, hmm_filtered_regimes, hmm_filtered_regimes_pit,
                               hurst_rolling, ou_features, prob_reach_state)

# Columnas que ve el meta-modelo (además de 'side', que añade primary.py)
MODEL_FEATURES = [
    "log_ret_1", "log_ret_5", "log_ret_20",
    "rv_10", "rv_20", "sigma_garch",
    "ffd_close", "hurst", "half_life", "zscore",
    "vol_z", "beta_spy", "p_stress", "regime",
    "mkt_p_stress", "mkt_regime",
]


def ffd_weights(d: float, thres: float = 1e-3, max_width: int = 120) -> np.ndarray:
    """Pesos de la diferenciación fraccionaria de ventana fija (w_0 = 1, w_1 = -d, ...)."""
    w = [1.0]
    k = 1
    while len(w) < max_width:
        w_k = -w[-1] * (d - k + 1) / k
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
    return np.array(w)


def ffd(x: pd.Series, d: float, thres: float = 1e-3, max_width: int = 120) -> pd.Series:
    """y_t = Σ_k w_k · x_{t-k}. Las primeras len(w)-1 posiciones quedan en NaN."""
    w = ffd_weights(d, thres, max_width)
    vals = x.to_numpy(dtype=float)
    y = np.convolve(vals, w)[: len(vals)]
    y[: len(w) - 1] = np.nan
    return pd.Series(y, index=x.index)


def min_ffd_d(x: pd.Series, p_value: float = 0.05, head_n: int = None) -> float:
    """El d más pequeño que vuelve estacionaria la serie (ADF), conservando máxima memoria.

    Se elige con la primera mitad de la historia para no mirar el futuro.
    """
    from statsmodels.tsa.stattools import adfuller

    head = x.iloc[: head_n] if head_n else x.iloc[: len(x) // 2]
    for d in np.round(np.arange(0.1, 1.01, 0.1), 2):
        y = ffd(head, d).dropna()
        if len(y) < 50:
            continue
        if adfuller(y, maxlag=1, regression="c", autolag=None)[1] < p_value:
            return float(d)
    return 1.0


def min_ffd_d_aic(x: pd.Series, p_value: float = 0.05) -> float:
    """Smallest d on the 0.1 grid whose FFD passes ADF with AIC-selected lags (binary search:
    stationarity rises with d). Used per point-in-time segment by `ffd_pit`."""
    from statsmodels.tsa.stattools import adfuller

    grid = np.round(np.arange(0.1, 1.01, 0.1), 2)

    def ok(d: float) -> bool:
        y = ffd(x, d).dropna()
        return len(y) >= 50 and adfuller(y, regression="c", autolag="AIC")[1] < p_value

    lo, hi = 0, len(grid) - 1
    if not ok(grid[hi]):
        return 1.0
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(grid[mid]):
            hi = mid
        else:
            lo = mid + 1
    return float(grid[lo])


def _ffd_pit(logp: pd.Series, dates, min_train: int, every: int) -> Tuple[pd.Series, list]:
    """FFD with d re-selected at every yearly refit using only earlier data (advisor: test
    stationarity first; the burn-in d failed ADF out of sample for most tickers)."""
    from stocks_etl.regime import refit_boundaries
    bounds = refit_boundaries(pd.DatetimeIndex(dates), min_train, every)
    out = pd.Series(np.nan, index=logp.index)
    ds = []
    for k, b in enumerate(bounds):
        end = bounds[k + 1] if k + 1 < len(bounds) else len(logp)
        d_k = min_ffd_d_aic(logp.iloc[:b])
        ds.append({"start_pos": int(b), "d": d_k})
        out.iloc[b:end] = ffd(logp.iloc[:end], d_k).iloc[b:end].to_numpy()
    if ds:  # burn-in rows (never traded) use the first segment's d
        out.iloc[: bounds[0]] = ffd(logp.iloc[: bounds[0]], ds[0]["d"]).to_numpy()
    return out, ds


def _rolling_adf_p(spread: pd.Series, mask: np.ndarray, window: int) -> pd.Series:
    """ADF p-value of the OU spread over the last `window` sessions, only where `mask` (mean-
    reversion candidates): is the fair value still there? (9 / 12 Oct videos)."""
    from statsmodels.tsa.stattools import adfuller
    out = pd.Series(np.nan, index=spread.index)
    v = spread.to_numpy(float)
    for i in np.flatnonzero(mask):
        if i + 1 < window:
            continue
        w = v[i + 1 - window:i + 1]
        if np.isfinite(w).all() and np.std(w) > 0:
            out.iat[i] = float(adfuller(w, maxlag=1, regression="c", autolag=None)[1])
    return out


def _ticker_features(dfg: pd.DataFrame, cfg: dict) -> Tuple[pd.DataFrame, Dict]:
    dfg = dfg[dfg["close"].notna()].copy()
    logp = np.log(dfg["close"])
    dfg["log_ret_1"] = logp.diff()
    dfg["log_ret_5"] = logp.diff(5)
    dfg["log_ret_20"] = logp.diff(20)
    # Longer horizons for multi-timeframe alignment (advisor: H4 / H1 / M30 must agree; the daily
    # analog is 20 / 60 / 120 sessions). Not model inputs: only `mtf_horizons` reads them.
    dfg["log_ret_60"] = logp.diff(60)
    dfg["log_ret_120"] = logp.diff(120)
    dfg["rv_10"] = dfg["log_ret_1"].rolling(10, min_periods=5).std()
    dfg["rv_20"] = dfg["log_ret_1"].rolling(20, min_periods=10).std()

    pit = bool(cfg.get("pit_refit", True))
    min_train = int(cfg.get("pit_min_train", 500))
    every = int(cfg.get("pit_refit_years", 1))
    ffd_segments = None
    if cfg.get("ffd_pit") and pit:
        dfg["ffd_close"], ffd_segments = _ffd_pit(logp, dfg["date"], min_train, every)
        d = ffd_segments[-1]["d"] if ffd_segments else min_ffd_d(logp, head_n=min_train)
    else:
        # point-in-time: d se elige solo con el periodo de entrenamiento inicial (no se opera ahí)
        d = min_ffd_d(logp, head_n=min_train if pit else None)
        dfg["ffd_close"] = ffd(logp, d)

    dfg["hurst"] = hurst_rolling(logp, window=int(cfg.get("hurst_window", 100)))
    ou = ou_features(logp, span=int(cfg.get("ou_span", 20)), window=int(cfg.get("ou_window", 100)))
    dfg["zscore"] = ou["zscore"]
    # vida media infinita = no hay reversión; se recorta para que el modelo la entienda
    dfg["half_life"] = ou["half_life"].clip(upper=60)
    dfg["ou_spread"] = ou["ou_spread"]
    if cfg.get("mr_adf_pvalue") is not None:
        cand = ((dfg["hurst"] < 0.5) & (dfg["zscore"].abs() >= float(cfg.get("z_entry", 1.5)))
                & (dfg["half_life"] <= float(cfg.get("max_half_life", 20)))).to_numpy()
        dfg["adf_p_ou"] = _rolling_adf_p(dfg["ou_spread"], cand, int(cfg.get("ou_window", 100)))

    logv = np.log(dfg["volume"].where(dfg["volume"] > 0))
    dfg["vol_z"] = (logv - logv.rolling(60, min_periods=20).mean()) / logv.rolling(60, min_periods=20).std()

    obs = dfg[["log_ret_1", "rv_20"]].to_numpy()
    seed = int(cfg.get("seed", 42))
    hmm_models = []
    o = 1 if cfg.get("garch_model") == "gjr" else 0     # GJR: the leverage effect (14 Oct video)
    if pit:
        sigma, nu, garch = fit_garch_pit(dfg["log_ret_1"], dfg["date"], min_train, every, o=o)
        probs, hmm_models = hmm_filtered_regimes_pit(obs, dfg["date"], min_train, seed=seed,
                                                     restarts=int(cfg.get("pit_hmm_restarts", 3)),
                                                     every_years=every, return_models=True)
    else:
        sigma, garch = fit_garch(dfg["log_ret_1"], o=o)
        nu = pd.Series(garch["nu"], index=dfg.index)
        probs = hmm_filtered_regimes(obs, seed=seed, restarts=int(cfg.get("hmm_restarts", 1)))
    dfg["sigma_garch"] = sigma
    dfg["garch_nu"] = nu
    dfg["p_calm"], dfg["p_normal"], dfg["p_stress"] = probs[:, 0], probs[:, 1], probs[:, 2]
    dfg["regime"] = np.where(np.isnan(probs).any(axis=1), np.nan, np.nanargmax(np.nan_to_num(probs, nan=-1), axis=1))

    # P(estrés en algún momento de las próximas 5 / 10 sesiones), con la matriz de transición
    # del segmento point-in-time de cada fila. Informativo: NO entra al meta-modelo.
    for h in (5, 10):
        dfg[f"p_stress_{h}"] = np.nan
    pos = np.arange(len(dfg))
    for m in hmm_models:
        rows = (pos >= m["start"]) & (pos < m["end"]) & np.isfinite(probs).all(axis=1)
        for h in (5, 10):
            dfg.loc[dfg.index[rows], f"p_stress_{h}"] = prob_reach_state(probs[rows], m["transmat"], h)

    last = hmm_models[-1] if hmm_models else None
    return dfg, {"ffd_d": d, "ffd_segments": ffd_segments, "garch": garch,
                 "hmm": {"transmat": last["transmat"].tolist(), "start_pos": last["start"]} if last else None}


def make_features(df: pd.DataFrame, cfg: dict = None) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """Espera columnas date,ticker,close,volume. Devuelve (features, metadatos por ticker)."""
    cfg = cfg or {}
    if df.empty:
        return df, {}
    df = df.sort_values(["ticker", "date"])
    out, meta = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tkr, dfg in df.groupby("ticker", sort=False):
            if dfg["close"].notna().sum() < 300:
                print(f"[FEATURES] {tkr}: historia insuficiente, se omite")
                continue
            feats, m = _ticker_features(dfg, cfg)
            out.append(feats)
            meta[tkr] = m
    feats = pd.concat(out, ignore_index=True)

    # beta frente al mercado (SPY): cuánto del movimiento es sistemático
    bench = cfg.get("benchmark", "SPY")
    wide = feats.pivot(index="date", columns="ticker", values="log_ret_1")
    if bench in wide.columns:
        m = wide[bench]
        var_m = m.rolling(60, min_periods=30).var()
        beta = wide.apply(lambda c: c.rolling(60, min_periods=30).cov(m) / var_m)
        beta_long = beta.stack(future_stack=True).rename("beta_spy").reset_index()
        feats = feats.merge(beta_long, on=["date", "ticker"], how="left")
    else:
        feats["beta_spy"] = np.nan

    # régimen de MERCADO (HMM del benchmark): el estrés de un solo activo suele ser
    # solo su tercil de volatilidad alta; la crisis que apaga la operativa es la del mercado
    if bench in meta:
        mkt = feats.loc[feats["ticker"] == bench, ["date", "regime", "p_stress", "p_stress_10"]]
        mkt = mkt.rename(columns={"regime": "mkt_regime", "p_stress": "mkt_p_stress", "p_stress_10": "mkt_p_stress_10"})
        feats = feats.merge(mkt, on="date", how="left")
    else:
        feats["mkt_regime"] = feats["regime"]
        feats["mkt_p_stress"] = feats["p_stress"]
        feats["mkt_p_stress_10"] = feats["p_stress_10"]
    return feats, meta
