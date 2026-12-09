"""The advisor's trading rules as three nested packages, PRE-DECLARED on 2026-11-14 before any of
them was run. Each is a set of overrides on top of the live `quant:` config, evaluated once and
logged as one trial (the Deflated Sharpe pays for all three). Changing a value here is a new trial.
Numbers are typed as floats on purpose: 2 and 2.0 hash to different configurations.

  C1 risk discipline   portfolio rules (stocks_etl/portfolio.py): calibrated losing-streak breaker,
                       gross / sector / stressed-ES caps, post-shock de-risking, stop-loss cooldown.
  C2 advisor structure C1 + multi-timeframe momentum (20/60/120 sessions must agree), 2:1 payoff
                       ("win big, lose small"), Kelly with the empirical payoff, isotonic calibration
                       (inner purged CV), AFML uniqueness weights, FFD re-selected point-in-time with
                       an AIC-lag ADF, news unknown = NaN (not 0), GJR-GARCH (leverage effect).
  C3 regime-switched   C2 + mean reversion back on, only in calm/normal asset regimes and while the
                       OU spread is still stationary (rolling ADF), and new sizes x (1 - P(stress
                       within 10 sessions)).
"""
from typing import Dict

DECLARED = "2026-11-14"

C1: Dict = {
    "portfolio": True,
    "max_gross": 1.0,
    "max_sector_gross": 0.30,
    "max_portfolio_es": 0.03,
    "streak_alpha": 0.05,
    "streak_window": 30,
    "streak_cooldown": 10,
    "sl_cooldown": 5,
    "post_shock_drop": -0.04,
    "post_shock_sessions": 10,
    "post_shock_scale": 0.5,
}

C2: Dict = {
    **C1,
    "mtf_horizons": [20, 60, 120],
    "k_tp": 2.0,
    "k_sl": 1.0,
    "payoff": "empirical",
    "calibration": "isotonic",
    "calibration_folds": 3,
    "sample_weights": "uniqueness",
    "ffd_pit": True,
    "news_missing": "nan",
    "garch_model": "gjr",
}

C3: Dict = {
    **C2,
    "strategies": ["momentum", "mean_reversion"],
    "mr_regimes": [0, 1],
    "mr_adf_pvalue": 0.05,
    "stress_haircut_horizon": 10,
}

PACKAGES: Dict[str, Dict] = {"C1": C1, "C2": C2, "C3": C3}
LABELS = {"C1": "V4+news+C1 risk discipline", "C2": "V4+news+C2 advisor structure",
          "C3": "V4+news+C3 regime-switched"}


def config_for(base_quant: Dict, name: str) -> Dict:
    """The full quant config of a package: the live config with the package's overrides."""
    return {**base_quant, **PACKAGES[name]}
