"""The advisor packages are pre-declared: nested, typed, and their trial hashes pinned."""
import yaml

from research.advisor.packages import C1, C2, C3, PACKAGES, config_for
from stocks_etl.validation import config_hash

# Pinned on 2026-11-14 with the live quant config c3f2b4fc9bfd. If one moves, a package (or the
# live config it builds on) changed: that is a new trial, so update deliberately.
PINNED = {"C1": "25023599a276", "C2": "590014512e0f", "C3": "a0ce95d70157"}


def _quant():
    with open("stocks_etl/config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)["quant"]


def test_packages_are_nested():
    assert all(C2[k] == v for k, v in C1.items())
    assert all(C3[k] == v for k, v in C2.items())
    assert set(C1) < set(C2) < set(C3)


def test_numbers_are_typed_as_declared():
    for name, pkg in PACKAGES.items():
        for k, v in pkg.items():
            if k in ("max_gross", "max_sector_gross", "max_portfolio_es", "streak_alpha", "post_shock_drop",
                     "post_shock_scale", "k_tp", "k_sl", "mr_adf_pvalue"):
                assert isinstance(v, float), (name, k)


def test_package_hashes_are_pinned():
    q = _quant()
    for name, h in PINNED.items():
        c = config_for(q, name)
        assert config_hash({k: c[k] for k in sorted(c) if k != "mc_paths"}) == h, name


def test_guard_picks_the_deepest_package_with_both_evs_positive():
    from research.advisor.run_packages import choose_live

    def r(ev, rep):
        return {"expected_value": ev, "replay": {"expected_value": rep}}

    assert choose_live({"C1": r(0.002, 0.001), "C2": r(0.003, 0.002), "C3": r(0.004, 0.001)}) == "C3"
    assert choose_live({"C1": r(0.002, 0.001), "C2": r(0.003, 0.002), "C3": r(0.004, -0.001)}) == "C2"
    assert choose_live({"C1": r(0.002, 0.001), "C2": r(-0.001, 0.002), "C3": r(-0.004, 0.001)}) == "C1"
    assert choose_live({"C1": r(-0.002, 0.001), "C2": r(0.003, -0.002), "C3": r(0.0, 0.0)}) is None
