---
name: add-engine-option
description: Add a new option or behaviour to the StockSentinel engine (features, regime, primary rule, labels, meta-model, sizing, portfolio) without changing live results. Use for "add a flag", "add an option", "implement X as opt-in", "new feature for the model".
---

# Add an engine option (off by default)

Any key under `quant:` in `stocks_etl/config.yaml` changes the config hash, which makes it a **trial** (`documentation/configuration.md`). Code can land freely; turning the option on is a separate, approved trial (`new-trial`).

## Steps

0. **If the option touches trading** (signals, labels, sizing, admission), write a spec and review it with EGM first: `documentation/designs/`, reviewed with `REVIEW_CRITERIA.md` (`AGENTS.md` → "Design specs").
1. **Read the key with a default that keeps today's behaviour**, at the point of use:
   ```python
   if cfg.get("my_option"):            # off unless set
   x = float(cfg.get("my_param", 1.0))  # default = current behaviour
   ```
   Follow the existing options: `calibration`, `sample_weights`, `payoff` (`stocks_etl/meta_model.py`), `mtf_horizons` (`primary.py`), `ffd_pit` (`features.py`), `garch_model` (`regime.py`), `portfolio` (`portfolio.py`).
2. **Don't add the key to `config.yaml`.** Purely reporting options go under `report:` (outside the hash), never `quant:`.
3. **Keep one code path.** If the option affects trading, it must flow through the shared functions (`pipeline.build_feature_frame`, `meta_model`, `portfolio.admit_day`, `paper.run_day`), so the backtest, paper ledger and replay stay identical (`tests/test_portfolio_parity.py`).
4. **Stay point-in-time.** The option may only use data available at each date (`tests/test_pit.py` style).
5. **Test both sides** in `tests/` (pattern: `tests/test_engine_options.py`):
   - default → identical trades/signals to before;
   - option on → the intended change.
6. **Document it** in the opt-in table of `documentation/configuration.md`.
7. **Run** `python -m pytest tests -q` and confirm the live config hash didn't change (`tests/test_config_hash.py`, `tests/test_packages.py` stay green).

## Never
- Change an existing default.
- Set the option in `config.yaml` without the owner's approval as a trial.
- Edit `tests/test_packages.py` hashes to make a test pass.
