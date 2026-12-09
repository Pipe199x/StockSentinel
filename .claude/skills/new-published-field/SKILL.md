---
name: new-published-field
description: Add a new metric, field or file to StockSentinel's published data and show it in the dashboard (and optionally the API). Use for "publish X", "show X on the dashboard", "add a field to signals/validation/risk", "new endpoint".
---

# Publish a new field, end to end

The data flows Python publisher → `docs/data/*.json` → dashboard (fetched at runtime) → optional API. Reporting must never change a trade.

## Steps

0. **If the field needs new engine logic** (not just exposing an existing value), write a spec and review it with EGM first (`AGENTS.md` → "Design specs").
1. **Compute it** where it belongs:
   - per-signal fields: `stocks_etl/meta_model.py → make_signals`;
   - validation and measurement: `stocks_etl/advisor_report.py`, `stocks_etl/metrics.py`;
   - risk desk: `book.py`, `regime_analytics.py`, `montecarlo.py`.

   If it takes a setting, put it under `report:` in `config.yaml`, not `quant:`.
2. **Publish it** through `stocks_etl/stocks_etl.py` → `stocks_etl/publish_json.py`. `write_json` / `_clean` turn NaN and inf into `null`, so return plain floats, ints, lists and dicts.
3. **Test it**:
   - in the existing test for that module;
   - reporting-only additions must keep `tests/test_reporting_invariance.py` green.
4. **Type it** in `web/src/lib/data.ts`. Make the field optional (`?`), so the dashboard still works with older JSON until CI republishes.
5. **Show it** in the matching panel under `web/src/components/dashboard/` (`signals-board`, `asset-detail`, `validation`, `risk`, `paper`, `models-news`). Format with `web/src/lib/format.ts`. Read `web/AGENTS.md` first (Next 16).
6. **API (optional)**: add or extend a GET route in `api/app/main.py` with `read_json` / `read_text`, and keep `require_api_key`.
7. **Document it**:
   - the file table in `documentation/data.md`;
   - `documentation/api.md` if you added a route.
8. **Verify**:
   ```bash
   python -m pytest tests -q
   cd web && npm run lint && npm run build
   ```
   Then run `offline-repro` into a scratch folder and `python -m etl_common.check_json <scratch>`. For a visual check, `npm run dev` with the scratch JSON copied into `web/public/data`.

## Never
- Commit regenerated `docs/data` (CI republishes after merge).
- Commit `docs/` build output by hand (`web.yml` rebuilds it after merge).
- Embed Massive data in the web build.
