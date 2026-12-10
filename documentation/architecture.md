# Architecture

StockSentinel is a batch system with no server. Scheduled GitHub Actions jobs run Python, write static JSON and CSV into `docs/data/`, and commit it to `main`. Cloudflare Pages serves `docs/`, and the dashboard reads the JSON in the browser. Pages Functions (`functions/`) gate the paid data (`docs/data/premium/`, `docs/data/history/`) behind a Gumroad license key (decision 0008).

## Components

```mermaid
flowchart LR
    subgraph Alpaca API
        P[daily bars<br/>dividends, splits]
        N[news]
    end
    FRED[FRED DTB3<br/>T-bill rate]
    subgraph GitHub Actions
        S[stocks_etl<br/>daily]
        NE[news_etl<br/>daily + inside stocks run]
        D[stocks_etl.deep<br/>weekly]
        A[research.advisor<br/>manual]
    end
    DD[(docs/data<br/>JSON + history CSV)]
    W[web/ → docs/<br/>static dashboard]
    API[api/<br/>optional FastAPI]

    P --> S --> DD
    N --> NE --> DD
    FRED --> D
    DD --> D --> DD
    DD --> A --> DD
    DD --> W
    DD --> API
```

| Folder | Role | Status |
|---|---|---|
| `stocks_etl/` | Prices → features → regime → signals → validation → paper ledger → publish | **Live**: produces the published signals |
| `news_etl/` | Alpaca news → FinBERT sentiment → history and dashboard feed | **Live**: feeds the `news_*` model features |
| `etl_common/` | Shared helpers: Alpaca client (Massive client kept for research), sessions, data-quality gate, dividends, manifest, freshness guard, JSON check | Live |
| `stocks_etl/deep/` | Weekly LSTM and price + news fusion models with a promotion gate | Informational, nothing trades on it |
| `stocks_etl/advisor_report.py` and friends | The advisor's measurement layer (risk desk, scorecard, gates) | Informational; a test proves it changes no trade |
| `stocks_etl/portfolio.py` | Portfolio admission rules (advisor package C1) | Opt-in, **off** in the live config |
| `research/` | Replay, variants, advisor packages, Massive point-in-time re-test | Offline; every run is a logged trial |
| `web/` | Next.js 16 dashboard, built into `docs/` | Live |
| `api/` | FastAPI over the same `docs/data` files | Optional, local only |

## One daily run

The 01:30 UTC stocks job (`.github/workflows/etl-stocks-cron.yml`) runs these steps:

1. **Guard**: skip if `manifest.json` already covers the last completed session (`etl_common/freshness.py`).
2. **Tests**: `python -m pytest tests -q`. A failing test stops the publish.
3. **News update** up to the signal day's 20:00 UTC cutoff (`.github/actions/update-news`). Best effort: if it fails, the run continues and publishes `data_freshness.news_fresh = false`.
4. **ETL**: `python -m stocks_etl.stocks_etl` (see [pipeline.md](pipeline.md)), with up to 3 attempts.
5. **Strict JSON check**: `etl_common/check_json.py`.
6. **Commit** `docs/data` to `main`.

Details in [operations.md](operations.md).

## Schedule (UTC)

| When | Job |
|---|---|
| Daily 01:30 (backups 04:00, 08:00) | Stocks ETL, including the news update |
| Daily 12:15 (backup 20:00) | News ETL |
| Saturday 09:00 | Deep models and risk-free refresh |
| Push to `main` touching `web/` | Dashboard rebuild into `docs/` |
| Manual | Advisor packages evaluation |

Every publishing job shares the `publish-data` concurrency group, so commits to `docs/` never race.

## Design principles

- **Point in time.** Every feature, model parameter and label uses only data available at that moment. See [decisions/0004](decisions/0004-complete-sessions-only.md).
- **One code path.** Backtest, paper ledger and replay share the same functions (`stocks_etl/pipeline.py`, `portfolio.admit_day`, `paper.run_day`). Tests enforce parity.
- **Honest validation.** Out-of-sample only, and every configuration is a trial that the Deflated Sharpe pays for. See [validation.md](validation.md).
- **CI is the publisher of record.** See [decisions/0002](decisions/0002-ci-only-publisher.md).
