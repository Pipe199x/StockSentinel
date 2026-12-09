# API (`api/`, optional)

A local FastAPI layer over the same files the dashboard reads. Production delivery is static: the dashboard reads `docs/data` directly. This API exists for local and programmatic use only, and is not deployed.

## Run

```bash
pip install -r api/requirements.txt
uvicorn api.app.main:app --reload      # from the repo root
```

Environment:

| Variable | Default | Effect |
|---|---|---|
| `DATA_DIR` | `<repo>/docs/data` | Folder the API reads (`api/app/local_io.py`) |
| `API_KEY` | empty | If set, every `/v1/*` call needs the header `X-API-Key: <value>` (`api/app/security.py`). Empty means open access |

There is also `api/Dockerfile` (python 3.11-slim, port 8080). Note that it copies `docs/`, which contains Massive data: never push that image to a public registry.

## Endpoints (all GET, read-only)

| Path | Source file | Parameters |
|---|---|---|
| `/health` | — | — |
| `/v1/manifest` | `manifest.json` | — |
| `/v1/universe` | `universe.json` | — |
| `/v1/stocks` | `prices_latest.json` | `ticker` |
| `/v1/stocks/history` | `history/prices_history.csv` | `ticker` |
| `/v1/signals` | `signals_latest.json`, or `history/signals_history.csv` with `history=true` | `ticker`, `history` |
| `/v1/validation` | `validation_report.json` | — |
| `/v1/news` | `news_latest.json`, or `history/news_history.ndjson` with `history=true` | `ticker`, `history` |

A missing file returns 404 with a hint ("run stocks_etl first"). Responses use ORJSON; CORS allows any origin for GET.

`risk_report.json`, `paper_summary.json` and `deep_report.json` are not exposed yet.
