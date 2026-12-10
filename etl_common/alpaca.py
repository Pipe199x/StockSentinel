"""Minimal Alpaca market-data client (free Basic plan): the live source for daily bars,
corporate actions and news since 2026-12-10 (decision 0010).

Reads ALPACA_KEY_ID / ALPACA_SECRET from the environment (GitHub Actions secrets) or a local,
gitignored .env. Keys are sent only as request headers, never in a URL or a log line.

Free-plan facts measured in research/alpaca (Stage 0): SIP daily bars since 2016 (only the last
15 minutes are withheld), corporate actions that can lag a few weeks, news since 2026-04-29.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import requests

BASE_URL = os.getenv("ALPACA_DATA_URL", "https://data.alpaca.markets")


def load_keys(env_file: str = ".env") -> Dict[str, str]:
    env = {}
    if Path(env_file).exists():
        for line in Path(env_file).read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    kid = os.getenv("ALPACA_KEY_ID") or env.get("ALPACA_KEY_ID")
    sec = os.getenv("ALPACA_SECRET") or env.get("ALPACA_SECRET")
    if not kid or not sec:
        raise SystemExit("ALPACA_KEY_ID / ALPACA_SECRET are not set (environment variables or .env)")
    return {"APCA-API-KEY-ID": kid, "APCA-API-SECRET-KEY": sec}


class AlpacaClient:
    def __init__(self, headers: Optional[Dict[str, str]] = None, base_url: str = BASE_URL):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update(headers or load_keys())
        self._actions: Optional[Dict[str, List[dict]]] = None

    def get_json(self, path: str, params: Dict) -> Dict:
        for attempt in range(8):
            r = self.session.get(self.base_url + path, params=params, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** attempt))
                continue
            if r.status_code in (401, 403):
                raise SystemExit(f"Alpaca refused the request (HTTP {r.status_code}): check the keys and plan")
            r.raise_for_status()
            return r.json()
        r.raise_for_status()
        return {}

    def paginate(self, path: str, params: Dict, key: str) -> Iterator:
        params = dict(params)
        while True:
            data = self.get_json(path, params)
            yield data.get(key)
            token = data.get("next_page_token")
            if not token:
                return
            params["page_token"] = token

    # --- endpoints ---------------------------------------------------------
    def daily_bars(self, symbols: Iterable[str], start: str, end: str) -> Dict[str, List[dict]]:
        """Split-adjusted SIP daily bars per symbol: {symbol: [{t, o, h, l, c, v, ...}]}."""
        out: Dict[str, List[dict]] = {}
        params = {"symbols": ",".join(symbols), "timeframe": "1Day", "start": start, "end": end,
                  "adjustment": "split", "feed": "sip", "limit": 10000}
        for page in self.paginate("/v2/stocks/bars", params, "bars"):
            for sym, bars in (page or {}).items():
                out.setdefault(sym, []).extend(bars)
        return out

    def prefetch_actions(self, symbols: Iterable[str], start: str, end: Optional[str] = None) -> None:
        """Cash dividends and splits for all symbols, one calendar year per request window."""
        import datetime as _dt
        end = end or _dt.date.today().isoformat()
        acts: Dict[str, List[dict]] = {"cash_dividends": [], "forward_splits": [], "reverse_splits": []}
        for year in range(int(start[:4]), int(end[:4]) + 1):
            s, e = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
            params = {"symbols": ",".join(symbols), "start": s, "end": e, "limit": 1000,
                      "types": "cash_dividend,forward_split,reverse_split"}
            for page in self.paginate("/v1/corporate-actions", params, "corporate_actions"):
                for kind, items in (page or {}).items():
                    acts.setdefault(kind, []).extend(items or [])
        self._actions = acts

    # Same shapes as MassiveClient.dividends / .splits, so corporate_actions.fetch_dividends is reused.
    def dividends(self, ticker: str, start: str) -> List[dict]:
        return [{"ex_dividend_date": d.get("ex_date"), "pay_date": d.get("payable_date"),
                 "cash_amount": d.get("rate"), "currency": "USD",
                 "dividend_type": "SC" if d.get("special") else "CD", "frequency": None,
                 "id": d.get("id")}
                for d in (self._actions or {}).get("cash_dividends", [])
                if d.get("symbol") == ticker and (d.get("ex_date") or "") >= start and not d.get("foreign")]

    def splits(self, ticker: str, start: str) -> List[dict]:
        rows = (self._actions or {}).get("forward_splits", []) + (self._actions or {}).get("reverse_splits", [])
        return [{"execution_date": s.get("ex_date"), "split_from": s.get("old_rate"), "split_to": s.get("new_rate")}
                for s in rows if s.get("symbol") == ticker and (s.get("ex_date") or "") >= start]

    def news(self, ticker: str, since_utc: str) -> List[dict]:
        """Articles tagged with `ticker` created at or after `since_utc`, newest first."""
        out: List[dict] = []
        params = {"symbols": ticker, "start": since_utc, "limit": 50, "sort": "desc"}
        for page in self.paginate("/v1beta1/news", params, "news"):
            out.extend(page or [])
        return out
