"""Alpaca (decision 0010): payloads map to the same schemas the pipeline used with Massive."""
import pandas as pd

from etl_common.alpaca import AlpacaClient
from etl_common.corporate_actions import fetch_dividends, split_adjusted_cash
from news_etl.news_client import alpaca_rows
from stocks_etl.stocks_etl import alpaca_frame, load_prices, massive_frame


def _bar(day, c):   # Alpaca stamps a session at midnight New York (05:00 UTC in winter, 04:00 in summer)
    t = pd.Timestamp(day, tz="America/New_York").tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"t": t, "o": 1.0, "h": 2.0, "l": 0.5, "c": c, "v": 10.0, "n": 1, "vw": 1.0}


def test_alpaca_frame_matches_massive_schema_and_session_dates():
    df = alpaca_frame([_bar("2026-12-08", 354.05), _bar("2026-07-14", 1.0)], "AAPL")
    ref = massive_frame([{"t": 0, "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}], "X")
    assert list(df.columns) == list(ref.columns)
    assert [str(d) for d in df["date"]] == ["2026-12-08 00:00:00+00:00", "2026-07-14 00:00:00+00:00"]


class _FakeAlpaca(AlpacaClient):
    def __init__(self, acts=None, bars=None):
        self._actions, self._bars, self.calls = acts, bars or {}, []

    def daily_bars(self, symbols, start, end):
        self.calls.append(end)
        return self._bars


def test_load_prices_uses_alpaca_and_drops_the_open_session():
    bars = {"AAA": [_bar("2026-12-08", 10.0), _bar("2026-12-09", 11.0)]}
    cfg = {"quant": {"data_source": "alpaca"}, "start": "2016-11-14", "calendar": "NYSE"}
    client = _FakeAlpaca(bars=bars)
    df = load_prices(cfg, ["AAA"], client=client, now_utc="2026-12-09T18:00:00Z")   # Dec 9 still open
    assert [str(d.date()) for d in df["date"]] == ["2026-12-08"]
    assert client.calls[0] == "2026-12-09T17:44:00Z"   # never inside the withheld last 15 minutes


def test_corporate_actions_map_to_massive_shapes_and_split_adjust():
    acts = {"cash_dividends": [{"symbol": "NVDA", "ex_date": "2024-03-05", "payable_date": "2024-03-27",
                                "rate": 0.04, "special": False, "foreign": False, "id": "d1"}],
            "forward_splits": [{"symbol": "NVDA", "ex_date": "2024-06-10", "old_rate": 1, "new_rate": 10}],
            "reverse_splits": []}
    divs, splits = fetch_dividends(_FakeAlpaca(acts=acts), ["NVDA"], "2016-01-01")
    out = split_adjusted_cash(divs, splits)
    assert out.loc[0, "cash_amount"] == 0.04 and abs(out.loc[0, "cash_adj"] - 0.004) < 1e-12


def test_alpaca_news_rows_use_the_raw_schema_with_prefixed_ids():
    arts = [{"id": 4912345, "headline": "Apple beats", "summary": "", "source": "fiscal.ai",
             "created_at": "2026-12-09T11:31:00Z", "url": "https://x/1", "images": [],
             "symbols": ["AAPL", "TSM"]}]
    (r,) = alpaca_rows(arts, "AAPL", {"AAPL", "MSFT"})
    assert r["id"] == "alpaca-4912345" and r["raw_tickers"] == ["AAPL"] and r["all_tickers"] == ["AAPL", "TSM"]
    assert set(r) == {"id", "published_at", "source", "title", "summary", "url", "image_url", "raw_tickers",
                      "all_tickers", "is_spam"}


def test_alpaca_goog_tag_maps_to_the_universe_googl():
    arts = [{"id": 1, "headline": "Alphabet", "summary": "", "source": "fiscal.ai", "created_at": "2026-12-09T11:31:00Z",
             "url": "https://x/2", "images": [], "symbols": ["GOOG"]}]
    (r,) = alpaca_rows(arts, "GOOGL", {"GOOGL", "MSFT"})
    assert r["raw_tickers"] == ["GOOGL"] and r["all_tickers"] == ["GOOGL"]
