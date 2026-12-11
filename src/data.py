"""Download NQ and GC futures bars and cache them as CSV.

  python data.py            free Yahoo Finance bars (1h ~730 days, 5m ~60 days)
  python data.py databento  1-minute NQ bars from Databento (needs DATABENTO_API_KEY;
                            CME Globex, volume-rolled front month NQ.v.0, about $1.30/year of data)
"""
import io
import os
import sys
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
TICKERS = {"NQ": "NQ=F", "GC": "GC=F"}
INTERVALS = {"1h": "730d", "5m": "60d"}


def download():
    import yfinance as yf
    DATA.mkdir(exist_ok=True)
    for sym, tkr in TICKERS.items():
        for iv, period in INTERVALS.items():
            df = yf.download(tkr, interval=iv, period=period, progress=False, auto_adjust=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
            df.index = df.index.tz_convert("America/New_York")
            out = DATA / f"{sym}_{iv}.csv"
            df.to_csv(out)
            print(f"{sym} {iv}: {len(df)} bars {df.index.min()} -> {df.index.max()} -> {out.name}")


def download_databento(start="2024-12-01", end=None, symbol="NQ.v.0", out_name="NQ_1m.csv"):
    """1-minute OHLCV from Databento's historical HTTP API, saved in America/New_York time.
    `end` defaults to today 00:00 UTC (the free tier lags real time by about a day)."""
    import requests
    key = os.environ["DATABENTO_API_KEY"]
    end = end or pd.Timestamp.now(tz="UTC").normalize().strftime("%Y-%m-%dT%H:%M:%SZ")
    r = requests.post("https://hist.databento.com/v0/timeseries.get_range", auth=(key, ""), timeout=600, data=dict(
        dataset="GLBX.MDP3", symbols=symbol, stype_in="continuous", schema="ohlcv-1m",
        start=start, end=end, encoding="csv", pretty_px="true", pretty_ts="true", map_symbols="true"))
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), usecols=["ts_event", "open", "high", "low", "close", "volume", "instrument_id"])
    df.index = pd.to_datetime(df["ts_event"], utc=True).dt.tz_convert("America/New_York")
    df.index.name = "Datetime"
    df = df.rename(columns=str.title).rename(columns={"Instrument_Id": "instrument_id"})
    df = df[["Open", "High", "Low", "Close", "Volume", "instrument_id"]]
    DATA.mkdir(exist_ok=True)
    df.to_csv(DATA / out_name)
    print(f"{symbol} 1m: {len(df)} bars {df.index.min()} -> {df.index.max()} -> {out_name}")


def load(sym, iv="1h"):
    df = pd.read_csv(DATA / f"{sym}_{iv}.csv", index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df


if __name__ == "__main__":
    if sys.argv[1:] == ["databento"]:
        download_databento()
    elif sys.argv[1:] == ["databento-history"]:
        # 2019 - Nov 2024 (about $7.60 of Databento credit), then merge with NQ_1m.csv into one parquet file
        download_databento(start="2019-01-01", end="2024-12-01", out_name="NQ_1m_2019.csv")
        a = pd.read_csv(DATA / "NQ_1m_2019.csv", index_col=0); b = pd.read_csv(DATA / "NQ_1m.csv", index_col=0)
        df = pd.concat([a, b]); df.index = pd.to_datetime(df.index, utc=True)
        df[~df.index.duplicated()].sort_index().to_parquet(DATA / "NQ_1m_full.parquet")
    elif sys.argv[1:] == ["vix"]:
        import yfinance as yf
        v = yf.download("^VIX", start="2018-06-01", progress=False, auto_adjust=False)
        v.columns = v.columns.get_level_values(0)
        v[["Open", "High", "Low", "Close"]].to_csv(DATA / "VIX_1d.csv")
    else:
        download()
