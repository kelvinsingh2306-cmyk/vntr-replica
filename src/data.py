"""Download free NQ and GC futures bars from Yahoo Finance and cache them as CSV."""
import sys
from pathlib import Path
import pandas as pd
import yfinance as yf

DATA = Path(__file__).resolve().parent.parent / "data"
TICKERS = {"NQ": "NQ=F", "GC": "GC=F"}
INTERVALS = {"1h": "730d", "5m": "60d"}


def download():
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


def load(sym, iv="1h"):
    df = pd.read_csv(DATA / f"{sym}_{iv}.csv", index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df


if __name__ == "__main__":
    download()
