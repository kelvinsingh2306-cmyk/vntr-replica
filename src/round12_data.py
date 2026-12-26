"""Round 12 data: NQ 1-minute 2010-06 to 2026-12-24 as one day matrix, cached.

2010-2018 (Databento, $10.21, pulled 2026-12-26) was never used in rounds 1-11, so it is the only clean locked set
left. Same day-matrix rules as every earlier round (research_v2.build_days / zoo.prep)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
_raw = pd.read_parquet
import round7 as R  # noqa: E402  (patches pd.read_parquet)
import zoo  # noqa: E402

RES = R.RES
DATA = R.DATA
CACHE = DATA / "round12_days.pkl"


def _full(path, *a, **k):
    if Path(path).name != "NQ_1m_full.parquet":
        return _raw(path, *a, **k)
    parts = [_raw(DATA / "NQ_1m_2010_18.parquet"), _raw(path)]
    e = pd.read_csv(DATA / "NQ_1m_dec26.csv", index_col=0); e.index = pd.to_datetime(e.index, utc=True)
    df = pd.concat(parts + [e])
    return df[~df.index.duplicated()].sort_index()


def download():
    """Rebuild the raw files (about $10.30 of Databento credit; RTY is pulled by round12_rty.py, $11.44)."""
    import data as d
    import yfinance as yf
    d.download_databento(start="2010-06-06", end="2019-01-01", out_name="NQ_1m_2010_18.csv")
    d.download_databento(start="2026-12-10", end="2026-12-25", out_name="NQ_1m_dec26.csv")
    x = pd.read_csv(DATA / "NQ_1m_2010_18.csv", index_col=0); x.index = pd.to_datetime(x.index, utc=True)
    x.to_parquet(DATA / "NQ_1m_2010_18.parquet")
    v = yf.download("^VIX", start="2010-01-01", progress=False, auto_adjust=False); v.columns = v.columns.get_level_values(0)
    v[["Open", "High", "Low", "Close"]].to_csv(DATA / "VIX_1d_2010.csv")


def prep(which="all"):
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    old = pd.read_parquet; pd.read_parquet = _full
    try:
        D, F = zoo.prep()
    finally:
        pd.read_parquet = old
    v = pd.read_csv(DATA / "VIX_1d_2010.csv", index_col=0, parse_dates=True)["Close"]
    D["vix"] = v.shift(1).reindex(D["idx"], method="ffill").to_numpy()
    pickle.dump(D, open(CACHE, "wb"), protocol=4)
    return D


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    D = prep(); idx = D["idx"]
    print(idx[[0, -1]], pd.Series(idx.year).value_counts().sort_index().to_dict())
