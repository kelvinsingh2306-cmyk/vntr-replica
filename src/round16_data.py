"""Round 16 data: hourly bars for 19 CME futures, 2010-06 to 2026-12-24 (Databento ohlcv-1h, about $17.5 for all of them).

  python round16_data.py download     one parquet per market in data/hourly/
Volume-rolled front month (.v.0). instrument_id is kept so that a contract roll is never read as a price move."""
import io
import os
import sys
from pathlib import Path

import pandas as pd

HOURLY = Path(__file__).resolve().parent.parent / "data" / "hourly"
MARKETS = "ES NQ YM RTY GC SI HG CL NG 6E 6J 6B 6A 6C ZN ZB ZC ZS ZW".split()


def download():
    import requests
    HOURLY.mkdir(parents=True, exist_ok=True)
    for s in MARKETS:
        f = HOURLY / f"{s}.parquet"
        if f.exists():
            continue
        r = requests.post("https://hist.databento.com/v0/timeseries.get_range", auth=(os.environ["DATABENTO_API_KEY"], ""), timeout=600, data=dict(
            dataset="GLBX.MDP3", symbols=f"{s}.v.0", stype_in="continuous", schema="ohlcv-1h", start="2010-06-06", end="2026-12-24",
            encoding="csv", pretty_px="true", pretty_ts="true"))
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text), usecols=["ts_event", "open", "high", "low", "close", "volume", "instrument_id"])
        d.index = pd.to_datetime(d.pop("ts_event"), utc=True)
        d.to_parquet(f); print(s, len(d), d.index[0], d.index[-1], flush=True)


if __name__ == "__main__":
    download() if sys.argv[1:] == ["download"] else print(__doc__)
