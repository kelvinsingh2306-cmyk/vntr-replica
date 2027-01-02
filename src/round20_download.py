"""Round 20 data (Databento, GLBX.MDP3). Never re-buys: a day already on disk is skipped.
  book   : one best bid/ask snapshot per minute, 9:30-16:00 New York, NQ and ES, 2010-06 to 2026-12-09 (bbo-1m, about $2.20 each)
  trades : every NQ trade with its aggressor side, 9:30-16:00, on 20 evenly spaced full sessions 2019-2026 (about $6.90)
Run: python round20_download.py book NQ | book ES | trades"""
import io
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
TMP = DATA / "round20_parts"


def sessions():
    i = pd.DatetimeIndex([]).tz_localize("UTC")
    for f in ("NQ_1m_2010_18", "NQ_1m_full"):
        i = i.append(pd.read_parquet(DATA / f"{f}.parquet", columns=["Close"]).index)
    t = i.tz_convert("America/New_York"); m = t.hour * 60 + t.minute
    n = pd.Series(1, t[(m >= 570) & (m < 960)].normalize()).groupby(level=0).size()
    return n[n >= 300].index, n[(n >= 388) & (n.index >= "2019")].index


def pull(day, sym, schema, cols):
    out = TMP / f"{sym}_{schema}_{day:%Y%m%d}.parquet"
    if out.exists():
        return 0
    for k in range(5):
        try:
            r = requests.post("https://hist.databento.com/v0/timeseries.get_range", auth=(os.environ["DATABENTO_API_KEY"], ""), timeout=180, data=dict(
                dataset="GLBX.MDP3", symbols=f"{sym}.v.0", stype_in="continuous", schema=schema, start=(day + pd.Timedelta(hours=9.5)).isoformat(),
                end=(day + pd.Timedelta(hours=16, minutes=0 if schema == "trades" else 1)).isoformat(), encoding="csv", pretty_px="true", pretty_ts="true"))
            r.raise_for_status(); break
        except requests.RequestException as e:
            err = e; time.sleep(2 ** k)
    else:
        print("failed", day, repr(err)[:150], flush=True); return 1
    pd.read_csv(io.StringIO(r.text), usecols=cols).to_parquet(out.with_suffix(".tmp")); out.with_suffix(".tmp").rename(out); return 0


def main(kind, sym="NQ"):
    TMP.mkdir(exist_ok=True); every, full = sessions()
    if kind == "trades":
        days, schema, cols, out = full[40::len(full) // 20][:20], "trades", ["ts_event", "side", "price", "size"], "NQ_trades_20days.parquet"
    else:
        days, schema, cols, out = every, "bbo-1m", ["ts_recv", "price", "side", "size", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00", "bid_ct_00", "ask_ct_00"], f"{sym}_book_1m_rth.parquet"
    if (DATA / out).exists():
        print("already have", out); return
    with ThreadPoolExecutor(40) as ex:
        bad = sum(ex.map(lambda d: pull(d, sym, schema, cols), days))
    if not bad:
        x = pd.concat([pd.read_parquet(TMP / f"{sym}_{schema}_{d:%Y%m%d}.parquet") for d in days]); x.to_parquet(DATA / out); print(out, x.shape)


if __name__ == "__main__":
    main(*sys.argv[1:])
