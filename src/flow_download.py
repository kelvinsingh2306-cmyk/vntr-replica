"""Round 7, order flow: download NQ trades (with the aggressor side) for 10 minutes around each
trend-side breakout (the 5-minute breakout bar and the 5 minutes before it) and sum buy vs sell
volume. About $17 of Databento credit for all 525 days (2019-2026). Writes data/NQ_flow_breakout.csv.
Databento's `side` on a trade is the aggressor: B = buyer lifted the offer, A = seller hit the bid."""
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
W = pd.read_csv(ROOT / "results" / "round7" / "flow_windows.csv", parse_dates=["day", "start", "end"])
OUT = ROOT / "data" / "NQ_flow_breakout.csv"
KEY = os.environ["DATABENTO_API_KEY"]
BIG = 10  # contracts: a "large" trade


def one(row):
    start = row.start - pd.Timedelta(minutes=5)
    for attempt in range(4):
        try:
            r = requests.post("https://hist.databento.com/v0/timeseries.get_range", auth=(KEY, ""), timeout=120, data=dict(
                dataset="GLBX.MDP3", symbols="NQ.v.0", stype_in="continuous", schema="trades",
                start=start.isoformat(), end=row.end.isoformat(), encoding="csv", pretty_px="true", pretty_ts="true"))
            r.raise_for_status()
            break
        except Exception as e:  # noqa: BLE001
            err = e
    else:
        return {"day": row.day, "error": repr(err)[:200]}
    t = pd.read_csv(io.StringIO(r.text), usecols=["ts_event", "side", "size", "price"])
    t["ts"] = pd.to_datetime(t["ts_event"], utc=True)
    out = {"day": row.day, "i0": row.i0, "n_trades": len(t)}
    for name, part in (("pre", t[t.ts < row.start]), ("bar", t[t.ts >= row.start])):
        b = part[part.side == "B"]["size"].sum(); a = part[part.side == "A"]["size"].sum()
        bb = part[(part.side == "B") & (part["size"] >= BIG)]["size"].sum(); ab = part[(part.side == "A") & (part["size"] >= BIG)]["size"].sum()
        out.update({f"{name}_buy": int(b), f"{name}_sell": int(a), f"{name}_vol": int(part["size"].sum()),
                    f"{name}_big_buy": int(bb), f"{name}_big_sell": int(ab)})
    return out


def main():
    done = set()
    if OUT.exists():
        done = set(pd.read_csv(OUT, parse_dates=["day"])["day"])
    todo = [r for r in W.itertuples() if r.day not in done]
    print("windows to fetch:", len(todo), flush=True)
    rows = []
    with ThreadPoolExecutor(4) as ex:
        for k, res in enumerate(ex.map(one, todo)):
            rows.append(res)
            if (k + 1) % 50 == 0:
                print(k + 1, "done", flush=True)
                pd.concat([pd.read_csv(OUT, parse_dates=["day"]) if OUT.exists() else None, pd.DataFrame(rows)]).to_csv(OUT, index=False)
                rows = []
    if rows:
        pd.concat([pd.read_csv(OUT, parse_dates=["day"]) if OUT.exists() else None, pd.DataFrame(rows)]).to_csv(OUT, index=False)
    f = pd.read_csv(OUT)
    print("rows", len(f), "errors", int(f["error"].notna().sum()) if "error" in f else 0)


if __name__ == "__main__":
    sys.exit(main())
