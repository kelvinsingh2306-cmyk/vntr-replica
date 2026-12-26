"""Round 12f: D and A7 on Russell 2000 futures (RTY, Databento, $11.44), a market no earlier round used, 2017-07 to 2026-12.
Fixed before the data was opened: same rules, no re-tuning, 0.39 daily-range cap, costs = 1 tick slippage a side + $1.50 on the micro (M2K, $5 a
point), i.e. 0.5 points flat. Pass = average R above 0 with one-sided p < 0.05. Also: A7 + D side by side on NQ, and D with doubled costs."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as DL  # noqa: E402
import round12 as Z  # noqa: E402
import round12_cross as K  # noqa: E402
import round12_data as X  # noqa: E402
import round12_prop as Q  # noqa: E402
import zoo  # noqa: E402

F = X.DATA / "RTY_1m.csv"


def rty():
    if not F.exists():
        DL.download_databento(start="2017-07-10", end="2026-12-25", symbol="RTY.v.0", out_name="RTY_1m.csv")
    df = pd.read_csv(F, index_col=0); df.index = pd.to_datetime(df.index, utc=True)
    old = pd.read_parquet; pd.read_parquet = lambda *a, **k: df
    try:
        D, _ = zoo.prep()
    finally:
        pd.read_parquet = old
    real = X.prep; X.prep = lambda *a: D
    try:
        m = Z.market()
    finally:
        X.prep = real
    m["cost_today"] = np.full(m["nd"], 0.5)
    return m


def main():
    out = {}; r = rty(); T = {"D": K.trade_d(r), **Z.rules(r)}; every = np.ones(r["nd"], bool)
    out["rty_days"] = [str(r["idx"][0].date()), str(r["idx"][-1].date()), r["nd"]]
    for n, t in T.items():
        x, on = Z.in_r(r, t); y = r["idx"].year
        out[f"RTY {n}"] = {"all": Z.summary(r, t, every), "years": {int(a): round(float(x[y == a].sum()), 1) for a in np.unique(y)}}
    m = Z.market(); d = K.trade_d(m); a7 = Z.rules(m)["A7"]; e2 = np.asarray(m["idx"] >= "2019-01-01")
    mc = {**m, "cost_today": m["cost_today"] * 2}; out["NQ D doubled costs 2019-26"] = Z.summary(mc, d, e2)
    (p1, w1), (p2, w2) = Q.usd(m, d, 1), Q.usd(m, a7, 1); idx = m["idx"]
    for q, (a, z) in Z.PER.items():
        ok = np.flatnonzero((idx >= a) & (idx <= z)); lim = ok[-1] + 1 if q.startswith("2010") else len(idx); st = [i for i in ok if i + 60 < lim and i >= 21]
        out[f"50K, 1 MNQ on A7 + 1 MNQ on D, {q}"] = Q.run((p1 + p2)[:lim], (w1 + w2)[:lim], st, 50)
    json.dump(out, open(Z.OUTD / "rty.json", "w"), indent=1)
    for a, b in out.items():
        print(a, b)


if __name__ == "__main__":
    main()
