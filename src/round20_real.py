"""Round 20a: how long does REAL order flow (exchange aggressor side) predict NQ, and how good is delta estimated from 1-minute bars?
20 full sessions of every NQ trade (2019-2026), 9:30-16:00. Fixed before the first run.
  horizon : delta share of the last N seconds against the move over the next N seconds, and the average move after the strongest 10% of readings
  proxy   : per minute, estimated delta (bulk volume: normal cdf of the price change / its recent spread) against the true delta
  525 breakout windows from round 7: true 5-minute delta against the move over the next 5, 15, 60 minutes and to the close
Run: python round20_real.py"""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from round20_download import DATA

OUT = DATA.parent / "results" / "round20"
COST = 1.25      # points: $2.50 per MNQ round trip


def main():
    OUT.mkdir(parents=True, exist_ok=True); t = pd.read_parquet(DATA / "NQ_trades_20days.parquet"); ts = pd.to_datetime(t.ts_event, utc=True).dt.tz_convert("America/New_York")
    t = t.assign(ts=ts, d=ts.dt.date, q=np.where(t.side == "B", t["size"], np.where(t.side == "A", -t["size"], 0)), big=np.where(t["size"] >= 10, 1, 0)).sort_values("ts"); res = {"trades": len(t), "unsigned": float((t.side == "N").mean()), "horizon": [], "big": []}
    S = []
    for d, g in t.groupby("d"):
        g = g.set_index("ts"); r = g.resample("1s"); x = pd.DataFrame({"p": r.price.last(), "q": r.q.sum(), "v": r["size"].sum(), "b": (g.q * g.big).resample("1s").sum()}); x["p"] = x.p.ffill(); S.append(x)
    for n in (1, 5, 15, 60, 300, 900, 1800):
        for lag in (0, 1):                                 # lag 1: act one second after the reading
            A, B, D, V, P = [], [], [], [], []
            for k, x in enumerate(S):
                f = x.q.rolling(n).sum() / x.v.rolling(n).sum(); y = x.p.shift(-n - lag) - x.p.shift(-lag); now = x.p - x.p.shift(n); step = max(1, n // 5); z = pd.DataFrame({"f": f, "y": y, "now": now}).iloc[n::step]; z = z.replace([np.inf, -np.inf], np.nan).dropna(); z["d"] = k; A.append(z)
            z = pd.concat(A); hi = z.f.abs() >= z.f.abs().quantile(.9); g = (np.sign(z.f) * z.y)[hi]; day = g.groupby(z.d[hi]).mean()
            res["horizon"].append({"seconds": n, "wait": lag, "corr_same": round(z.f.corr(z.now, method="spearman"), 3), "corr_next": round(z.f.corr(z.y, method="spearman"), 4), "top10_points": round(g.mean(), 3), "t_by_day": round(day.mean() / day.std() * len(day) ** .5, 2), "days_positive": int((day > 0).sum()), "cost_points": COST})
    print(pd.DataFrame(res["horizon"]).to_string())
    # large trades
    for n in (5, 60, 300, 900):
        g = pd.concat([pd.DataFrame({"g": (np.sign(x.b) * (x.p.shift(-n - 1) - x.p.shift(-1)))[x.b.abs() >= 20], "d": k}) for k, x in enumerate(S)]).dropna(); day = g.groupby("d").g.mean(); res["big"].append({"seconds": n, "n": len(g), "points": round(g.g.mean(), 3), "t_by_day": round(day.mean() / day.std() * len(day) ** .5, 2)})
    print("large trades", res["big"])
    # proxy
    M = []
    for k, x in enumerate(S):
        r = x.resample("1min"); m = pd.DataFrame({"c": r.p.last(), "q": r.q.sum(), "v": r.v.sum()}); m["d"] = k; dp = m.c.diff(); m["bvc"] = m.v * (2 * norm.cdf(dp / dp.rolling(30, min_periods=5).std()) - 1); M.append(m)
    m = pd.concat(M).dropna(); res["proxy"] = {}
    for w in (1, 5, 15, 30, 390):
        a = m.groupby("d")[["q", "bvc", "v"]].rolling(w, min_periods=w if w < 390 else 300).sum().dropna(); a = a.iloc[::w] if w < 390 else a.groupby(level=0).tail(1); res["proxy"][w] = {"n": len(a), "corr": round(float((a.q / a.v).corr(a.bvc / a.v)), 3), "same_sign": round(float((np.sign(a.q) == np.sign(a.bvc)).mean()), 3)}
    print("proxy", res["proxy"])
    # round 7 windows
    f = pd.read_csv(DATA / "NQ_flow_breakout.csv", parse_dates=["day"]); px = pd.read_parquet(DATA / "NQ_1m_full.parquet", columns=["Close"]); px.index = px.index.tz_convert("America/New_York"); px = px.Close; res["windows"] = []
    w = pd.read_csv(DATA.parent / "results/round7/flow_windows.csv", parse_dates=["day", "end"]).merge(f, on="day"); e = pd.DatetimeIndex(pd.to_datetime(w.end, utc=True)).tz_convert("America/New_York"); at = lambda q: px.reindex(q, method="ffill").to_numpy(); p0 = at(e - pd.Timedelta(minutes=1)); rng = pd.Series(p0).mul(.01).to_numpy(); dl = ((w.bar_buy - w.bar_sell) / w.bar_vol).to_numpy()
    for h in (5, 15, 60, "close"):
        q = e + pd.Timedelta(minutes=h - 1) if h != "close" else e.normalize() + pd.Timedelta(hours=15, minutes=59); y = (at(q) - p0) / rng; c = pd.Series(dl).corr(pd.Series(y), method="spearman"); res["windows"].append({"minutes": h, "n": len(y), "corr": round(c, 3), "t": round(c * len(y) ** .5, 2), "corr_big": round(pd.Series((w.bar_big_buy - w.bar_big_sell) / w.bar_vol).corr(pd.Series(y), method="spearman"), 3)})
    print("windows", res["windows"]); json.dump(res, open(OUT / "real.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
