"""Round 17c: the one non-breakout lead, the weak-close bounce ("W"), checked and put on prop accounts alone and beside D and N.
W is the setting that won on 2010-18: last session (18:00-16:00) closed in the bottom 30% of its range, market above its 200-day average -> buy at the
18:00 reopen, sell at 09:00 New York, no stop. Nothing is re-tuned here. Coin flip / half edge as in rounds 14 and 16.
Run: python round17_prop.py"""
import json

import numpy as np
import pandas as pd

import round12_data as X12
import round14 as F
import round16 as R
import round16_prop as P
import round17 as W

ACC = ["Lucid Daily 50K", "Lucid Flex 50K", "Tradeify Growth Gauntlet 50K", "Topstep Standard 50K", "Tradeify Growth Gauntlet 100K"]
PER = {"2010-18": R.OLD, "2019-26": R.NEW, "2023-26": ("2023-01-01", "2026-12-31"), "last12": R.LAST}
MIX = {"D": {"D": 1}, "W-MNQ": {"WN": 1}, "W-MES": {"WE": 1}, "W-2MES": {"WE": 2}, "D+W-MES": {"D": 1, "WE": 1}, "D+W-MNQ": {"D": 1, "WN": 1}, "D+N": {"D": 1, "N": 1}, "D+N+W-MES": {"D": 1, "N": 1, "WE": 1}}


def w(m, mult=1.0, stop=None, x=.3, out=14):
    q = {**m, "cost": m["cost"] * mult}; r, e = W.hold(q, (m["ibs"] < x) & m["up200"], out, stop); return pd.DataFrame(np.nan_to_num(r) * m["usd"], m["idx"], ["pnl", "worst", "best"]), pd.Series(np.nan_to_num(e) * m["usd"], m["idx"])


def show(x):
    o = {}
    for q, p in PER.items():
        y = x[p[0]:p[1]]; z = y[y != 0]; c = y.cumsum(); o[q] = {"trades": len(z), "win": round(float((z > 0).mean()), 3), "avg": round(float(z.mean()), 1), "net": round(float(z.sum())), "pf": round(float(z[z > 0].sum() / -z[z < 0].sum()), 2), "t": round(float(z.mean() / z.std() * len(z) ** .5), 2), "worst_trade": round(float(z.min())), "worst_dip": round(float((c - c.cummax()).min())), "top5_share": round(float(z.nlargest(5).sum() / z.sum()), 2)}
    return o


def minute(m):
    """W on NQ with 1-minute prices: in at the 18:00 open or the 18:05 close, out 09:00 or 09:29."""
    d = X12._full(X12.DATA / "NQ_1m_full.parquet"); t = d.index.tz_convert("America/New_York"); q = np.asarray((t.hour * 60 + t.minute - 1080) % 1440); day = pd.DatetimeIndex((t + pd.Timedelta(hours=6)).tz_localize(None)).normalize(); on = pd.Series((m["ibs"] < .3) & m["up200"] & m["ok"], m["idx"]); atr = pd.Series(m["atr"], m["idx"])
    pick = lambda c, a, b, last: (lambda s: s.groupby(level=0).last() if last else s.groupby(level=0).first())(pd.Series(d[c].to_numpy()[(q >= a) & (q < b)], day[(q >= a) & (q < b)]))
    e0, e5 = pick("Open", 0, 30, False), pick("Close", 0, 6, True); x0, x1 = pick("Close", 0, 900, True), pick("Close", 0, 929, True); o = {}
    for n, e, x in (("in 18:00 out 09:00", e0, x0), ("in 18:05 out 09:00", e5, x0), ("in 18:05 out 09:29", e5, x1)):
        r = ((x - e) / atr - m["cost"]) * m["usd"]; o[n] = show(r.where(on, 0).reindex(m["idx"]).fillna(0))
    return o


def main():
    M = {s: W.prep(s) for s in W.IDX}; U = P.dollars(); ix = U["D"].index; out = {"W": {}, "sims": []}
    for s, m in M.items():
        r, e = w(m); out["W"][s] = {"1 micro": show(r["pnl"]), "minus the average night": show(e), "costs doubled": show(w(m, 2.)[0]["pnl"]), "stop 0.5 range": show(w(m, stop=.5)[0]["pnl"]), "years": r["pnl"].groupby(r.index.year).sum().round().to_dict()}
    out["minute_NQ"] = minute(M["NQ"]); al = w({**M["NQ"], "ibs": np.zeros(len(M["NQ"]["idx"]))})[0]["pnl"]; out["every night above 200d, NQ"] = show(al)
    U["WN"], U["WE"] = (w(M[s])[0].reindex(ix).fillna(0) for s in ("NQ", "ES")); out["corr"] = pd.DataFrame({k: v["pnl"] for k, v in U.items()})["2019":].corr().round(2).to_dict()
    for k, v in out["W"].items():
        print(k); [print("   ", a.ljust(24), {q: {z: b[q][z] for z in ("trades", "win", "avg", "pf", "t", "worst_trade", "worst_dip", "top5_share")} for q in ("2010-18", "2019-26", "last12")} if a != "years" else b) for a, b in v.items()]
    for a, b in out["minute_NQ"].items():
        print("1-minute", a, {q: (b[q]["trades"], b[q]["win"], b[q]["avg"], b[q]["t"]) for q in PER})
    print("every night", out["every night above 200d, NQ"]["2010-18"], out["every night above 200d, NQ"]["2019-26"]); print(out["corr"])
    for k, c in MIX.items():
        s = sum(U[z]["pnl"] * n for z, n in c.items()); print(k.ljust(10), {q: (v["net"], v["pf"], v["worst_dip"]) for q, v in show(s).items()})
    acc = {a["name"]: a for a in F.FIRMS}
    for name in ACC:
        for k, c in MIX.items():
            for size in (1, 2) if "50K" in name else (1, 2):
                r = {"account": name, "mix": k, "size": size}
                for q in ("2010-18", "2019-26", "last12"):
                    p = PER[q]
                    for lab, sh in (("real", 0), ("half", .5), ("coin", 1.)):
                        r[f"{q} {lab}"] = F.play(sum(P.demean(U[z][p[0]:p[1]], sh) * n for z, n in c.items()).to_numpy(), acc[name], size)
                out["sims"].append(r); g = lambda q: " / ".join(f"{r[q + ' ' + l]['pass']:.0%} ${r[q + ' ' + l]['value']}" for l in ("real", "half", "coin")); print(name[:28].ljust(29), k.ljust(10), size, "| 10-18", g("2010-18").ljust(36), "| 19-26", g("2019-26").ljust(36), "| 12m", r["last12 real"]["pass"], "| days", r["2019-26 real"]["days"], r["2019-26 real"]["first_pay_days"])
    json.dump(out, open(W.OUT / "prop.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
