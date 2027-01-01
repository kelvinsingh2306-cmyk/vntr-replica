"""Round 18c: month-end bonds ("M", 1 ZN, held 18:00-16:00 on the last 3 trading days, sold each afternoon) beside D and W on the prop accounts. One fixed version."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, json
import round14 as F, round16 as R, round16_prop as P, round17 as W, round17_prop as Q, round18 as R18
def M(ix, usd=1000., cost=19.6):
    d = pd.read_parquet(R18.H / "ZN.parquet"); d = d[~d.index.duplicated()].sort_index(); t = d.index.tz_convert("America/New_York"); k = (t.hour < 16) | (t.hour >= 18); d, t = d[k], t[k]; day = (t + pd.Timedelta(hours=6)).tz_localize(None).normalize(); g = d.groupby(day); x = pd.DataFrame({"o": g.open.first(), "h": g.high.max(), "l": g.low.min(), "c": g.close.last(), "ids": g.instrument_id.nunique()}); x = x[x.index.dayofweek < 5]
    on = (R18.left(x.index) < 3) & (x.ids == 1) & (x.index <= "2026-11-30"); r = pd.DataFrame({"pnl": (x.c - x.o) * usd - cost, "worst": (x.l - x.o) * usd - cost, "best": (x.h - x.o) * usd}); return r.where(on, 0).reindex(ix).fillna(0)
U = P.dollars(); ix = U["D"].index; m = W.prep("ES"); U["W"] = Q.w(m)[0].reindex(ix).fillna(0); U["M"] = M(ix); print({k: list(v.columns) for k, v in U.items()}); print(pd.DataFrame({k: U[k]["pnl"] for k in "DWM"})["2019":].corr().round(2)); acc = {a["name"]: a for a in F.FIRMS}; out = []
for k in ("D", "W", "M", "DW", "DM", "DWM"):
    s = sum(U[z]["pnl"] for z in k); s.index = ix; c = s["2019":].cumsum(); a = Q.show(s)["2019-26"]; print(k, {z: a[z] for z in ("trades", "win", "net", "pf", "worst_trade", "worst_dip")}, "sharpe", R18.sh(s["2019":]), "10-18", R18.sh(s[:"2018"]))
for name in ("Lucid Daily 50K", "Tradeify Growth Gauntlet 50K", "Tradeify Growth Gauntlet 100K"):
    for k in ("D", "DW", "DM", "DWM"):
        r = {l: F.play(sum(P.demean(U[z][R.NEW[0]:R.NEW[1]], sh) for z in k).to_numpy(), acc[name], 1) for l, sh in (("real", 0), ("half", .5), ("coin", 1.))}; out.append(dict(account=name, mix=k, **r)); print(name, k, " / ".join(f"{r[l]['pass']:.0%} ${r[l]['value']}" for l in r), r["real"]["days"], flush=True)
json.dump(out, open("results/round18/prop.json", "w"), indent=1, default=float)
P2 = R18.prices(); i = P2.index; r = P2["^PUT"].pct_change(); rf = (P2["^IRX"].ffill() / 25200).shift(1); a, b = pd.Timestamp("2020-03-13"), pd.Timestamp("2020-03-16"); two = (1 + r[a]) * (1 + r[b]) - 1; r[a] = r[b] = (1 + two) ** .5 - 1; S = P2["SPY"].pct_change() - rf; B = P2["IEF"].pct_change() - rf; print("PUT, bad print repaired", R18.judge(r - rf - .002 / 252, "2008", None, S, B)); print("SPY 2008-26", R18.judge(S, "2008", None, S + np.random.default_rng(0).normal(0, 1e-8, len(S)), B)["sharpe"])
rx = pd.read_csv("results/round18/daily.csv", index_col=0, parse_dates=True)["2 short volatility"]; print("short vol yearly", rx.groupby(rx.index.year).sum().round(2).to_dict())
