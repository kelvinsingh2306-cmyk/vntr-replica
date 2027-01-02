"""Round 20e: divergence, absorption and delta bursts with TRUE delta on the 20 bought sessions, because estimated delta is built from price and is weakest exactly there.
Same definitions as round20.py; spreads are taken over the 20 sessions (only 20 days, so this is a sanity check, not a proof). Points, before costs (cost is 1.25).
Run: python round20_diverge.py"""
import json
import numpy as np, pandas as pd
from scipy.stats import norm
from round20_download import DATA

t = pd.read_parquet(DATA / "NQ_trades_20days.parquet"); ts = pd.to_datetime(t.ts_event, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None); q = np.where(t.side == "B", t["size"], np.where(t.side == "A", -t["size"], 0))
t = pd.DataFrame({"m": ts.dt.floor("min"), "p": t.price, "q": q, "v": t["size"]}); g = t.groupby("m"); b = pd.DataFrame({"o": g.p.first(), "h": g.p.max(), "l": g.p.min(), "c": g.p.last(), "q": g.q.sum(), "v": g.v.sum()}); b["d"] = b.index.normalize(); R = {k: [] for k in ("divergence", "absorption 5m", "burst 15m")}; X = []
sg = {w: b.groupby("d").q.rolling(w).sum().std() for w in (5, 15)}; vm = b.groupby("d").v.apply(lambda y: y.rolling(5).sum().median())
for d, x in b.groupby("d"):
    o, h, l, c, dl, v = (x[k].to_numpy(float) for k in ("o", "h", "l", "c", "q", "v")); cd = dl.cumsum(); n = len(x); hi = lo = 0; f = lambda i, s, k: s * (c[min(i + k, n - 1)] - o[i + 1]); free = {k: 0 for k in R}; rg = pd.Series(h).rolling(5).max() - pd.Series(l).rolling(5).min(); rm = rg.median()
    dp = np.diff(c, prepend=c[0]); e = v * (2 * norm.cdf(np.nan_to_num(dp / pd.Series(dp).rolling(30, min_periods=5).std().to_numpy())) - 1); z = pd.DataFrame({"t": pd.Series(dl).rolling(15).sum(), "e": pd.Series(e).rolling(15).sum(), "p": pd.Series(c).diff(15), "v": pd.Series(v).rolling(15).sum()}).iloc[14::15]; X.append(z.assign(t=z.t / z.v, e=z.e / z.v, p=z.p / z.p.std()))
    for i in range(1, n - 6):
        s = 0
        if h[i] > h[hi]: s = -1 if i - hi >= 15 and cd[i] < cd[hi] else 0; hi = i
        if l[i] < l[lo]: s = 1 if i - lo >= 15 and cd[i] > cd[lo] else s; lo = i
        d5, d15 = dl[max(0, i - 4):i + 1].sum(), dl[max(0, i - 14):i + 1].sum()
        for k, s in (("divergence", s), ("absorption 5m", -np.sign(d5) if i > 5 and v[i - 4:i + 1].sum() > 1.5 * vm[d] and rg[i] < .9 * rm and abs(d5) > sg[5] else 0), ("burst 15m", np.sign(d15) if i >= 14 and abs(d15) > 2 * sg[15] else 0)):
            if s and i >= free[k]: R[k].append((d, *(f(i, s, j) for j in (5, 15, 30, 60)))); free[k] = i + 30
z = pd.concat(X).dropna(); r = lambda a: a - np.polyval(np.polyfit(z.p, a, 1), z.p); out = {"corr": float(z.t.corr(z.e)), "corr_beyond_price": float(np.corrcoef(r(z.t), r(z.e))[0, 1])}
for k, v in R.items():
    w = pd.DataFrame(v, columns=["d", 5, 15, 30, 60]); out[k] = {"events": len(w), **{f"{j} min": (round(w[j].mean(), 2), round(w[j].mean() / w[j].std() * len(w) ** .5, 2)) for j in (5, 15, 30, 60)}}
for k, v in out.items(): print(k, v)
json.dump(out, open(DATA.parent / "results/round20/true_delta.json", "w"), indent=1, default=float)
