"""Round 20f, looked at AFTER the exam, so a watch-list idea only: does selling pressure in the last 2 hours sort the good W nights from the bad ones, and would plain price do the same?
Run: python round20_w.py"""
import json
import numpy as np, pandas as pd
import round12 as Z, round16 as R, round17 as W, round19_plan as P, round19_size as S, round20 as Q

m = Z.market(); D = m["D"]; q = Q.delta(D); C = np.asarray(D["C"], float); dix = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize(); h = W.prep("NQ"); hx = h["idx"]; weak = (h["ibs"] < .3) & h["up200"]; out = {}
def night(x):
    g = np.zeros(len(hx) + 1, bool); g[hx.searchsorted(dix, side="right")] = x < 0; return g[:-1]
for st in (None, .5):
    r = W.hold(h, weak, 14, None if st is None else st * 1.0)[0][:, 0]
    for w in (30, 60, 120, 180):
        for n, x in (("delta", q[:, 420 - w:].sum(1)), ("price", C[:, 419] - C[:, 419 - w])):
            s = night(x); o = {}
            for p, c in (("2010-18", hx < Q.SPLIT), ("2019-26", hx >= Q.SPLIT)):
                a, b = r[weak & s & h["ok"] & c], r[weak & ~s & h["ok"] & c]; o[p] = dict(n_sold=len(a), sold=round(a.mean(), 3), win_sold=round((a > 0).mean(), 2), n_not=len(b), not_sold=round(b.mean(), 3), win_not=round((b > 0).mean(), 2), t_diff=round((a.mean() - b.mean()) / (a.var() / len(a) + b.var() / len(b)) ** .5, 2))
            out[f"stop {st}, last {w} min, {n}"] = o; print(st, w, n, o["2010-18"].values(), o["2019-26"].values())
json.dump(out, open(Q.OUT / "w_filter.json", "w"), indent=1, default=float)
