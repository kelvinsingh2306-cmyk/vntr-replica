"""Round 17: strategies that are NOT breakouts, for a prop account (one session: in at or after 18:00, out by 16:00 New York).

Written down before any result was seen (Jan 1 2027). Sources: papers, books, blogs, YouTube, Instagram and TikTok (links in the report).
  Families (hourly bars, costs and range units from round 16)
    weak close   : IBS = (close - low) / (high - low) of the last session below x -> long from 18:00 (Pagonidis 2013; three independent audits keep it)
    red day      : last session closed down by more than k ranges -> long from 18:00 (overnight drift after selling: Boyarchenko et al.; Unger; Algovibes)
    two red days : two or three lower closes in a row -> long from 18:00;   Tuesday : Monday closed down -> long the Tuesday session
    rebalancing  : 60/40 weight drift, threshold and month-end signals (Harvey, Mazzoleni, Melone 2025) -> trade ES, NQ or ZN next session
    spread       : NQ against ES, move since the close beyond k -> fade or follow with both legs until 16:00
    gold hours   : long gold 18:00 to 03:00 or to 05:00, short gold from 03:00/08:00 to noon ("hat shape", CBS thesis)
  Each long rule is also scored against its own market's average same-hours return ("excess"), so a rising market alone earns nothing.
  Picking 2010-18, one finalist per family on its own pooled markets; exam 2019-26; pass = excess p < 0.05 / finalists AND net p < 0.05 / finalists.
Run: python round17.py"""
import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

import round16 as R

OUT = R.OUT.parent / "round17"
IDX = ["ES", "NQ", "YM", "RTY"]
EX = {"04:00": 9, "09:30": 14, "16:00": 21}            # bar whose close is the exit (bar 14 = 08:00-09:00 on hourly data, so "09:30" is really 09:00)
EX["09:00"] = EX.pop("09:30")


def prep(s):
    m = R.load(s); n = len(m["idx"]); ok = m["ok"]
    hi, lo, c, o = m["H"].max(1), m["L"].min(1), m["C"][:, -1], m["O"][:, 0]; rh, rl = m["H"][:, 15:].max(1), m["L"][:, 15:].min(1)
    f = lambda x: pd.Series(np.where(ok, x, np.nan)).ffill().shift(1).to_numpy()      # last full session
    with np.errstate(all="ignore"):
        m["ibs"], m["ibs_day"] = f((c - lo) / (hi - lo)), f((c - rl) / (rh - rl))
    d = np.where(ok, np.r_[np.nan, np.diff(m["adj"])] / m["atr"], np.nan); m["d1"] = pd.Series(d).ffill().shift(1).to_numpy()
    q = pd.Series(d < 0).astype(int); m["run"] = q.groupby((q == 0).cumsum()).cumsum().shift(1).fillna(0).to_numpy()
    a = pd.Series(m["adj"]); m["up200"] = (a > a.rolling(200).mean()).shift(1, fill_value=False).to_numpy(); m["dow"] = m["idx"].dayofweek.to_numpy(); return m


def hold(m, sig, out, stop, side=1, ent=-1):
    """Trade result (net) and the excess over the average same-hours trade of the same calendar era (rolling 250 sessions, past only)."""
    r = R.run(m, np.where(sig, side, 0), ent, None if stop is None else stop * m["atr"], out=out); al = R.run(m, np.full(len(sig), side), ent, None if stop is None else stop * m["atr"], out=out)[:, 0] + m["cost"]
    base = pd.Series(al).rolling(250, min_periods=60).mean().shift(1).to_numpy(); x = r[:, 0].copy(); on = sig & m["ok"]; x[on] -= np.nan_to_num(base[on]); return r, x


def rebal(M):
    """Daily drift of a 60/40 mix, averaged over bands 0-2.5% (threshold) and since month end (calendar). Uses closes up to the session before."""
    e, z = M["ES"], M["ZN"]; ix = e["idx"]; g = lambda m: pd.Series(np.r_[0, np.diff(m["adj"])] / m["C"][:, -1], m["idx"]).reindex(ix).fillna(0).to_numpy(); re, rz = g(e), g(z); n = len(ix); th = np.zeros(n); cal = np.zeros(n)
    w = np.full(26, .6); b = np.arange(26) / 1000; c = .6; mon = ix.month.to_numpy(); last = np.r_[mon[1:] != mon[:-1], False]
    for i in range(n):
        w = w * (1 + re[i]) / (1 + w * re[i] + (1 - w) * rz[i]); th[i] = (w - .6).mean(); w = np.where(np.abs(w - .6) > b, .6, w); c = c * (1 + re[i]) / (1 + c * re[i] + (1 - c) * rz[i]); cal[i] = c - .6; c = .6 if last[i] else c
    left = pd.Series(1, ix).groupby([ix.year, ix.month]).cumcount(ascending=False).to_numpy()
    return {"threshold": pd.Series(np.r_[np.nan, th[:-1]], ix), "calendar": pd.Series(np.r_[np.nan, cal[:-1]], ix), "left": pd.Series(left, ix)}


def build(M):
    """{(family, setting): {market: (result n x 3, excess)}}"""
    G = {}; rb = rebal(M)
    for x, w, tr, ex, st in itertools.product((.1, .2, .3), ("ibs", "ibs_day"), (False, True), EX, (None, 1.0)):
        G["weak close", (x, w, "above 200d" if tr else "any trend", ex, st)] = {s: hold(M[s], (M[s][w] < x) & (M[s]["up200"] | (not tr)), EX[ex], st) for s in IDX}
    for k, tr, ex, st in itertools.product((0., .25, .5), (False, True), EX, (None, 1.0)):
        G["red day", (k, "above 200d" if tr else "any trend", ex, st)] = {s: hold(M[s], (M[s]["d1"] < -k) & (M[s]["up200"] | (not tr)), EX[ex], st) for s in IDX}
    for n, ex, st in itertools.product((2, 3), EX, (None, 1.0)):
        G["red days in a row", (n, ex, st)] = {s: hold(M[s], M[s]["run"] >= n, EX[ex], st) for s in IDX}
    for k, ex, st in itertools.product((0., .25), EX, (None, 1.0)):
        G["turnaround Tuesday", (k, ex, st)] = {s: hold(M[s], (M[s]["dow"] == 1) & (M[s]["d1"] < -k), EX[ex], st) for s in IDX}
    for kind, q, ex in itertools.product(("threshold", "calendar last 5 days"), (0., 1.0), ("09:00", "16:00")):
        v = rb[kind.split()[0]]; sd = v.rolling(250, min_periods=60).std().shift(1); z = v / sd; z = z.where(rb["left"] < 5) if kind[0] == "c" else z; d = {}
        for s in ("ES", "ZN"):
            sg = z.reindex(M[s]["idx"]).to_numpy(); side = np.where(sg > q, -1, np.where(sg < -q, 1, 0)) * (1 if s == "ES" else -1); r = R.run(M[s], side, -1, out=EX[ex]); d[s] = (r, r[:, 0])
        G["rebalancing", (kind, q, ex)] = d
    for g, k, way in itertools.product(((15, 21), (16, 21), (18, 21), (9, 15), (-1, 21)), (.1, .2, .3), ("fade", "follow")):
        a, b = M["NQ"], M["ES"]; com = a["idx"].intersection(b["idx"]); ia, ib = a["idx"].get_indexer(com), b["idx"].get_indexer(com); e = g[0]
        mv = lambda m, i: (((m["C"][:, e] - m["prev"]) if e >= 0 else m["d1"] * m["atr"]) / m["atr"])[i]; gap = np.nan_to_num(mv(a, ia) - mv(b, ib)); s = np.where(np.abs(gap) > k, np.sign(gap), 0) * (-1 if way == "fade" else 1)
        sa, sb = np.zeros(len(a["idx"])), np.zeros(len(b["idx"])); sa[ia], sb[ib] = s, -s; ra, rb_ = R.run(a, sa, e, out=g[1]), R.run(b, sb, e, out=g[1]); G["NQ-ES spread", (g[0], k, way)] = {"NQ": (ra, ra[:, 0]), "ES": (rb_, rb_[:, 0])}
    for side, e, x in ((1, -1, 9), (1, -1, 11), (1, -1, 8), (-1, 9, 15), (-1, 9, 18), (-1, 13, 16), (-1, 13, 18)):
        m = M["GC"]; r = R.run(m, np.full(len(m["idx"]), side), e, out=x); G["gold hours", (side, e, x)] = {"GC": (r, r[:, 0])}
    return G


def pool(d, M, ix, col):
    """Average over the markets open that day; spreads are the sum of their two legs."""
    return np.nanmean(np.column_stack([pd.Series(v[0][:, 0] if col == 0 else v[1], M[s]["idx"]).reindex(ix).to_numpy() for s, v in d.items()]), 1)


def st(x):
    """Per-trade statistics; t from daily values so that days without a trade count."""
    y = x[np.isfinite(x) & (x != 0)]
    if len(y) < 30:
        return {"n": len(y), "t": 0., "p": 1.}
    t = y.mean() / y.std() * len(y) ** .5; return {"n": len(y), "win": round(float((y > 0).mean()), 3), "avg": round(float(y.mean()), 4), "pf": round(float(y[y > 0].sum() / -y[y < 0].sum()), 2), "t": round(float(t), 2), "p": round(float(norm.sf(t)), 4)}


def main():
    OUT.mkdir(exist_ok=True); import warnings; warnings.simplefilter("ignore"); M = {s: prep(s) for s in IDX + ["ZN", "GC"]}; G = build(M); ix = M["ES"]["idx"]; cut = lambda p: np.asarray((ix >= p[0]) & (ix <= p[1])); a, b, l = cut(R.OLD), cut(R.NEW), cut(R.LAST); rows = []
    for (fam, g), d in G.items():
        n, x = pool(d, M, ix, 0), pool(d, M, ix, 1); rows.append({"family": fam, "setting": str(g), **{f"{q}_{w}_{k}": v for q, c in (("old", a), ("new", b), ("last12", l)) for w, y in (("net", n), ("exc", x)) for k, v in st(y[c]).items()}})
    T = pd.DataFrame(rows); T.to_csv(OUT / "grid.csv", index=False); pick = T.loc[T.groupby("family").old_net_t.idxmax()]; bar = .05 / len(pick); out = {"settings": len(T), "bar": bar, "exam": []}
    for _, q in pick.iterrows():
        key = next(k for k in G if k[0] == q.family and str(k[1]) == q.setting); e = {"family": q.family, "setting": q.setting, "old": {k: q[f"old_net_{k}"] for k in ("n", "win", "pf", "t")}, "new": {k: q[f"new_net_{k}"] for k in ("n", "win", "avg", "pf", "t", "p")}, "new_excess_t": q.new_exc_t, "last12": {k: q[f"last12_net_{k}"] for k in ("n", "t")},
             "markets": {s: st(v[0][(M[s]["idx"] >= R.NEW[0]), 0]) for s, v in G[key].items()}, "pass": bool(q.new_net_p < bar and q.new_exc_p < bar)}; out["exam"].append(e); print(json.dumps(e, default=float), "\n")
    json.dump(out, open(OUT / "exam.json", "w"), indent=1, default=float); print(out["settings"], bar)
    print(T.groupby("family")[["old_net_t", "new_net_t", "new_exc_t"]].describe().loc[:, (slice(None), ["count", "min", "50%", "max"])].round(2).to_string())


if __name__ == "__main__":
    main()
