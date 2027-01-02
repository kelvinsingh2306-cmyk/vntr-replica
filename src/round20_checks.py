"""Round 20c: the two rules that passed (delta burst, closing flow), attacked. Fixed before running.
  twin    : the same rule with delta replaced by the plain price change (no volume, no order flow). If the twin does as well, it is not an order flow edge.
  split   : trades where delta and price twin agree / only delta / only price
  excess  : closing flow minus the average night, and with the nights the weak-close bounce W already owns taken out
  others  : all neighbours, years, one-minute-later fills, doubled costs, correlation with D and W
Run: python round20_checks.py"""
import itertools, json
import numpy as np, pandas as pd
import round12 as Z, round16 as R, round16_prop as P, round17 as W, round20 as Q


def burst(m, x, w=15, th=3, h=60, late=0):
    D = m["D"]; O, H, L, C = (np.asarray(D[k], float) for k in "OHLC"); s = np.where(np.abs(x) > th * Q.sd20(x), np.sign(x), 0).astype(np.int64); s[:, :30 + w - 1] = 0
    if late: s = np.c_[np.zeros((len(s), late), np.int64), s[:, :-late]]
    inf = np.full(s.shape, np.inf); return s, Q.walk(O, H, L, C, np.asarray(m["atr"], float), m["cost_today"], s, inf, inf, h)


def main():
    m = Z.market(); nd = len(m["atr"]); m["cost_today"] = np.broadcast_to(np.asarray(m["cost_today"], float), (nd,)).copy(); ix = pd.DatetimeIndex(m["idx"]); new = np.asarray(ix >= Q.SPLIT); l12 = np.asarray(ix >= "2025-12-24"); D = m["D"]; q = Q.delta(D); C = np.asarray(D["C"], float); O = np.asarray(D["O"], float); out = {}
    dp = np.diff(C, axis=1, prepend=C[:, :1]); dp[:, :30] = 0; dp[:, 30] = C[:, 30] - O[:, 30]; per = (("2010-18", ~new), ("2019-26", new), ("last 12m", l12)); f = lambda r: {p: {k: Q.st(r, s)[k] for k in ("n", "win", "avg", "pf", "t")} for p, s in per}
    for n, x in (("delta", Q.roll(q, 15)), ("price only", Q.roll(dp, 15)), ("volume only, price's side", Q.roll(np.sign(dp) * D["V"], 15))): out["burst " + n] = f(burst(m, x)[1])
    sd, rd = burst(m, Q.roll(q, 15)); sp, rp = burst(m, Q.roll(dp, 15)); ag = np.array([sp[int(r[0]), int(r[4]) - 1] == r[3] for r in rd]); out["burst, price agrees"] = f(rd[ag]); out["burst, delta alone"] = f(rd[~ag]); ag = np.array([sd[int(r[0]), int(r[4]) - 1] == r[3] for r in rp]); out["burst, price alone"] = f(rp[~ag])
    out["burst 1 min late"] = f(burst(m, Q.roll(q, 15), late=1)[1]); m2 = {**m, "cost_today": 2 * m["cost_today"]}; out["burst costs x2"] = f(burst(m2, Q.roll(q, 15))[1])
    out["burst longs"], out["burst shorts"] = f(rd[rd[:, 3] > 0]), f(rd[rd[:, 3] < 0]); 
    for a, b in ((30, 90), (90, 240), (240, 420)): out[f"burst entries {9 + a // 60}:{a % 60:02d}-{9 + b // 60}:{b % 60:02d}"] = f(rd[(rd[:, 4] > a) & (rd[:, 4] <= b)])
    for w, th, h in itertools.product((10, 15, 20), (2.5, 3, 3.5), (30, 60, 90)): out[f"burst near {w}/{th}/{h}"] = f(burst(m, Q.roll(q, w), w, th, h)[1])
    day = pd.Series(rd[:, 1]).groupby(rd[:, 0].astype(int)).sum().reindex(range(nd)).fillna(0); day.index = ix; out["burst by year"] = day.groupby(ix.year).sum().round(2).to_dict()
    # closing flow
    h = W.prep("NQ"); hx = h["idx"]; dix = ix.tz_localize(None).normalize(); hn = {"2010-18": np.asarray(hx < Q.SPLIT), "2019-26": np.asarray(hx >= Q.SPLIT), "last 12m": np.asarray(hx >= "2025-12-24")}
    def night(x):
        s = pd.Series((x < 0).astype(float), dix); sg = np.zeros(len(hx) + 1, bool); sg[hx.searchsorted(s.index, side="right")] = s.to_numpy() > 0; return sg[:-1]
    flow, price = night(q[:, 300:].sum(1)), night(C[:, 419] - C[:, 299]); weak = (h["ibs"] < .3) & h["up200"]; up = h["up200"]; al = np.ones(len(hx), bool)
    def g(sig):
        r, e = W.hold(h, sig, 14, None); o = {}
        for p, c in hn.items(): a, b = W.st(r[c, 0]), W.st(e[c]); o[p] = {"n": a["n"], "win": a.get("win"), "avg": a.get("avg"), "pf": a.get("pf"), "t": a["t"], "t_above_normal_night": b["t"]}
        return o
    for n, s in (("every night", al), ("last 2h sold (delta)", flow), ("last 2h fell (price only)", price), ("sold but price rose", flow & ~price), ("price fell but bought", price & ~flow), ("bounce W", weak), ("sold, not W", flow & ~weak), ("W and sold", weak & flow), ("W, not sold", weak & ~flow), ("sold, above 200d", flow & up), ("sold, below 200d", flow & ~up)): out["night: " + n] = g(s)
    U = P.dollars(); d = U["D"].pnl; r = W.hold(h, flow, 14, None)[0][:, 0]; w = W.hold(h, weak, 14, None)[0][:, 0]; B = pd.DataFrame({"D": d, "burst": day.set_axis(dix).reindex(d.index), "flow night": pd.Series(r, hx).reindex(d.index), "W": pd.Series(w, hx).reindex(d.index)}).fillna(0)["2019":]; out["corr"] = B.corr().round(2).to_dict()
    for k, v in out.items(): print(k.ljust(30), {p: tuple(x.values()) for p, x in v.items()} if "2019-26" in v else v)
    json.dump(out, open(Q.OUT / "checks.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
