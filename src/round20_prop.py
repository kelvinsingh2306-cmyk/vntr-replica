"""Round 20d: the delta burst (15 min, 3 sd, follow, 60 min), on a second market and on prop accounts. Fixed before running.
  Russell : same rule, same numbers, RTY 2017-26 (1-minute bars already owned)
  Stop    : .15 / .25 / .50 of the average range, or none; chosen on 2010-18 only (best t)
  Accounts: Lucid Flex 50K and Tradeify Growth Gauntlet 50K, round 19's calm sizing (10% of the loss room in the eval, 5% funded, at least 1 micro), one account at a
            time for 3 years, rebuy on failure. D + W alone against D + W + burst and burst alone. Years 2019-26, with full, half and no edge.
Run: python round20_prop.py"""
import json
import numba, numpy as np, pandas as pd
import round12 as Z, round12_rty as RT, round14 as F, round16 as R, round19_plan as P, round19_size as S, round20 as Q


@numba.njit(cache=True)
def walk2(O, H, L, C, a, cost, side, stp, hold):
    """As round20.walk, plus worst and best open result. Rows: day, net, gross, side, bar, worst, best (ranges)."""
    res = []
    for d in range(len(a)):
        if not a[d] > 0: continue
        i = 30
        while i < 418:
            s = side[d, i]
            if s == 0: i += 1; continue
            e = O[d, i + 1]; last = min(i + hold, 419); x = C[d, last]; k = i + 1; w = b = 0.0
            while k <= last:
                lo = e - L[d, k] if s > 0 else H[d, k] - e; hi = H[d, k] - e if s > 0 else e - L[d, k]
                if lo >= stp * a[d]:
                    gap = (e - O[d, k]) * s; f = max(stp * a[d], gap); x = e - s * f; w = min(w, -f); break
                w = min(w, -lo); b = max(b, hi); k += 1
            g = (x - e) * s / a[d]; c = cost[d] / a[d]; res.append((d, g - c, g, s, i + 1, min(w / a[d], g) - c, max(b / a[d], g) - c)); i = min(k, last)
    return np.array(res)


def rule(m, stop=np.inf):
    D = m["D"]; O, H, L, C = (np.asarray(D[k], float) for k in "OHLC"); n = len(m["atr"]); x = Q.roll(Q.delta(D), 15); s = np.where(np.abs(x) > 3 * Q.sd20(x), np.sign(x), 0).astype(np.int64); s[:, :44] = 0
    return walk2(O, H, L, C, np.asarray(m["atr"], float), np.broadcast_to(np.asarray(m["cost_today"], float), (n,)).copy(), s, stop, 60)


def main():
    out = {}; r = RT.rty(); ix = pd.DatetimeIndex(r["idx"]); t = rule(r)
    for n, c in (("2017-20", ix < "2021"), ("2021-26", ix >= "2021"), ("all", ix > "2000")): out["RTY " + n] = Q.st(t, np.asarray(c)); print("RTY", n, out["RTY " + n])
    m = Z.market(); ix = pd.DatetimeIndex(m["idx"]); new = np.asarray(ix >= Q.SPLIT); best = (-9, None)
    for s in (.15, .25, .5, np.inf):
        t = rule(m, s); a, b = Q.st(t, ~new), Q.st(t, new); out[f"stop {s}"] = [a, b]; print("stop", s, a, b); best = max(best, (a["t"], s))
    t = rule(m, .25 if best[1] == np.inf else best[1]); s = .25 if best[1] == np.inf else best[1]; print("stop used", s); usd = 2 * 150.0 / Z.R.cap_points(m, True) * np.asarray(m["atr"], float); cost = np.broadcast_to(np.asarray(m["cost_today"], float), (len(ix),)) / np.asarray(m["atr"], float)
    B = S.bets(); day = t[:, 0].astype(int); nth = pd.Series(day).groupby(day).cumcount().to_numpy(); cols = []; di = ix.tz_localize(None).normalize()
    for j in range(nth.max() + 1):
        q = t[nth == j]; d = q[:, 0].astype(int); u = usd[d]; z = pd.DataFrame({"pnl": q[:, 1] * u, "worst": q[:, 5] * u, "best": q[:, 6] * u, "risk": (s + cost[d]) * u, "cost": cost[d] * u}, di[d]); B[f"F{j}"] = z.reindex(B["D"].index).fillna(0); cols.append(f"F{j}")
    al = pd.concat([B[c].pnl for c in cols]); al = al[al != 0].sort_index()["2019":]; tot = sum(B[c].pnl for c in cols)["2019":]; cu = tot.cumsum(); out["per MNQ 2019-26"] = dict(trades=len(al), avg=al.mean(), win=(al > 0).mean(), net=tot.sum(), dip=(cu - cu.cummax()).min(), stop_usd_last12m=float(np.nanmedian((s * usd)[ix >= "2025-12-24"])), avg_cost=pd.concat([B[c].cost for c in cols]).replace(0, np.nan).sort_index()["2019":].mean(), years=tot.groupby(tot.index.year).sum().round().to_dict(), most_a_day=len(cols)); print(out["per MNQ 2019-26"])
    A = P.accounts()
    for nm in ("Lucid Flex 50K", "Tradeify Growth Gauntlet 50K"):
        for mx, ks in (("D+W", ["Wn", "D"]), ("burst", cols), ("D+W+burst", ["Wn", "D"] + cols), ("D+burst", ["D"] + cols)):
            o = {l: P.run(S.stack(B, ks, R.NEW, e), A[nm], (.10, .05, .05)) for l, e in (("full", 1), ("half", .5), ("none", 0))}; out[f"{nm} | {mx}"] = o; print(nm, mx.ljust(10), {l: (v["per_year"], v["pass"], v["up_1y"], v["up"], v["payouts_year"]) for l, v in o.items()}, flush=True)
    json.dump(out, open(Q.OUT / "prop.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
