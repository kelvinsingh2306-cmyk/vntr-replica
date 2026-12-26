"""Round 12b: strategy A and A7 through the video's checks, plus the one clean exam left (2010-2018).

Rules written down before looking at any 2010-2018 result of A or A7 (Dec 26 2026):
  Units: R (1R = the trade's own stop distance), so every trade risks the same money in every year.
  Stop cap: 0.39 x 20-day average range (what $300 on 1 MNQ has been lately), as in round 7.
  Costs: "today's costs" = 1.25 points x (that day's 20-day range / last-12-month median range), i.e. the share of
  the move costs take now; also shown: no costs, and a flat 1.25 points (harsh when NQ was at 2,000-7,000).
  Main exam: A's average R on 2010-2018 after today's costs is above 0 with one-sided p < 0.05 (bootstrap). Same for A7.
  PBO < 5%, Reality Check p < 5%, deflated Sharpe > 95%, as in the papers.
  Deflated Sharpe counts every version tried in rounds 1-11 (TRIALS), not only this file's grid.
Family for PBO / Reality Check: 10,080 neighbours of A (range, stop, target, exit, trend / candle / calm-day gates, cap
rule) with A's entry (first 5-minute close outside the range until 11:00).
Run: python round12.py checks
"""
import itertools
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_data as X  # noqa: E402
import round12_video as VD  # noqa: E402
R = X.R

OUTD = VD.OUTD
PTS_COST = 1.25     # $2.50 per MNQ round trip
# rows in results/ of rounds 1-11: v1 grids 56+56+64, v2 25, zoo 192, improve A 360+26+20, plans 82, r7 36, r8 32, r9 38, r10 28, r11 1144+9
TRIALS = 56 + 56 + 64 + 25 + 192 + 360 + 26 + 20 + 82 + 36 + 32 + 38 + 28 + 1144 + 9
PER = {"2010-18 (never seen)": ("2010-01-01", "2018-12-31"), "2019-22 (picked on)": ("2019-01-01", "2022-12-31"),
       "2023-26 (looked at often)": ("2023-01-01", "2026-12-31"), "last 12 months": ("2025-12-24", "2026-12-31")}


def market():
    D = X.prep(); O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    rth = H[:, 30:].max(1) - L[:, 30:].min(1)
    wild = np.r_[np.nan, rth[:-1]] / D["atr"] > 1.3
    drive = np.sign(C[:, 44] - O[:, 30])
    trend = np.where(~wild, D["trend"], 0).astype(np.int64)
    gate = np.where(drive * trend > 0, trend, 0).astype(np.int64)
    m = dict(D=D, idx=D["idx"], nd=D["nd"], gate=gate, rng=H[:, 30:45].max(1) - L[:, 30:45].min(1), atr=D["atr"], market="MNQ",
             wild=wild, drive=drive, **R.SPEC["MNQ"])
    a12 = np.nanmedian(m["atr"][m["idx"] >= "2025-12-24"])
    m["cost_today"] = PTS_COST * np.nan_to_num(m["atr"], nan=a12) / a12
    return m


def rules(m, relative=True):
    cap = R.cap_points(m, relative)
    a = R.run(m, cap)
    a7, _ = R.combine(a, R.run(m, cap, stop="capped", target="2 ranges"), m["rng"] > cap)
    return {"A": a, "A7": a7}


def in_r(m, t, cost="today"):
    on = t["side"] != 0
    c = {"today": m["cost_today"], "none": 0.0, "flat": PTS_COST}[cost]
    return np.where(on, (t["pts"] - c) / np.maximum(t["risk"], 1e-9), 0.0), on


def mask(m, p):
    return np.asarray((m["idx"] >= PER[p][0]) & (m["idx"] <= PER[p][1]))


def boot_p(x, n=20000, seed=1):
    """One-sided bootstrap p for mean > 0 and 90% interval."""
    if len(x) < 5:
        return None, None, None
    rng = np.random.default_rng(seed); b = np.concatenate([x[rng.integers(0, len(x), (2000, len(x)))].mean(1) for _ in range(n // 2000)])
    return float((b - x.mean() >= x.mean()).mean()), float(np.quantile(b, .05)), float(np.quantile(b, .95))


def summary(m, t, msk, cost="today"):
    r, on = in_r(m, t, cost); x = r[on & msk]; day = r[msk]
    if len(x) < 5:
        return {"trades": int(len(x))}
    eq = np.cumsum(day); p, lo, hi = boot_p(x)
    return {"trades": int(len(x)), "win": round(float((x > 0).mean()), 3), "avg_r": round(float(x.mean()), 3), "lo90": round(lo, 3), "hi90": round(hi, 3), "p": round(p, 4),
            "pf": round(float(x[x > 0].sum() / -x[x < 0].sum()), 2), "total_r": round(float(x.sum()), 1), "worst_dip_r": round(float((eq - np.maximum.accumulate(eq)).min()), 1),
            "sharpe": round(float(day.mean() / day.std() * np.sqrt(252)), 2)}


@numba.njit(cache=True, parallel=True)
def family(H, L, C, O, cap, cost, ranges, stops, targets, exits):
    """Net R for every day x range x stop x target x exit x cap rule (0 skip, 1 cut), A's entry, plus breakout side."""
    nd = C.shape[0]; nr, ns, nt, nx = len(ranges), len(stops), len(targets), len(exits)
    out = np.zeros((nd, nr, ns, nt, nx, 2), np.float32); side = np.zeros((nd, nr), np.int8)
    for d in numba.prange(nd):
        for a in range(nr):
            e0 = 30 + ranges[a]; hi = H[d, 30:e0].max(); lo = L[d, 30:e0].min(); rng = hi - lo
            if rng <= 0:
                continue
            s = 0; ei = -1
            for i in range(e0 + 4, 121, 5):
                if C[d, i] > hi:
                    s = 1
                elif C[d, i] < lo:
                    s = -1
                if s != 0:
                    ei = i; break
            if s == 0:
                continue
            side[d, a] = s; e = C[d, ei]
            for b in range(ns):
                for c in range(2):
                    raw = stops[b] * rng; risk = raw
                    if raw > cap[d]:
                        if c == 0:
                            continue
                        risk = cap[d]
                    if risk < 1.0:
                        continue
                    st = e - s * risk
                    for t in range(nt):
                        tg = e + s * targets[t] * raw; done = False; x = 0
                        for i in range(ei + 1, exits[-1]):
                            while x < nx and i == exits[x]:
                                out[d, a, b, t, x, c] = ((C[d, i - 1] - e) * s - cost[d]) / risk; x += 1
                            p = 0.0
                            if (s > 0 and L[d, i] <= st) or (s < 0 and H[d, i] >= st):
                                p = min(st, O[d, i]) if s > 0 else max(st, O[d, i]); done = True
                            elif (s > 0 and H[d, i] >= tg) or (s < 0 and L[d, i] <= tg):
                                p = max(tg, O[d, i]) if s > 0 else min(tg, O[d, i]); done = True
                            if done:
                                for y in range(x, nx):
                                    out[d, a, b, t, y, c] = ((p - e) * s - cost[d]) / risk
                                break
                        if not done:
                            for y in range(x, nx):
                                out[d, a, b, t, y, c] = ((C[d, exits[y] - 1] - e) * s - cost[d]) / risk
    return out, side


FR = np.array([5, 10, 15, 20, 30, 45, 60]); FS = np.array([0.5, 0.75, 1.0, 1.25, 1.5]); FT = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 50.0]); FX = np.array([180, 300, 420])
GATES = list(itertools.product([0, 1], repeat=3))  # trend, candle, calm


def family_matrix(m, msk):
    D = m["D"]
    out, side = family(D["H"][msk], D["L"][msk], D["C"][msk], D["O"][msk], R.cap_points(m, True)[msk], m["cost_today"][msk], FR, FS, FT, FX)
    tr = D["trend"][msk][:, None]; calm = ~m["wild"][msk][:, None]
    dr = np.stack([np.sign(D["C"][msk][:, 29 + r] - D["O"][msk][:, 30]) for r in FR], 1)
    cols = []
    for g in GATES:
        k = side != 0
        if g[0]: k = k & (side * tr > 0)
        if g[1]: k = k & (side * dr > 0)
        if g[2]: k = k & calm
        cols.append((out * k[:, :, None, None, None, None]).reshape(len(out), -1))
    return np.concatenate(cols, 1)


def fam_index(cut):
    return int(np.ravel_multi_index((GATES.index((1, 1, 1)), 2, 2, 2, 2, int(cut)), (8, 7, 5, 6, 3, 2)))


def fam_label(k):
    g, a, b, t, x, c = np.unravel_index(k, (8, 7, 5, 6, 3, 2)); n = [w for w, f in zip(("trend", "candle", "calm"), GATES[g]) if f]
    return f"{FR[a]}m range, stop {FS[b]}x, target {FT[t]}x, out {['12:00','14:00','16:00'][x]}, {'+'.join(n) or 'no gate'}, {'cut' if c else 'skip'} big ranges"


def dsr(x, sd_ann, n):
    """Deflated Sharpe: chance the true Sharpe beats the best that n lucky tries would show. Returns (annual luck hurdle, probability)."""
    sr = x.mean() / x.std(); h = VD.luck_sharpe(sd_ann, n); s0 = h / np.sqrt(252)
    z = (sr - s0) * np.sqrt(len(x) - 1) / np.sqrt(1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr ** 2)
    return h, float(norm.cdf(z))


def checks():
    m = market(); T = rules(m); out = {"trials_rounds_1_11": TRIALS, "summary": {}, "years": {}, "checks": {}}
    for n, t in T.items():
        out["summary"][n] = {p: {c: summary(m, t, mask(m, p), c) for c in ("today", "none", "flat")} for p in PER}
        r, on = in_r(m, t); y = m["idx"].year
        out["years"][n] = {int(k): [int(on[y == k].sum()), round(float(r[y == k].sum()), 1), round(float((r[on & (y == k)] > 0).mean()), 2)] for k in np.unique(y)}
    for name, msk in (("2019-26 (all we had)", np.asarray(m["idx"] >= "2019-01-01")), ("2010-26 (everything)", np.ones(m["nd"], bool))):
        M = family_matrix(m, msk); sr = VD.sharpe(M); c = {"versions": M.shape[1], "best": fam_label(int(sr.argmax())), "best_sharpe": float(sr.max())}
        c["pbo"], _ = VD.pbo(M, "sharpe"); c["sr_sd"] = float(sr.std())
        for cut, n in ((0, "A"), (1, "A7")):
            k = fam_index(cut); r, _ = in_r(m, T[n])
            rc, _ = VD.reality_check(M, k, studentized=True)
            h, p = dsr(r[msk], float(sr.std()), TRIALS)
            c[n] = {"match_engine_r": [round(float(M[:, k].sum()), 1), round(float(r[msk].sum()), 1)], "rank": int((sr > sr[k]).sum() + 1), "sharpe": float(sr[k]),
                    "reality_p": rc["p"], "luck_sharpe": h, "dsr_prob": p}
        out["checks"][name] = c
    M = family_matrix(m, mask(m, "2010-18 (never seen)")); sr = VD.sharpe(M)
    out["unseen_rank"] = {n: [int((sr > sr[fam_index(i)]).sum() + 1), float(sr[fam_index(i)])] for i, n in enumerate(("A", "A7"))}
    out["unseen_share_versions_positive"] = float((M.sum(0) > 0).mean())
    json.dump(out, open(OUTD / "checks.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"checks": checks}[sys.argv[1]]()
