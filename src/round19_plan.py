"""Round 19c: the whole plan as a business: one account at a time, buy the next evaluation when one ends, count every fee and payout. WRITTEN DOWN BEFORE ITS RESULTS WERE SEEN.
Only D and W are used in the plan (both picked on 2010-18 only, so 2019-26 is a fair exam). N was noticed in 2019-26 and is shown as an extra. None of round 19's new signals passed.
Choice: account, mix and risk shares with the best dollars per year over 3 years on 2010-18 with HALF the edge. Exam 2019-26: full, half, no edge, no skill, costs doubled.
Then the real order of days: start on every 5th session of 2019-2025 and run to the end of 2026 (at least a year).
CORRECTED AFTER THE FIRST RUN: accounts too small to afford one micro sat idle forever and blocked the next purchase (evaluations never ended). Now an account
with no trade for 15 sessions is given up (firms close inactive accounts; the longest natural gap between signals is 13). Choice rule and everything else unchanged.
Tradeify Select Daily pays at most 2x the profit since the last payout (help page), which round 19a did not know."""
import itertools, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numba, numpy as np, pandas as pd
import round14 as F, round16 as R, round19_size as S
OUT = S.OUT; YR = 252


@numba.njit(cache=True)
def life(U, path, j, e, T, f, caps, split, c, fe, ff, fl, kmax, mult, cash):
    """Runs one evaluation (and its funded account) from session j. Adds money to cash[j]. Returns (next j, passed, payouts)."""
    n = len(path); cash[j] -= c[0]
    for ph in range(len(T)):
        bal = peak = best = 0.0; nd = 0; ok = False; j0 = j; idle = 0
        while j < n:
            if c[1] > 0 and (j - j0) % 21 == 0: cash[j] -= c[1]
            if j - j0 >= e[8]: return j, 0, 0
            floor = -e[0] if e[1] == 2 else min(peak - e[0], e[2]); goal = max(T[ph], best / e[6]) if e[6] > 0 else T[ph]; g = goal - bal
            if nd + 1 < e[7]: g = 1e9
            if e[5] > 0: g = max(min(max(g, 1.0), e[5] * T[ph]), 1.0)
            if e[6] > 0: g = min(g, e[6] * T[ph])
            p, lo, hi, t, broke = S.sess(U[path[j]], bal - floor, fe, e[3], kmax, g, e[4]); j += 1
            if t == 0:
                idle += 1
                if idle >= 15: return j, 0, 0
                continue
            idle = 0
            if broke: return j, 0, 0
            if e[1] == 1:
                peak = max(peak, bal + hi)
                if bal + p <= min(peak - e[0], e[2]): return j, 0, 0
            bal += p; nd += 1; peak = max(peak, bal); best = max(best, p)
            if bal >= goal - .01 and (e[5] == 0 or best <= e[5] * bal + .01) and nd >= e[7]: ok = True; break
        if not ok: return j, 0, 0
    if j < n: cash[j] -= c[2]
    bal = peak = cyc = best = 0.0; good = 0; since = 0; k = 0; fl0 = -1e9; idle = 0
    while j < n:
        floor = max(-f[0] if f[1] == 2 else min(peak - f[0], f[2]), fl0); locked = floor >= f[2]
        p, lo, hi, t, broke = S.sess(U[path[j]], bal - floor, fl if locked else ff, f[3], kmax, 1e9, f[4]); j += 1; since += 1; idle = 0 if t else idle + 1
        if idle >= 15: return j, 1, k
        if t:
            if broke: return j, 1, k
            if f[1] == 1: peak = max(peak, bal + hi); floor = max(min(peak - f[0], f[2]), fl0)
            bal += p
            if bal <= floor: return j, 1, k
            peak = max(peak, bal); cyc += p; best = max(best, p); good += p >= f[6]
        if (f[5] == 0 or good >= f[5]) and since >= f[7] and cyc >= f[11] and (f[8] == 0 or best <= f[8] * cyc) and bal >= f[9]:
            q = min(caps[min(k, 11)], f[12] * bal, bal - f[10], mult * cyc)
            if q >= f[13] and q > 0:
                cash[j - 1] += q * split[min(k, 11)] - c[3]; bal -= q; k += 1; good = 0; since = 0; cyc = 0.0; best = 0.0
                if f[15] > -1e8: fl0 = max(fl0, f[15])
                if f[1] == 2 or f[2] > 1e8: peak = 0.0
                if k >= f[14] or bal <= fl0: return j, 1, k
    return j, 1, k


@numba.njit(cache=True, parallel=True)
def chains(U, path, e, T, f, caps, split, c, fe, ff, fl, kmax, mult, gap):
    m, n = path.shape; cash = np.zeros((m, n + 1)); inf = np.zeros((m, 3))
    for i in numba.prange(m):
        j = 0
        while j < n:
            j, ok, k = life(U, path[i], j, e, T, f, caps, split, c, fe, ff, fl, kmax, mult, cash[i]); inf[i, 0] += 1; inf[i, 1] += ok; inf[i, 2] += k; j += gap
    return cash, inf


def accounts():
    A = S.firms(); g = json.loads(json.dumps(A["Tradeify Growth Gauntlet 100K"])); g["name"], g["size"] = "Tradeify Growth Gauntlet 150K", 150; g["ev"].update(T=[9000], M=5000, dll=3750); g["fu"].update(M=5000, dll=3750, bal=6500, caps=[2500], minp=1500); g["cost"] = dict(fee=269); A[g["name"]] = g
    A["Tradeify Select Daily 50K"]["fu"]["maxp"] = 5; keep = ["Tradeify Growth Gauntlet 25K", "Tradeify Growth Gauntlet 50K", "Tradeify Growth Gauntlet 100K", g["name"], "Tradeify Select Daily 50K", "Lucid Flex 50K", "Lucid Flex 100K", "Lucid Flex 150K", "Phidias Premium 50K", "Phidias Premium 100K", "FundedNext Futures Flex 150K", "MyFundedFutures Builder 50K"]
    for a in A.values(): a["cost"].setdefault("refund", 0)
    return {k: A[k] for k in keep}


def boot(n, L, m, seed=11, blk=10):
    return (np.random.default_rng(seed).integers(0, n - blk, (m, L // blk + 1))[:, :, None] + np.arange(blk)).reshape(m, -1)[:, :L]


def run(U, a, s, L=3 * YR, m=2000, path=None, gap=2):
    k = {"Lucid": {50: 20, 100: 30, 150: 40}}.get(a["firm"], S.KMAX)[a["size"]]; c, i = chains(U, boot(len(U), L, m) if path is None else path, *F.pack(a), *s, float(k), 2.0 if a["plan"] == "Select Daily" else 1e9, gap); t = c.cumsum(1); y = path.shape[1] / YR if path is not None else L / YR
    o = {"per_year": round(t[:, -1].mean() / y), "up": round((t[:, -1] > 0).mean(), 3), "up_1y": round((t[:, min(YR, t.shape[1] - 1)] > 0).mean(), 3), "median_total": round(np.median(t[:, -1])), "p10": round(np.quantile(t[:, -1], .1)), "p90": round(np.quantile(t[:, -1], .9)), "deepest_hole": round(np.quantile(t.min(1), .1)), "evals_year": round(i[:, 0].mean() / y, 2), "pass": round(i[:, 1].sum() / i[:, 0].sum(), 3), "payouts_year": round(i[:, 2].mean() / y, 2)}
    return o


def main():
    B = S.bets(); B2 = {k: v.copy() for k, v in B.items()}
    for v in B2.values():
        on = (v.pnl != 0) | (v.worst != 0); v.loc[on, ["pnl", "worst", "best"]] = v.loc[on, ["pnl", "worst", "best"]].sub(v.loc[on, "cost"], axis=0); v["risk"] += v["cost"]
    MX = {"D": ["D"], "D+We": ["We", "D"], "D+Wn": ["Wn", "D"]}; out = []
    for nm, a in accounts().items():
        for mx, ks in {**MX, "D+Wn+N*": ["Wn", "N", "D"]}.items():
            dev = S.stack(B, ks, R.OLD, .5); g = {s: run(dev, a, s, m=800)["per_year"] for s in itertools.product((.05, .10, .15, .20, .30, .40, .60), (.05, .10, .15, .25, .40), (.05, .10, .20, .35))}; s = max(g, key=g.get); r = {"account": nm, "mix": mx, "shares": s, "dev_half": g[s]}
            for l, ed in (("full", 1), ("half", .5), ("none", 0), ("noskill", -1)): r[l] = run(S.stack(B, ks, R.NEW, ed), a, s)
            r["cost2"] = run(S.stack(B2, ks, R.NEW, 1), a, s); U = S.stack(B, ks, R.NEW, 1); n = len(U); tot = []
            for st in range(0, n - YR, 5): c, i = chains(U, np.arange(st, n)[None], *F.pack(a), *s, float({"Lucid": {50: 20, 100: 30, 150: 40}}.get(a["firm"], S.KMAX)[a["size"]]), 2.0 if a["plan"] == "Select Daily" else 1e9, 2); t = c[0].cumsum(); tot.append((t[-1] / ((n - st) / YR), t[YR] > 0, t.min()))
            tot = np.array(tot, float); r["real_order"] = {"per_year_median": round(np.median(tot[:, 0])), "worst_start": round(tot[:, 0].min()), "up_share": round((tot[:, 0] > 0).mean(), 2), "up_after_1y": round(tot[:, 1].mean(), 2), "deepest_hole": round(tot[:, 2].min())}; out.append(r)
            q = lambda l: f"${r[l]['per_year']}/y up3y {r[l]['up']:.0%} 1y {r[l]['up_1y']:.0%}"; print(nm.replace("Tradeify ", "")[:22].ljust(23), mx.ljust(8), s, "dev", g[s], "| full", q("full"), "| half", q("half"), "| none", q("none"), "| noskill", r["noskill"]["per_year"], "| cost2", r["cost2"]["per_year"], "| real", r["real_order"], flush=True)
    json.dump(out, open(OUT / "plan.json", "w"), indent=1, default=float); b = max([r for r in out if "*" not in r["mix"]], key=lambda r: r["dev_half"]); print("CHOSEN", json.dumps(b, default=float))


if __name__ == "__main__":
    main()
