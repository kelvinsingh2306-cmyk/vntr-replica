"""Round 19a: how to size trades on a prop account. WRITTEN DOWN BEFORE ANY RESULT WAS SEEN.

Idea: the most a trader can lose is the fee, so an evaluation is an option. With no edge at all, the pass chance cannot beat M / (M + T) = 40% (loss room 2,000, target 3,000),
but a fixed 1-micro size only gets about 22% because the floor trails up behind the profits. Risking a set share of the loss room that is left should close part of that gap.
Bets    : D (stop order), W on MES and MNQ with a stop of half the average range, N. At most one trade per strategy per session, W first, then D or N.
Size    : whole micros, risk = share x loss room left, never above the daily loss limit or the firm's contract limit. If one micro is too big for the budget, one micro is
          traded only if its full stop fits inside the loss room.
Exit    : close at the moment the evaluation target is reached (best open profit before the stop says so).
Shares  : evaluation .10 .15 .20 .30 .40 .60 .99, funded before the floor locks .05 .10 .15 .25 .40, after it locks .05 .10 .20 .35.
Choice  : per account and mix, the shares with the best value on 2010-18 when HALF of each strategy's average profit is taken away. One exam: 2019-26.
          Shown with the full edge, half edge, no edge (zero after costs) and no skill (zero before costs, costs still paid).
Paths   : 4,000 redraws of 10-day blocks. Value = payouts after split minus all fees, per evaluation bought."""
import itertools, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numba, numpy as np, pandas as pd
import round14 as F, round16 as R, round16_prop as P, round17 as W
OUT = R.OUT.parent / "round19"; FE = (.10, .15, .20, .30, .40, .60, .99); FF = (.05, .10, .15, .25, .40); FL = (.05, .10, .20, .35)
KMAX = {25: 10, 50: 40, 100: 80, 150: 120}
LUCID_MAX = {25: 20, 50: 40, 100: 60, 150: 100}


def firms():
    o = {}
    for a in F.FIRMS:
        if a["kind"] != "futures" or a["firm"] in ("Elite Trader Funding",): continue
        a = json.loads(json.dumps(a))
        if a["plan"] == "Growth Gauntlet": a["ev"]["lock"] = 1e9                # help page read 2027-01-01: the floor never locks during the evaluation
        o[a["name"]] = a
    return o


def bets():
    """Per trade and per micro, in today's dollars: pnl, worst, best, risk, cost. Columns of the returned array: days x trades x 5."""
    m, T, U = F.intraday(); idx = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize(); k = 2 * 150.0 / F.Z.R.cap_points(m, True); d = T["D"]; c = m["cost_today"] * k; B = {}
    u = U["D"].reindex(idx).fillna(0); B["D"] = pd.DataFrame({"pnl": u.pnl, "worst": u.worst, "best": u.best, "risk": d["risk"] * k + c, "cost": c}, idx).loc[U["D"].index]; ix = B["D"].index
    for s, n in (("ES", "We"), ("NQ", "Wn")):
        q = W.prep(s); r = np.nan_to_num(R.run(q, np.where((q["ibs"] < .3) & q["up200"], 1, 0), -1, .5 * q["atr"], out=14)) * q["usd"]; B[n] = pd.DataFrame({"pnl": r[:, 0], "worst": r[:, 1], "best": r[:, 2], "risk": .5 * q["usd"] + q["cost"] * q["usd"], "cost": q["cost"] * q["usd"]}, q["idx"]).reindex(ix).fillna(0)
    q = R.load("NQ"); hi, lo = q["H"][:, :15].max(1), q["L"][:, :15].min(1); r = np.nan_to_num(R.breakout(q, *P.RULE)) * q["usd"]; B["N"] = pd.DataFrame({"pnl": r[:, 0], "worst": r[:, 1], "best": r[:, 2], "risk": .5 * (hi - lo) / q["atr"] * q["usd"] + q["cost"] * q["usd"], "cost": q["cost"] * q["usd"]}, q["idx"]).reindex(ix).fillna(0)
    return B


def stack(B, names, per, edge):
    """edge 1 full, .5 half, 0 none after costs, -1 no skill (average = -cost)."""
    o = []
    for n in names:
        x = B[n][per[0]:per[1]].copy(); on = ((x.pnl != 0) | (x.worst != 0)).to_numpy(); a = x.pnl[on].mean(); s = a * (1 - edge) if edge >= 0 else a + x.cost[on].mean(); v = x.to_numpy().copy(); v[~on] = 0
        v[on, 0] -= s; v[on, 1] = np.minimum(v[on, 1] - max(s, 0), np.minimum(v[on, 0], 0)); v[on, 2] = np.maximum(v[on, 2] - max(s, 0), np.maximum(v[on, 0], 0)); o.append(v)
    return np.stack(o, 1)


@numba.njit(cache=True)
def sess(u, room, share, dll, kmax, goal, hard):
    """One session: trades in order. Returns (profit, worst point, best point, traded, broke). goal = profit at which to stop for good."""
    p = 0.0; lo = 0.0; hi = 0.0; t = 0
    for i in range(u.shape[0]):
        if u[i, 3] <= 0 or (u[i, 0] == 0 and u[i, 1] == 0): continue
        left = room + p; cap = left
        if dll > 0: cap = min(cap, dll + p)
        if cap <= 0: break
        n = np.floor(min(share * left, cap * .95) / u[i, 3])
        if n < 1:
            if u[i, 3] < cap * .95: n = 1.0
            else: continue
        n = min(n, kmax); w = u[i, 1] * n; b = u[i, 2] * n; x = u[i, 0] * n; t += 1
        if p + w <= -room: return p + w, p + w, max(hi, p), t, True
        if dll > 0 and p + w <= -dll:
            return -dll, -dll, hi, t, hard > 0
        lo = min(lo, p + w); hi = max(hi, p + b)
        if p + b >= goal: return goal, lo, hi, t, False
        p += x
        if p >= goal: return p, lo, hi, t, False
    return p, lo, hi, t, False


@numba.njit(cache=True)
def life(U, path, e, T, f, caps, split, c, hz, fe, ff, fl, kmax):
    """Same account rules as round14.one, with sizing by share of the loss room."""
    n = len(path); j = 0; fee = c[0]; paid = 0.0
    for ph in range(len(T)):
        bal = peak = best = 0.0; nd = 0; ok = False; j0 = j
        while j < n and j < hz and j - j0 < e[8]:
            if c[1] > 0 and (j - j0) % 21 == 0: fee += c[1]
            floor = -e[0] if e[1] == 2 else min(peak - e[0], e[2]); goal = max(T[ph], best / e[6]) if e[6] > 0 else T[ph]; g = goal - bal
            if nd + 1 < e[7]: g = 1e9
            if e[5] > 0: g = min(max(g, 1.0), e[5] * T[ph]); g = max(g, 1.0)        # best day may be at most this share of the target
            if e[6] > 0: g = min(g, e[6] * T[ph])
            p, lo, hi, t, broke = sess(U[path[j]], bal - floor, fe, e[3], kmax, g, e[4]); j += 1
            if t == 0: continue
            if broke: return -1, 0, 0.0, fee, 0, 0
            if e[1] == 1:
                peak = max(peak, bal + hi)
                if bal + p <= min(peak - e[0], e[2]): return -1, 0, 0.0, fee, 0, 0
            bal += p; nd += 1; peak = max(peak, bal); best = max(best, p)
            if bal >= goal - .01 and (e[5] == 0 or best <= e[5] * bal + .01) and nd >= e[7]: ok = True; break
        if not ok: return (-1 if e[8] < 1e8 else 0), 0, 0.0, fee, 0, 0
    days = j; fee += c[2]; bal = peak = cyc = best = 0.0; good = 0; since = 0; k = 0; fl0 = -1e9; first = 0
    while j < n and j < days + hz:
        floor = -f[0] if f[1] == 2 else min(peak - f[0], f[2]); floor = max(floor, fl0); locked = floor >= f[2]
        p, lo, hi, t, broke = sess(U[path[j]], bal - floor, fl if locked else ff, f[3], kmax, 1e9, f[4]); j += 1; since += 1
        if t:
            if broke: break
            if f[1] == 1:
                peak = max(peak, bal + hi); floor = max(min(peak - f[0], f[2]), fl0)
            bal += p
            if bal <= floor: break
            peak = max(peak, bal); cyc += p; best = max(best, p); good += p >= f[6]
        if (f[5] == 0 or good >= f[5]) and since >= f[7] and cyc >= f[11] and (f[8] == 0 or best <= f[8] * cyc) and bal >= f[9]:
            q = min(caps[min(k, 11)], f[12] * bal, bal - f[10])
            if q >= f[13] and q > 0:
                paid += q * split[min(k, 11)] - c[3]; bal -= q; k += 1; good = 0; since = 0; cyc = 0.0; best = 0.0
                if k == 1: first = j
                if f[15] > -1e8: fl0 = max(fl0, f[15])
                if f[1] == 2 or f[2] > 1e8: peak = 0.0
                if k >= f[14] or bal <= fl0: break
    return 1, days, paid, fee, k, first


@numba.njit(cache=True, parallel=True)
def many(U, path, e, T, f, caps, split, c, hz, fe, ff, fl, kmax):
    o = np.zeros((len(path), 6))
    for i in numba.prange(len(path)):
        r = life(U, path[i], e, T, f, caps, split, c, hz, fe, ff, fl, kmax)
        o[i, 0] = r[0]; o[i, 1] = r[1]; o[i, 2] = r[2]; o[i, 3] = r[3]; o[i, 4] = r[4]; o[i, 5] = r[5]
    return o


def play(U, a, s, kmax=None, raw=False, seed=7):
    r = many(U, F.paths(len(U), seed), *F.pack(a), F.H, *s, float(kmax or KMAX[a["size"]])); ok = r[:, 0] == 1; net = r[:, 2] - r[:, 3]; got = r[:, 4] > 0
    o = {"pass": round(ok.mean(), 3), "days": float(np.median(r[ok, 1])) if ok.any() else None, "paid_share": round(got.mean(), 3), "first_pay": float(np.median(r[got, 5])) if got.any() else None, "value": round(net.mean()), "se": round(net.std() / len(net) ** .5), "fees": round(r[:, 3].mean()), "payouts": round(r[got, 4].mean(), 1) if got.any() else 0}
    return (o, net) if raw else o


MIX = {"D": ["D"], "We": ["We"], "D+We": ["We", "D"], "D+Wn": ["Wn", "D"], "D+We+N": ["We", "N", "D"]}


def main():
    B = bets(); A = firms(); out = []; print({n: {q: (int((b.pnl[p[0]:p[1]] != 0).sum()), round(b.pnl[p[0]:p[1]][lambda z: z != 0].mean(), 1), round(b.risk[p[0]:p[1]][b.pnl != 0].median())) for q, p in (("10-18", R.OLD), ("19-26", R.NEW))} for n, b in B.items()})
    for nm, a in A.items():
        for mx, ks in MIX.items():
            dev = stack(B, ks, R.OLD, .5); g = {s: play(dev, a, s)["value"] for s in itertools.product(FE, FF, FL)}; s = max(g, key=g.get); r = {"account": nm, "mix": mx, "shares": s, "dev_half": g[s]}
            for l, ed in (("full", 1), ("half", .5), ("none", 0), ("noskill", -1)): r[l] = play(stack(B, ks, R.NEW, ed), a, s)
            r["last12"] = play(stack(B, ks, R.LAST, 1), a, s); r["old1"] = play(stack(B, ks, R.NEW, .5), a, (.0, .0, .0)); out.append(r)
            q = lambda l: f"{r[l]['pass']:.0%} {r[l]['paid_share']:.0%} ${r[l]['value']}"; print(nm[:30].ljust(31), mx.ljust(7), s, "dev", g[s], "| full", q("full").ljust(15), "| half", q("half").ljust(15), "| none", q("none").ljust(14), "| noskill", q("noskill").ljust(14), "| 1 micro half", q("old1"), "| 12m", r["last12"]["value"], "| days", r["full"]["days"], r["full"]["first_pay"], flush=True)
    json.dump(out, open(OUT / "size.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
