"""Round 12a: rebuild the @thatonequant TikTok test bench (stills only, audio not heard) on our NQ minutes.

His search: opening range breakout, 1 NQ, $14.50 costs, one trade a day, first break only.
  range 5..100 min (20) x target 0.5..10 x stop (20) x stop 0.2..2.0 x range (10)
  x exit 11:30/12:30/1:30/2:30/4:00 (5) x side both/long/short/with/against (5) = 100,000 versions.
Search years 2023-24, locked years 2025-26. "with/against" is not defined in the video; here it means the
20-day trend. Then his three checks: probability of backtest overfitting (16 blocks, 8 v 8, 12,870 splits),
White's Reality Check (1,000 redraws) and the best Sharpe luck alone would give (Deflated Sharpe, eq. 1).
Run: python round12_video.py
"""
import itertools
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_data as X  # noqa: E402

OUTD = X.RES / "round12"
OUTD.mkdir(exist_ok=True)
RANGES = np.arange(5, 101, 5)
STOPS = np.round(np.arange(1, 11) * 0.2, 1)
TARGETS = np.arange(1, 21) * 0.5
EXITS = np.array([150, 210, 270, 330, 420])   # minutes after 9:00: 11:30 12:30 1:30 2:30 4:00
EXIT_N = ["11:30", "12:30", "1:30", "2:30", "4:00"]
SIDES = ["both", "long", "short", "with", "against"]
TICK, NQ_MULT, NQ_COST = 0.25, 20.0, 14.50


@numba.njit(cache=True, parallel=True)
def grid(O, H, L, C, ranges, stops, targets, exits):
    """Points per contract (NaN = no trade), day x range x stop x target x exit; plus side per day x range x exit."""
    nd = C.shape[0]; nr, ns, nt, nx = len(ranges), len(stops), len(targets), len(exits)
    out = np.full((nd, nr, ns, nt, nx), np.nan, np.float32)
    side = np.zeros((nd, nr), np.int8)
    for d in numba.prange(nd):
        for a in range(nr):
            e0 = 30 + ranges[a]
            hi = H[d, 30:e0].max(); lo = L[d, 30:e0].min(); rng = hi - lo
            if rng <= 0:
                continue
            up = hi + TICK; dn = lo - TICK; s = 0; ei = -1
            for i in range(e0, exits[-1] - 1):
                u = H[d, i] >= up; v = L[d, i] <= dn
                if u and v:   # both edges in one minute: the edge nearer the open went first
                    s = 1 if up - O[d, i] <= O[d, i] - dn else -1
                elif u:
                    s = 1
                elif v:
                    s = -1
                if s != 0:
                    ei = i
                    break
            if s == 0:
                continue
            side[d, a] = s
            e = max(up, O[d, ei]) if s > 0 else min(dn, O[d, ei])
            for b in range(ns):
                risk = stops[b] * rng; st = e - s * risk
                stop_i = 100000; stop_p = 0.0; k = 0      # k = targets already reached
                ti = np.full(nt, 100000); tp = np.zeros(nt)
                for i in range(ei, exits[-1]):
                    if (s > 0 and L[d, i] <= st) or (s < 0 and H[d, i] >= st):   # stop first if both in one minute
                        stop_i = i; stop_p = st if i == ei else (min(st, O[d, i]) if s > 0 else max(st, O[d, i]))
                        break
                    if i > ei:
                        while k < nt:
                            tg = e + s * targets[k] * risk
                            if (s > 0 and H[d, i] >= tg) or (s < 0 and L[d, i] <= tg):
                                ti[k] = i; tp[k] = tg; k += 1
                            else:
                                break
                        if k == nt:
                            break
                for x in range(nx):
                    xe = exits[x]
                    if ei >= xe:
                        continue
                    for t in range(nt):
                        if ti[t] < stop_i and ti[t] < xe:
                            p = tp[t]
                        elif stop_i < xe:
                            p = stop_p
                        else:
                            p = C[d, xe - 1]
                        out[d, a, b, t, x] = (p - e) * s
    return out, side


def versions(pts, side, trend, mult=NQ_MULT, cost=NQ_COST):
    """days x 100,000 matrix of dollars, columns ordered side, range, stop, target, exit."""
    nd = len(pts)
    usd = np.nan_to_num(pts * mult - cost, nan=0.0).astype(np.float32)
    tr = trend[:, None]
    ms = [np.ones_like(side, bool), side > 0, side < 0, (side * tr) > 0, (side * tr) < 0]
    return np.concatenate([(usd * m[:, :, None, None, None]).reshape(nd, -1) for m in ms], 1)


def label(k):
    f, a, b, t, x = np.unravel_index(k, (5, 20, 10, 20, 5))
    return f"{RANGES[a]}m range, stop {STOPS[b]}x, target {TARGETS[t]}x, out {EXIT_N[x]}, {SIDES[f]}"


def index(r, s, t, x, f):
    return int(np.ravel_multi_index((SIDES.index(f), list(RANGES).index(r), int(round(s * 5)) - 1, int(t * 2) - 1, EXIT_N.index(x)), (5, 20, 10, 20, 5)))


def sharpe(M):
    return M.mean(0) / np.maximum(M.std(0), 1e-9) * np.sqrt(252)


def pbo(M, metric="sum", nb=16, chunk=400):
    """Bailey et al. CSCV: share of splits where the in-sample best lands in the worse half out of sample."""
    blocks = np.array_split(np.arange(len(M)), nb)
    S1 = np.stack([M[b].sum(0) for b in blocks]).astype(np.float32); S2 = np.stack([(M[b] ** 2).sum(0) for b in blocks]).astype(np.float32)
    n = np.array([len(b) for b in blocks], np.float32)
    W = np.zeros((len(list(itertools.combinations(range(nb), nb // 2))), nb), np.float32)
    for i, c in enumerate(itertools.combinations(range(nb), nb // 2)):
        W[i, list(c)] = 1
    tot1, tot2 = S1.sum(0), S2.sum(0)
    ranks = np.zeros(len(W)); oos_v = np.zeros(len(W)); picks = np.zeros(len(W), int)
    for i in range(0, len(W), chunk):
        w = W[i:i + chunk]
        a1 = w @ S1; b1 = tot1 - a1
        if metric == "sum":
            ins, oos = a1, b1
        else:
            a2 = w @ S2; b2 = tot2 - a2; na = (w @ n)[:, None]; nbb = n.sum() - na
            ma, mb = a1 / na, b1 / nbb
            ins = ma / np.sqrt(np.maximum(a2 / na - ma ** 2, 1e-9)); oos = mb / np.sqrt(np.maximum(b2 / nbb - mb ** 2, 1e-9))
        k = ins.argmax(1); v = oos[np.arange(len(w)), k]
        ranks[i:i + chunk] = ((oos < v[:, None]).sum(1) + 0.5 * ((oos == v[:, None]).sum(1) - 1) + 1) / (M.shape[1] + 1)
        oos_v[i:i + chunk] = v; picks[i:i + chunk] = k
    return {"pbo": float((ranks < 0.5).mean()), "median_rank": float(np.median(ranks)), "oos_loss_share": float((oos_v < 0).mean()),
            "distinct_picks": int(len(np.unique(picks)))}, ranks


def reality_check(M, k, n=1000, seed=12, studentized=False):
    """Best version's total against the best of all versions when each one's own average is removed (days redrawn)."""
    rng = np.random.default_rng(seed)
    nd = len(M); mu = M.mean(0); Z = M - mu
    if studentized:
        sd = np.maximum(M.std(0), 1e-9); Z = Z / sd; mine = float(mu[k] / sd[k] * nd)
    else:
        mine = float(M[:, k].sum())
    W = rng.multinomial(nd, np.full(nd, 1 / nd), size=n).astype(np.float32)
    best = np.concatenate([(W[i:i + 100] @ Z.astype(np.float32)).max(1) for i in range(0, n, 100)])
    return {"mine": mine, "luck_typical": float(np.median(best)), "p": float((best >= mine).mean())}, best


def luck_sharpe(sd_across, n):
    g = 0.5772156649
    return float(sd_across * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e))))


def main():
    D = X.prep("video")
    idx = D["idx"]
    pts, side = grid(D["O"], D["H"], D["L"], D["C"], RANGES, STOPS, TARGETS, EXITS)
    per = {"search 2023-24": (idx >= "2023-01-01") & (idx < "2025-01-01"), "locked 2025-26": idx >= "2025-01-01",
           "unseen 2010-18": idx < "2019-01-01", "2019-22": (idx >= "2019-01-01") & (idx < "2023-01-01")}
    a = per["search 2023-24"]; M = versions(pts[a], side[a], D["trend"][a])
    tot = M.sum(0); k = int(tot.argmax()); his = index(30, 2.0, 2.5, "2:30", "both")
    out = {"days": int(a.sum()), "our_best": label(k), "our_best_usd": float(tot[k]), "his_settings_usd": float(tot[his]),
           "his_rank": int((tot > tot[his]).sum() + 1), "his_sharpe": float(sharpe(M[:, [his]])[0]),
           "checks_vs_video": {n: [float(tot[index(*i)]), v] for n, i, v in [
               ("30m 2.0x 2.5 2:30 both", (30, 2.0, 2.5, "2:30", "both"), 154186), ("25m 2.0x 2.5 2:30 both", (25, 2.0, 2.5, "2:30", "both"), 130107),
               ("25m 1.8x 2.5 12:30 both", (25, 1.8, 2.5, "12:30", "both"), 108458), ("40m 0.6x 2 12:30 long", (40, 0.6, 2.0, "12:30", "long"), 36378),
               ("65m 1.0x 9 2:30 short", (65, 1.0, 9.0, "2:30", "short"), 790)]}}
    print(json.dumps(out, indent=1), flush=True)
    out["pbo"], ranks = pbo(M)
    out["reality_check"], best = reality_check(M, his)
    srs = sharpe(M); out["luck_sharpe_100k"] = luck_sharpe(srs.std(), M.shape[1])
    out["share_profitable_search"] = float((tot > 0).mean())
    for n in list(per)[1:]:
        m = per[n]; t = versions(pts[m], side[m], D["trend"][m]).sum(0)
        out[n] = {"his_usd": float(t[his]), "his_rank": int((t > t[his]).sum() + 1), "share_of_versions_profitable": float((t > 0).mean()), "median_usd": float(np.median(t))}
    json.dump(out, open(OUTD / "video.json", "w"), indent=1)
    np.savez_compressed(OUTD / "video_dists.npz", ranks=ranks.astype(np.float32), luck=best.astype(np.float32))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
