"""Round 11 (Kelvin, Dec 12 2026): "Use this [TikTok video] and then also test the other things".

Part 1, the video (@lvrpaid / "Elevare" promo; only stills could be seen, audio not heard). The only concrete method
shown: "market structure (HH/HL) aligned with Alchemy + MSNR", "pinpoint" a key level, price comes back and "hits"
it, buy limit there, "+500 points and they call it a day". Chart labels: TDO (true day open, 00:00 ET), TWO, PDH,
M15/H1 order blocks, ny-am / ny-pm sessions. Our testable reading (MSNR "storyline"):
  - 5-minute swing structure (2-bar pivots): up = last swing high and last swing low both higher than the ones before.
  - Key levels: prior-day high/low, overnight high/low, true day open (00:00 ET), 9:30 open, latest swing high/low.
  - With up structure, a 5-minute close above a key level arms a buy limit at that level (broken resistance becomes
    support); mirror for shorts. Filled if price trades a tick through it within an hour.
  - Stop beyond the last swing low/high (or a fixed share of the 20-day range); target 1-3R; exit 16:00.

Part 2, fastest payout on Lucid Flex 25K (scalps, mean reversion, more than one trade a day):
  - ORB scalp: re-enterable 5-minute breakouts of the 9:30-9:35 or 9:30-9:45 range, small stop/target, up to 3/day.
  - VWAP stretch fade: 5-minute close more than z x 20-day range from session VWAP -> fade back to VWAP.
  - Failed breakout (turtle soup): close outside the 15-min range then back inside -> trade back through the range.
  - Key-level fade: first touch of prior-day / overnight high or low -> limit fade.
  - A with more trades: A + reversal after a stop-out; A on both sides (no trend filter).
  - Overlays: daily profit goal ("+$X and call it a day"), daily loss stop.
Sizing: contracts = floor(risk budget / ($ risk per MNQ)), max 20 MNQ, costs $2.50 per MNQ round trip (+ stress
test with one more tick per side). Choices made on 2019-2022 only, 2023-2026 and last 12 months reported once.

New measure: time to first payout. "Chain": start on a given day, buy an eval, if it fails buy another the next day,
until the first funded payout. Reports trading days and fees spent until the first payout.
Run:  python round11.py
"""
import itertools
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round7 as R  # noqa: E402
import round8 as R8m  # noqa: E402

P = R.P
OUTD = R.RES / "round11"
OUTD.mkdir(exist_ok=True)
MULT, COST, TICK = 2.0, 2.50, 0.25
MAXQ = 20
FEE = P.FEES["Flex"][25]
T_, M_, DLL = 1250.0, 1000.0, 600.0

# minute index: 0 = 9:00 ET, 30 = 9:30, 419 = 15:59 (closes 16:00)
I930, I1000, I1100, I1130, I1200, I1330, I1500, I1530, IEND = 30, 60, 120, 150, 180, 270, 360, 390, 419
MAXT = 4


# ------------------------------------------------------------------ helpers (numba)

@numba.njit(cache=True)
def exit_trade(O, H, L, C, d, i0, s, e, st, tg, ie, lim):
    """Returns pts, mae, mfe, exit minute (clean wrapper; target exits report mfe = target distance)."""
    mae = 0.0; mfe = 0.0
    if lim:
        adv = (e - L[d, i0]) if s > 0 else (H[d, i0] - e)
        mae = max(mae, adv)
        if (s > 0 and L[d, i0] <= st) or (s < 0 and H[d, i0] >= st):
            return (st - e) * s, mae, mfe, i0
    for i in range(i0 + 1, ie + 1):
        o, h, l = O[d, i], H[d, i], L[d, i]
        adv = (e - l) if s > 0 else (h - e)
        fav = (h - e) if s > 0 else (e - l)
        if adv > mae:
            mae = adv
        if (s > 0 and l <= st) or (s < 0 and h >= st):
            px = min(st, o) if s > 0 else max(st, o)
            return (px - e) * s, mae, mfe, i
        if fav > mfe:
            mfe = fav
        if (s > 0 and h >= tg) or (s < 0 and l <= tg):
            px = max(tg, o) if s > 0 else min(tg, o)
            return (px - e) * s, mae, max(mfe, (px - e) * s), i
    return (C[d, ie] - e) * s, mae, mfe, ie


@numba.njit(cache=True)
def _rec(out, n, d, i0, xi, s, e, risk, pts, mae, mfe):
    out[n, 0] = d; out[n, 1] = i0; out[n, 2] = xi; out[n, 3] = s; out[n, 4] = e
    out[n, 5] = risk; out[n, 6] = pts; out[n, 7] = mae; out[n, 8] = mfe
    return n + 1


# ------------------------------------------------------------------ strategy generators (numba)

@numba.njit(cache=True)
def gen_orb_scalp(O, H, L, C, trend, atr, or_end, ks, tr_, max_tr, last_i, trend_only, exit_i):
    """Re-enterable breakouts of the 9:30-or_end range on 5-min closes. Stop ks x range, target tr_ x stop."""
    nd = C.shape[0]
    out = np.zeros((nd * max_tr, 9)); n = 0
    for d in range(nd):
        if atr[d] != atr[d]:
            continue
        rh = H[d, I930:or_end].max(); rl = L[d, I930:or_end].min(); rng = rh - rl
        if rng < 4 * TICK:
            continue
        risk = ks * rng
        if risk < 4 * TICK:
            continue
        k = 0; free = or_end - 1
        i = or_end + 4
        while i <= last_i and k < max_tr:
            if i > free and (i + 1) % 5 == 0:
                s = 0
                if C[d, i] > rh:
                    s = 1
                elif C[d, i] < rl:
                    s = -1
                if s != 0 and trend_only and s != trend[d]:
                    s = 0
                if s != 0:
                    e = C[d, i]
                    pts, mae, mfe, xi = exit_trade(O, H, L, C, d, i, s, e, e - s * risk, e + s * tr_ * risk, exit_i, False)
                    n = _rec(out, n, d, i, xi, s, e, risk, pts, mae, mfe)
                    k += 1; free = xi
            i += 1
    return out[:n]


@numba.njit(cache=True)
def vwap_arr(H, L, C, V):
    nd, nm = C.shape
    vw = np.full((nd, nm), np.nan)
    for d in range(nd):
        pv = 0.0; vv = 0.0
        for i in range(I930, nm):
            tp = (H[d, i] + L[d, i] + C[d, i]) / 3.0
            pv += tp * V[d, i]; vv += V[d, i]
            vw[d, i] = pv / vv if vv > 0 else tp
    return vw


@numba.njit(cache=True)
def gen_vwap_fade(O, H, L, C, VW, atr, z, s_atr, max_tr, start_i, last_i, confirm, exit_i):
    """5-min close stretched > z x 20d range from VWAP -> fade, target = VWAP at entry, stop s_atr x range."""
    nd = C.shape[0]
    out = np.zeros((nd * max_tr, 9)); n = 0
    for d in range(nd):
        a = atr[d]
        if a != a:
            continue
        k = 0; free = start_i - 1
        for i in range(start_i, last_i + 1):
            if k >= max_tr:
                break
            if i <= free or (i + 1) % 5 != 0:
                continue
            dev = C[d, i] - VW[d, i]
            s = 0
            if dev > z * a:
                s = -1
            elif dev < -z * a:
                s = 1
            if s == 0:
                continue
            if confirm:  # 5-min bar must close against the stretch
                if (C[d, i] - O[d, i - 4]) * s <= 0:
                    continue
            e = C[d, i]; risk = s_atr * a; tg = VW[d, i]
            pts, mae, mfe, xi = exit_trade(O, H, L, C, d, i, s, e, e - s * risk, tg, exit_i, False)
            n = _rec(out, n, d, i, xi, s, e, risk, pts, mae, mfe)
            k += 1; free = xi
    return out[:n]


@numba.njit(cache=True)
def gen_failed_bo(O, H, L, C, atr, tmode, max_tr, last_i, max_risk_atr, exit_i):
    """Close outside the 15-min range, then a 5-min close back inside -> trade the other way.
    Stop a tick beyond the extreme made outside. tmode 0: other range edge, 1: 1R, 2: 2R, 3: range middle."""
    nd = C.shape[0]
    out = np.zeros((nd * max_tr, 9)); n = 0
    for d in range(nd):
        a = atr[d]
        if a != a:
            continue
        rh = H[d, I930:45].max(); rl = L[d, I930:45].min()
        if rh - rl < 4 * TICK:
            continue
        up = False; dn = False; xh = -1e18; xl = 1e18
        k = 0; free = 44
        for i in range(45, last_i + 1):
            xh = max(xh, H[d, i]) if up else xh
            xl = min(xl, L[d, i]) if dn else xl
            if (i + 1) % 5 != 0 or i <= free or k >= max_tr:
                continue
            c = C[d, i]
            if not up and c > rh:
                up = True; xh = H[d, i - 4:i + 1].max()
                continue
            if not dn and c < rl:
                dn = True; xl = L[d, i - 4:i + 1].min()
                continue
            s = 0; st = 0.0
            if up and c < rh:
                s = -1; st = xh + TICK; up = False
            elif dn and c > rl:
                s = 1; st = xl - TICK; dn = False
            if s == 0:
                continue
            e = c; risk = abs(e - st)
            if risk < 4 * TICK or risk > max_risk_atr * a:
                continue
            if tmode == 0:
                tg = rl if s < 0 else rh
            elif tmode == 1:
                tg = e + s * risk
            elif tmode == 2:
                tg = e + s * 2 * risk
            else:
                tg = (rh + rl) / 2
            if (tg - e) * s <= 2 * TICK:
                continue
            pts, mae, mfe, xi = exit_trade(O, H, L, C, d, i, s, e, st, tg, exit_i, False)
            n = _rec(out, n, d, i, xi, s, e, risk, pts, mae, mfe)
            k += 1; free = xi
    return out[:n]


@numba.njit(cache=True)
def gen_level_fade(O, H, L, C, lv_hi, lv_lo, atr, s_atr, tr_, start_i, last_i, exit_i):
    """First touch of levels above (fade short) / below (fade long) that were untouched at start_i. Limit at level."""
    nd = C.shape[0]; nl = lv_hi.shape[1]
    out = np.zeros((nd * 2 * nl, 9)); n = 0
    for d in range(nd):
        a = atr[d]
        if a != a:
            continue
        hi0 = H[d, I930:start_i].max(); lo0 = L[d, I930:start_i].min()
        free = start_i - 1
        used = np.zeros(2 * nl, np.bool_)
        for i in range(start_i, last_i + 1):
            if i <= free:
                continue
            for j in range(nl):
                lv = lv_hi[d, j]
                if not used[j] and lv == lv and lv > hi0 and H[d, i] >= lv + TICK:
                    used[j] = True
                    risk = s_atr * a; e = lv
                    pts, mae, mfe, xi = exit_trade(O, H, L, C, d, i, -1, e, e + risk, e - tr_ * risk, exit_i, True)
                    n = _rec(out, n, d, i, xi, -1, e, risk, pts, mae, mfe); free = xi
                    break
                lv = lv_lo[d, j]
                if not used[nl + j] and lv == lv and lv < lo0 and L[d, i] <= lv - TICK:
                    used[nl + j] = True
                    risk = s_atr * a; e = lv
                    pts, mae, mfe, xi = exit_trade(O, H, L, C, d, i, 1, e, e - risk, e + tr_ * risk, exit_i, True)
                    n = _rec(out, n, d, i, xi, 1, e, risk, pts, mae, mfe); free = xi
                    break
    return out[:n]


@numba.njit(cache=True)
def gen_structure(O, H, L, C, levels, atr, smode, s_atr, tr_, max_tr, w1a, w1b, w2a, w2b, use_swings, exit_i, arm_bars):
    """Video reading (MSNR storyline). 5-min pivots (2 bars each side) from 9:00. levels: (nd, k) session key levels.
    Up structure + 5-min close above a level (previous close at/below) -> buy limit at the level for arm_bars 5-min
    bars. smode 0: stop a tick beyond the last swing low/high (skip if < 0.05 or > 0.35 x range); 1: s_atr x range."""
    nd = C.shape[0]; nk = levels.shape[1]
    out = np.zeros((nd * max_tr, 9)); n = 0
    nb = C.shape[1] // 5
    for d in range(nd):
        a = atr[d]
        if a != a:
            continue
        h5 = np.empty(nb); l5 = np.empty(nb); c5 = np.empty(nb)
        for b in range(nb):
            h5[b] = H[d, 5 * b:5 * b + 5].max(); l5[b] = L[d, 5 * b:5 * b + 5].min(); c5[b] = C[d, 5 * b + 4]
        sh1 = np.nan; sh2 = np.nan; sl1 = np.nan; sl2 = np.nan
        k = 0; arm_s = 0; arm_px = 0.0; arm_until = -1; arm_stop = 0.0
        i = 14  # first 5-min close at 9:15 so pivots can form from 9:00
        free = -1
        while i <= exit_i - 1 and k < max_tr:
            # fill check for an armed limit (minute by minute)
            if arm_s != 0 and i > free:
                if i > arm_until:
                    arm_s = 0
                elif (arm_s > 0 and L[d, i] <= arm_px - TICK) or (arm_s < 0 and H[d, i] >= arm_px + TICK):
                    s = arm_s; e = arm_px; st = arm_stop; risk = abs(e - st)
                    pts, mae, mfe, xi = exit_trade(O, H, L, C, d, i, s, e, st, e + s * tr_ * risk, exit_i, True)
                    n = _rec(out, n, d, i, xi, s, e, risk, pts, mae, mfe)
                    k += 1; free = xi; arm_s = 0
            if (i + 1) % 5 == 0:
                b = (i + 1) // 5 - 1
                # confirm pivot at b-2
                p = b - 2
                if p >= 2:
                    if h5[p] > max(h5[p - 1], h5[p - 2]) and h5[p] >= max(h5[p + 1], h5[p + 2]):
                        sh1 = sh2; sh2 = h5[p]
                    if l5[p] < min(l5[p - 1], l5[p - 2]) and l5[p] <= min(l5[p + 1], l5[p + 2]):
                        sl1 = sl2; sl2 = l5[p]
                st_ = 0
                if sh1 == sh1 and sl1 == sl1:
                    if sh2 > sh1 and sl2 > sl1:
                        st_ = 1
                    elif sh2 < sh1 and sl2 < sl1:
                        st_ = -1
                inwin = (w1a <= i <= w1b) or (w2a <= i <= w2b)
                if st_ != 0 and inwin and i > free and b >= 1:
                    cprev = c5[b - 1]; c = c5[b]
                    best = np.nan
                    for j in range(nk + 2):
                        if j < nk:
                            lv = levels[d, j]
                            if j == nk - 1 and i < I930 + 4:   # 9:30 open known only after 9:30
                                lv = np.nan
                        elif use_swings:
                            lv = sh1 if st_ > 0 else sl1     # the swing high (low) that the move just broke
                        else:
                            lv = np.nan
                        if lv != lv:
                            continue
                        if st_ > 0 and cprev <= lv < c:
                            if best != best or lv > best:
                                best = lv
                        if st_ < 0 and cprev >= lv > c:
                            if best != best or lv < best:
                                best = lv
                    if best == best:
                        if smode == 0:
                            stp = (sl2 - TICK) if st_ > 0 else (sh2 + TICK)
                            r_ = (best - stp) * st_
                            ok = 0.05 * a <= r_ <= 0.35 * a
                        else:
                            stp = best - st_ * s_atr * a; ok = True
                        if ok:
                            arm_s = st_; arm_px = best; arm_stop = stp; arm_until = i + 5 * arm_bars
            i += 1
    return out[:n]


@numba.njit(cache=True)
def gen_a_multi(O, H, L, C, gate, trend, cap, mode, exit_i):
    """A's breakout (first 5-min close outside the 9:30-9:45 range, 9:50-11:00, stop one range capped, target 2x).
    mode 1: A, then after a stop-out one reversal on a later 5-min close beyond the other edge (until 12:00).
    mode 2: A without the trend/candle gate (both sides), then reversal as in 1."""
    nd = C.shape[0]
    out = np.zeros((nd * 2, 9)); n = 0
    for d in range(nd):
        g = gate[d] if mode == 1 else 2
        if g == 0:
            continue
        rh = H[d, I930:45].max(); rl = L[d, I930:45].min(); rng = rh - rl
        if rng <= 0:
            continue
        risk = min(rng, cap[d])
        s = 0; i0 = -1
        for i in range(49, I1100 + 1, 5):
            if C[d, i] > rh:
                s = 1
            elif C[d, i] < rl:
                s = -1
            if s != 0:
                i0 = i; break
        if s == 0 or (g != 2 and s != g):
            continue
        e = C[d, i0]
        pts, mae, mfe, xi = exit_trade(O, H, L, C, d, i0, s, e, e - s * risk, e + s * 2 * risk, exit_i, False)
        n = _rec(out, n, d, i0, xi, s, e, risk, pts, mae, mfe)
        if pts >= 0:
            continue
        for i in range(xi + 1, I1200 + 1):
            if (i + 1) % 5 != 0:
                continue
            if (s > 0 and C[d, i] < rl) or (s < 0 and C[d, i] > rh):
                e2 = C[d, i]; s2 = -s
                pts, mae, mfe, x2 = exit_trade(O, H, L, C, d, i, s2, e2, e2 - s2 * risk, e2 + s2 * 2 * risk, exit_i, False)
                n = _rec(out, n, d, i, x2, s2, e2, risk, pts, mae, mfe)
                break
    return out[:n]


# ------------------------------------------------------------------ trades -> daily account P&L

def daily_from_trades(tr, nd, budget, goal=None, dstop=None, slip=0.0, fixed_q=None, scale=None):
    """Size each trade (contracts = budget / $risk per MNQ, max 20), add up per day in time order.
    goal / dstop: no new trades once the day's closed P&L >= goal / <= -dstop. slip: extra points per side.
    scale: optional per-day multiplier (2019-22 era scaling for A). Returns pnl, worst, best, ntr arrays."""
    pnl = np.zeros(nd); worst = np.zeros(nd); best = np.zeros(nd); ntr = np.zeros(nd, int)
    if len(tr) == 0:
        return pnl, worst, best, ntr
    order = np.lexsort((tr[:, 1], tr[:, 0]))
    tr = tr[order]
    cost = COST + 2 * slip * MULT
    for row in tr:
        d = int(row[0]); risk = row[5]
        if fixed_q is not None:
            q = fixed_q * (scale[d] if scale is not None else 1.0)
        else:
            q = min(MAXQ, np.floor(budget / (risk * MULT + COST)))
            if q < 1:
                continue
        if (goal is not None and pnl[d] >= goal) or (dstop is not None and pnl[d] <= -dstop):
            continue
        if worst[d] <= -DLL:
            continue
        p = (row[6] - 2 * slip) * MULT * q - cost * q
        w = pnl[d] - (row[7] * MULT + cost) * q
        b = pnl[d] + row[8] * MULT * q - cost * q
        worst[d] = min(worst[d], w, pnl[d] + min(p, 0)); best[d] = max(best[d], b, pnl[d] + max(p, 0))
        pnl[d] += p; ntr[d] += 1
        if worst[d] <= -DLL:   # Lucid daily loss limit: flat for the day
            pnl[d] = -DLL; worst[d] = -DLL
    return pnl, worst, best, ntr


# ------------------------------------------------------------------ Lucid Flex 25K with payout timing (numba)

@numba.njit(cache=True)
def _eval(pnl, worst, s, end):
    bal = 0.0; peak = 0.0; bestd = 0.0
    for j in range(s, min(end, s + 250)):
        floor = 100.0 if peak >= M_ + 100 else peak - M_
        if bal + worst[j] <= floor:
            return -1, j
        bal += pnl[j]
        if bal <= floor:
            return -1, j
        peak = max(peak, bal); bestd = max(bestd, pnl[j])
        if bal >= T_ and bestd <= 0.40 * bal:
            return 1, j
    return 0, -1


@numba.njit(cache=True)
def _funded(pnl, worst, s, end):
    """Flex funded: returns (total paid, day of first payout or -1, blown day or -1)."""
    bal = 0.0; peak = 0.0; paid = 0.0; npay = 0; locked = False
    good = 0; cyc = 0.0; first = -1
    for j in range(s, min(end, s + 250)):
        floor = 100.0 if locked else peak - M_
        if bal + worst[j] <= floor:
            return paid, first, j
        bal += pnl[j]
        if bal <= floor:
            return paid, first, j
        peak = max(peak, bal)
        if peak >= M_ + 100:
            locked = True
        cyc += pnl[j]
        if pnl[j] >= 100:
            good += 1
        if good >= 5 and cyc > 0:
            req = min(1000.0, 0.5 * bal)
            if req >= 500:
                paid += 0.9 * req; npay += 1; bal -= req; good = 0; cyc = 0.0
                if first < 0:
                    first = j
                if npay >= 5:
                    break
    return paid, first, -1


@numba.njit(cache=True)
def lucid_stats(pnl, worst, starts, end):
    """Per start: eval result, days to pass, days to first payout (single eval), total paid;
    and the 'chain' (keep buying evals after failures / blown funded) days + fees to first payout."""
    ns = len(starts)
    res = np.zeros((ns, 6))
    for k in range(ns):
        s = starts[k]
        r, j = _eval(pnl, worst, s, end)
        res[k, 0] = r
        res[k, 1] = (j - s + 1) if r == 1 else -1
        paid = 0.0; first = -1
        if r == 1:
            paid, first, bl = _funded(pnl, worst, j + 1, end)
        res[k, 2] = (first - s + 1) if first >= 0 else -1
        res[k, 3] = paid
        # chain
        cur = s; fees = 0; got = -1
        while cur < end - 1 and cur - s < 500:
            fees += 1
            r2, j2 = _eval(pnl, worst, cur, end)
            if r2 == 0:
                break
            if r2 == -1:
                cur = j2 + 1; continue
            p2, f2, b2 = _funded(pnl, worst, j2 + 1, end)
            if f2 >= 0:
                got = f2; break
            if b2 >= 0:
                cur = b2 + 1; continue
            break
        res[k, 4] = (got - s + 1) if got >= 0 else -1
        res[k, 5] = fees
    return res


def lucid(pnl, worst, idx, start, end=None):
    i0 = int(idx.searchsorted(start))
    i1 = len(idx) if end is None else int(idx.searchsorted(end, side="right"))
    starts = np.arange(i0, i1 - 60) if end is None else np.arange(i0, max(i0 + 1, i1 - 60))
    r = lucid_stats(pnl.astype(np.float64), worst.astype(np.float64), starts.astype(np.int64), i1)
    ok = r[:, 0] == 1
    paid1 = r[:, 2] > 0
    ch = r[:, 4] > 0
    return {"pass": round(float(ok.mean()), 3),
            "days_to_pass": float(np.median(r[ok, 1])) if ok.any() else None,
            "got_paid": round(float(paid1.mean()), 3),
            "days_to_payout": float(np.median(r[paid1, 2])) if paid1.any() else None,
            "ev": round(float(r[:, 3].mean() - FEE)),
            "chain_paid_share": round(float(ch.mean()), 3),
            "chain_days": float(np.median(np.where(ch, r[:, 4], 999))),   # 999 = never within the data
            "chain_paid_60d": round(float(((r[:, 4] > 0) & (r[:, 4] <= 60)).mean()), 3),
            "chain_fees": round(float(np.median(r[:, 5]) * FEE))}


# ------------------------------------------------------------------ scoring

def pstats(pnl, ntr, mask, tr_days_mask=None):
    on = mask & (ntr > 0)
    x = pnl[on]
    gw, gl = x[x > 0].sum(), -x[x < 0].sum()
    eq = np.cumsum(pnl[mask]); dd = float((eq - np.maximum.accumulate(eq)).min()) if mask.any() else 0.0
    nday = int(mask.sum())
    return {"trades": int(ntr[mask].sum()), "trades_per_day": round(float(ntr[mask].sum()) / max(nday, 1), 2),
            "day_win_rate": round(float((x > 0).mean()), 3) if on.any() else 0.0, "pf": round(float(gw / gl), 3) if gl > 0 else 0.0,
            "net": round(float(x.sum())), "max_dd": round(dd), "days_100": round(float((pnl[mask] >= 100).sum()) / max(nday, 1), 3)}


def trade_win(tr, mask_days):
    if len(tr) == 0:
        return 0.0
    sel = mask_days[tr[:, 0].astype(int)]
    p = tr[sel, 6] * MULT - COST
    return round(float((p > 0).mean()), 3) if sel.any() else 0.0


def score(m, M, tr, budget, start12, goal=None, dstop=None, slip=0.0, disc_only=False):
    nd = m["nd"]; idx = m["idx"]
    pnl, worst, best, ntr = daily_from_trades(tr, nd, budget, goal, dstop, slip)
    row = {}
    for per in (("disc",) if disc_only else ("disc", "test", "last12")):
        row.update({f"{per}_{k}": v for k, v in pstats(pnl, ntr, M[per]).items()})
        row[f"{per}_trade_win"] = trade_win(tr, M[per])
    L = lucid(pnl, worst, idx, pd.Timestamp("2019-01-01"), R.DISC_END)
    row.update({f"disc_{k}": v for k, v in L.items()})
    if not disc_only:
        for per, st in (("test", R.T0), ("last12", start12)):
            L = lucid(pnl, worst, idx, st)
            row.update({f"{per}_{k}": v for k, v in L.items()})
    return row


# ------------------------------------------------------------------ inputs

def tdo_open(m):
    """True day open = first trade at/after 00:00 ET on the session date."""
    df = pd.read_parquet(R.DATA / "NQ_1m_full.parquet")
    df.index = df.index.tz_convert("America/New_York")
    t = df.index.hour * 60 + df.index.minute
    x = df[(t >= 0) & (t < 9 * 60)]
    g = x.groupby(x.index.normalize().tz_localize(None))["Open"].first()
    return g.reindex(m["idx"]).to_numpy()


def a_baseline(m, M, start12):
    """A and A7 the way rounds 7-10 measure them: 2019-22 scaled so the cap is $300; 2023+ at 1 MNQ."""
    B_rel, cap_rel = R8m.bases(m, True); B_usd, _ = R8m.bases(m, False)
    rows = {}
    k = (R.CAP_USD / m["mult"]) / cap_rel
    for name in ("A", "A7"):
        tr, tu = B_rel[name], B_usd[name]
        row = {}
        for t, per_list, scale in ((tr, ("disc",), k), (tu, ("test", "last12"), np.ones(m["nd"]))):
            on = t["side"] != 0
            pnl = np.where(on, (t["pts"] * MULT - COST) * scale, 0.0)
            worst = np.where(on, np.minimum(-(t["mae"] * MULT + COST) * scale, np.minimum(pnl, 0)), 0.0)
            hit = worst <= -DLL; pnl = np.where(hit, -DLL, pnl); worst = np.maximum(worst, -DLL)
            ntr = on.astype(int)
            for per in per_list:
                row.update({f"{per}_{kk}": v for kk, v in pstats(pnl, ntr, M[per]).items()})
                p = (t["pts"][on & M[per]] * MULT - COST)
                row[f"{per}_trade_win"] = round(float((p > 0).mean()), 3)
            if "disc" in per_list:
                L = lucid(pnl, worst, m["idx"], pd.Timestamp("2019-01-01"), R.DISC_END)
                row.update({f"disc_{kk}": v for kk, v in L.items()})
            else:
                for per, st in (("test", R.T0), ("last12", start12)):
                    L = lucid(pnl, worst, m["idx"], st)
                    row.update({f"{per}_{kk}": v for kk, v in L.items()})
        rows[name] = {"key": name, "family": "baseline", "params": "as now (1 MNQ, $300 cap)", **row}
    return rows


# ------------------------------------------------------------------ main

def grids(m, D, VW, lv_hi, lv_lo, levels, atr):
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    trend = m["D"]["trend"].astype(np.int64)
    fam = {}
    # video
    g = []
    for smode, s_atr, tr_, win, swings, arm in itertools.product((0, 1), (0.1, 0.15), (1.0, 2.0, 3.0), ("am", "am+pm"), (True, False), (6, 12)):
        if smode == 0 and s_atr != 0.1:
            continue
        w2a, w2b = (I1330, I1500) if win == "am+pm" else (-1, -1)
        tr = gen_structure(O, H, L, C, levels, atr, smode, s_atr, tr_, 2, I930, I1130, w2a, w2b, swings, IEND, arm)
        g.append((f"stop {'last swing' if smode == 0 else f'{s_atr}x range'} | target {tr_:g}R | {win} | swing levels {'on' if swings else 'off'} | limit lasts {arm * 5} min", tr))
    fam["video: structure + key-level retest"] = g
    # ORB scalp
    g = []
    for or_end, ks, tr_, mx, last, tonly in itertools.product((35, 45), (0.5, 1.0), (0.5, 1.0, 2.0), (1, 3), (I1100, I1200), (True, False)):
        tr = gen_orb_scalp(O, H, L, C, trend, atr, or_end, ks, tr_, mx, last, tonly, IEND)
        g.append((f"range 9:30-{'9:35' if or_end == 35 else '9:45'} | stop {ks:g}x range | target {tr_:g}R | max {mx}/day | until {'11:00' if last == I1100 else '12:00'} | {'trend side only' if tonly else 'both sides'}", tr))
    fam["scalp: ORB re-entry"] = g
    # VWAP fade
    g = []
    for z, s_atr, mx, conf, st in itertools.product((0.15, 0.25, 0.35), (0.08, 0.15, 0.25), (1, 3), (False, True), (I1000, I1130)):
        tr = gen_vwap_fade(O, H, L, C, VW, atr, z, s_atr, mx, st, I1500, conf, IEND)
        g.append((f"stretch {z}x range | stop {s_atr}x range | max {mx}/day | {'reversal bar' if conf else 'no confirm'} | from {'10:00' if st == I1000 else '11:30'}", tr))
    fam["mean reversion: VWAP stretch fade"] = g
    # failed breakout
    g = []
    for tm, mx, last, mr in itertools.product((0, 1, 2, 3), (1, 2), (I1200, I1500), (0.2, 0.35)):
        tr = gen_failed_bo(O, H, L, C, atr, tm, mx, last, mr, IEND)
        g.append((f"target {['other edge', '1R', '2R', 'range middle'][tm]} | max {mx}/day | until {'12:00' if last == I1200 else '15:00'} | max stop {mr}x range", tr))
    fam["mean reversion: failed ORB breakout"] = g
    # level fade
    g = []
    for s_atr, tr_, st in itertools.product((0.05, 0.1, 0.15), (1.0, 2.0), (45, I1000)):
        tr = gen_level_fade(O, H, L, C, lv_hi, lv_lo, atr, s_atr, tr_, st, I1500, IEND)
        g.append((f"stop {s_atr}x range | target {tr_:g}R | levels untouched by {'9:45' if st == 45 else '10:00'}", tr))
    fam["mean reversion: prior-day/overnight level fade"] = g
    return fam


def main():
    m = R.load("MNQ"); M = R.masks(m); D = m["D"]; idx = m["idx"]; nd = m["nd"]
    start12 = idx.max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    atr = np.asarray(m["atr"], dtype=np.float64)
    O, H, L, C, V = D["O"], D["H"], D["L"], D["C"], D["V"]
    VW = vwap_arr(H, L, C, V)
    tdo = tdo_open(m)
    lv_hi = np.c_[D["pd_hi"], D["on_hi"]].astype(np.float64); lv_lo = np.c_[D["pd_lo"], D["on_lo"]].astype(np.float64)
    levels = np.c_[D["pd_hi"], D["pd_lo"], D["on_hi"], D["on_lo"], tdo, O[:, I930]].astype(np.float64)

    base = a_baseline(m, M, start12)
    print("baseline", {k: {kk: v[kk] for kk in ("disc_pf", "disc_ev", "test_pf", "test_ev", "test_chain_days", "last12_chain_days")} for k, v in base.items()}, flush=True)

    fam = grids(m, D, VW, lv_hi, lv_lo, levels, atr)
    # A with more trades (same cap logic as A: relative cap in 2019-22 handled through budget sizing, $300 cap 2023+)
    cap_usd = np.full(nd, R.CAP_USD / MULT)
    fam["more trades: A + reversal / both sides"] = [
        ("A, then one reversal after a stop-out", gen_a_multi(O, H, L, C, m["gate"], D["trend"].astype(np.int64), cap_usd, 1, IEND)),
        ("A on both sides (no trend gate), then one reversal", gen_a_multi(O, H, L, C, m["gate"], D["trend"].astype(np.int64), cap_usd, 2, IEND)),
    ]
    rows = []
    for fname, g in fam.items():
        for pname, tr in g:
            for budget in (150, 300):
                for goal in (None, 200):
                    r = score(m, M, tr, budget, start12, goal=goal, dstop=400, disc_only=True)
                    rows.append({"family": fname, "params": pname, "budget": budget, "goal": goal, **r, "_tr": tr})
        print(fname, len(g), flush=True)
    df = pd.DataFrame(rows)
    # pre-declared pick per family on 2019-2022: PF >= 1.10 and positive EV, then fastest chain to first payout,
    # then higher EV. A/A7 2019-22 reference shown next to it.
    picks = []
    for fname in fam:
        x = df[(df.family == fname) & (df.disc_pf >= 1.10) & (df.disc_ev > 0) & (df.disc_trades >= 100)]
        if x.empty:
            x = df[df.family == fname]
            why = "no config passed PF>=1.10 & EV>0 in 2019-22; best EV shown"
            x = x.sort_values(["disc_ev"], ascending=False)
        else:
            why = "2019-22 pick"
            x = x.sort_values(["disc_chain_days", "disc_ev"], ascending=[True, False])
        p = x.iloc[0]
        r = score(m, M, p["_tr"], p.budget, start12, goal=p.goal, dstop=400)
        rs = score(m, M, p["_tr"], p.budget, start12, goal=p.goal, dstop=400, slip=TICK)
        picks.append({"key": fname, "family": fname, "params": p.params, "budget": int(p.budget), "goal": p.goal, "why": why, **r,
                      "slip_test_net": rs["test_net"], "slip_test_ev": rs["test_ev"], "slip_last12_net": rs["last12_net"]})
        print("PICK", fname, p.params, p.budget, p.goal, {k: r[k] for k in ("disc_pf", "disc_ev", "disc_chain_days", "test_trades", "test_trade_win", "test_pf", "test_net", "test_pass", "test_ev", "test_chain_days", "last12_net", "last12_ev", "last12_chain_days")}, flush=True)
    # best-in-hindsight (2023-26) per family, for information only
    hind = []
    for fname in fam:
        x = df[df.family == fname].copy()
        top = x.sort_values("disc_ev", ascending=False).head(12)
        best = None
        for _, p in top.iterrows():
            r = score(m, M, p["_tr"], p.budget, start12, goal=p.goal, dstop=400)
            if best is None or r["test_ev"] > best[1]["test_ev"]:
                best = (p, r)
        hind.append({"family": fname, "params": best[0].params, "budget": int(best[0].budget), "goal": best[0].goal,
                     **{k: best[1][k] for k in best[1] if k.startswith(("test_", "last12_"))}})
    out = df.drop(columns=["_tr"])
    out.to_csv(OUTD / "grid.csv", index=False)
    allrows = list(base.values()) + picks
    pd.DataFrame(allrows).to_csv(OUTD / "picks.csv", index=False)
    json.dump({"baseline": base, "picks": picks, "top10_2019_22_by_family_info": hind},
              open(OUTD / "round11.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else (None if o != o else str(o)))
    cols = ["key", "params", "budget", "goal", "disc_pf", "disc_ev", "disc_chain_days", "test_trades_per_day", "test_trade_win", "test_pf", "test_net", "test_max_dd",
            "test_days_100", "test_pass", "test_days_to_pass", "test_days_to_payout", "test_got_paid", "test_ev", "test_chain_days", "test_chain_paid_60d", "test_chain_fees",
            "last12_trade_win", "last12_net", "last12_pass", "last12_ev", "last12_chain_days", "last12_chain_paid_60d"]
    with pd.option_context("display.width", 400, "display.max_columns", 40, "display.max_colwidth", 60):
        print(pd.DataFrame(allrows).reindex(columns=cols).to_string(index=False))
        print(pd.DataFrame(hind).to_string(index=False))


def reversal_check():
    """A7 vs A7 + one reversal after a stop-out, both at 1 MNQ (2019-22 scaled to the $300 cap like rounds 7-10)."""
    m = R.load("MNQ"); M = R.masks(m); D = m["D"]; nd = m["nd"]; idx = m["idx"]
    s12 = idx.max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    rows = []
    for rel in (True, False):
        cap = R.cap_points(m, rel).astype(float)
        tr = gen_a_multi(O, H, L, C, m["gate"], D["trend"].astype(np.int64), cap, 1, IEND)
        first = np.r_[True, tr[1:, 0] != tr[:-1, 0]]
        scale = (R.CAP_USD / MULT) / cap if rel else np.ones(nd)
        for name, t in (("A7 (this engine)", tr[first]), ("A7 + reversal after a stop-out", tr), ("reversal trades only", tr[~first])):
            pnl, worst, best, ntr = daily_from_trades(t, nd, 0, fixed_q=1, scale=scale)
            for per in (("disc",) if rel else ("test", "last12")):
                st = pstats(pnl, ntr, M[per])
                lc = lucid(pnl, worst, idx, pd.Timestamp("2019-01-01") if per == "disc" else (R.T0 if per == "test" else s12), R.DISC_END if per == "disc" else None)
                rows.append({"rule": name, "period": per, **st, **lc})
    pd.DataFrame(rows).to_csv(OUTD / "a7_reversal.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
    reversal_check()
