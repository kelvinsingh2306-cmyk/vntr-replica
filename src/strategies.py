"""Strategy zoo for NQ on 1-minute bars (2019-2026): popular intraday setups written as
exact, testable rules, run through one shared exit engine.

Families
  orb_9      2-hour range from 9:00 ET, hourly-close entry (the current dashboard rule)
  orb_930    classic opening range breakout from the 9:30 cash open (5/15/30-minute range)
  silver     ICT "Silver Bullet": a fair value gap (FVG) that forms 10:00-11:00 ET after a
             liquidity sweep; limit entry back into the gap, stop beyond the gap, R target
  sweep      ICT liquidity sweep / "Judas swing": price runs the overnight (or prior-day)
             high/low after 9:30, then a 5-minute bar closes back inside; fade it
  fvg_trend  first FVG in the 9:30-11:00 killzone in the direction of the 20-day trend
  vwap_rev   fade a stretch of k standard deviations from session VWAP, target VWAP
  gap_fade   fade a moderate overnight gap at the 9:30 open, target the prior close

Every rule only uses information available at the moment of entry. Fills: market entries
at a bar close; limit entries only if price trades through the limit by a tick; if a stop
and a target fall in the same minute, the stop counts. Costs: $1.50 commission + 1 tick
slippage each side per micro.
"""
import numba
import numpy as np
import pandas as pd

TICK = 0.25


# ------------------------------------------------------------------ exit engine

@numba.njit(cache=True)
def exits(O, H, L, C, ent_i, side, entry, stop, tgt, exit_i, limit_fill):
    """Simulate each day's single trade. Returns points P&L (per contract), max adverse
    excursion in points, exit minute. side 0 = no trade. limit_fill: the entry bar may also
    hit the stop (checked), but not the target."""
    nd = C.shape[0]
    pts = np.zeros(nd); mae = np.zeros(nd); xi = np.full(nd, -1)
    for d in range(nd):
        s = side[d]
        if s == 0:
            continue
        e = entry[d]; st = stop[d]; tg = tgt[d]; i0 = ent_i[d]; ie = exit_i[d]
        done = False
        if limit_fill[d]:
            adv = (e - L[d, i0]) if s > 0 else (H[d, i0] - e)
            mae[d] = max(mae[d], adv)
            if (s > 0 and L[d, i0] <= st) or (s < 0 and H[d, i0] >= st):
                pts[d] = (st - e) * s; xi[d] = i0; done = True
        if done:
            continue
        for i in range(i0 + 1, ie + 1):
            o, h, l, c = O[d, i], H[d, i], L[d, i], C[d, i]
            adv = (e - l) if s > 0 else (h - e)
            if adv > mae[d]:
                mae[d] = adv
            if (s > 0 and l <= st) or (s < 0 and h >= st):
                px = min(st, o) if s > 0 else max(st, o)
                pts[d] = (px - e) * s; xi[d] = i; done = True; break
            if (s > 0 and h >= tg) or (s < 0 and l <= tg):
                px = max(tg, o) if s > 0 else min(tg, o)
                pts[d] = (px - e) * s; xi[d] = i; done = True; break
        if not done:
            pts[d] = (C[d, ie] - e) * s; xi[d] = ie
    return pts, mae, xi


def empty(nd):
    return dict(ent_i=np.zeros(nd, np.int64), side=np.zeros(nd, np.int64), entry=np.zeros(nd),
                stop=np.zeros(nd), tgt=np.zeros(nd), exit_i=np.full(nd, 419, np.int64),
                limit_fill=np.zeros(nd, np.bool_))


# ------------------------------------------------------------------ helpers

def to5(O, H, L, C):
    nd = C.shape[0]
    o = O.reshape(nd, 84, 5)[:, :, 0]; c = C.reshape(nd, 84, 5)[:, :, -1]
    h = H.reshape(nd, 84, 5).max(2); l = L.reshape(nd, 84, 5).min(2)
    return o, h, l, c


# minute index helper: minutes after 9:00 ET
def m(hh, mm=0):
    return (hh - 9) * 60 + mm


# ------------------------------------------------------------------ entry generators

@numba.njit(cache=True)
def _orb(H, L, C, or_s, or_e, step, last, stop_mode, tp_r, trend, use_trend):
    nd, nm = C.shape
    ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64); e = np.zeros(nd); st = np.zeros(nd); tg = np.zeros(nd)
    for d in range(nd):
        rh = H[d, or_s:or_e].max(); rl = L[d, or_s:or_e].min(); rng = rh - rl
        if rng <= 0:
            continue
        for i in range(or_e - 1 + step, min(last, nm - 2) + 1, step):
            s = 0
            if C[d, i] > rh:
                s = 1
            elif C[d, i] < rl:
                s = -1
            if s == 0:
                continue
            if use_trend and s * trend[d] <= 0:
                break
            px = C[d, i]
            risk = rng * stop_mode if stop_mode > 0 else max(abs(px - (rl if s > 0 else rh)), 4 * 0.25)
            ent[d] = i; side[d] = s; e[d] = px; st[d] = px - s * risk; tg[d] = px + s * tp_r * risk
            break
    return ent, side, e, st, tg


def gen_orb(D, or_start, or_len, step, last, stop_mode, tp_r, use_trend=False, exit_at=419):
    t = empty(D["nd"])
    a = _orb(D["H"], D["L"], D["C"], or_start, or_start + or_len, step, last, stop_mode, tp_r, D["trend"], use_trend)
    t["ent_i"], t["side"], t["entry"], t["stop"], t["tgt"] = a
    t["exit_i"][:] = exit_at
    return t


@numba.njit(cache=True)
def _silver(h5, l5, c5, H, L, ref_hi, ref_lo, w0, w1, need_sweep, tp_r, min_gap, trend, use_trend, fill_until):
    """5-minute FVGs completed in bars [w0, w1). Bullish FVG at bar j: l5[j] > h5[j-2].
    need_sweep: 0 none, 1 price swept below ref_lo (bullish) / above ref_hi (bearish)
    earlier in the session (from 9:30)."""
    nd = c5.shape[0]
    ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64); e = np.zeros(nd); st = np.zeros(nd); tg = np.zeros(nd)
    for d in range(nd):
        for j in range(w0, w1):
            lo_so_far = l5[d, 6:j + 1].min(); hi_so_far = h5[d, 6:j + 1].max()
            s = 0
            if l5[d, j] - h5[d, j - 2] >= min_gap:
                if need_sweep == 0 or lo_so_far < ref_lo[d]:
                    s = 1
            elif l5[d, j - 2] - h5[d, j] >= min_gap:
                if need_sweep == 0 or hi_so_far > ref_hi[d]:
                    s = -1
            if s == 0:
                continue
            if use_trend and s * trend[d] <= 0:
                continue
            if s > 0:
                lim = h5[d, j - 2]; stp = min(l5[d, j - 2], l5[d, j - 1]) - 0.25
            else:
                lim = l5[d, j - 2]; stp = max(h5[d, j - 2], h5[d, j - 1]) + 0.25
            risk = abs(lim - stp)
            if risk < 2.0:
                continue
            # wait for a retrace that trades through the limit by a tick (1-minute bars)
            for i in range(5 * (j + 1), fill_until):
                if (s > 0 and L[d, i] <= lim - 0.25) or (s < 0 and H[d, i] >= lim + 0.25):
                    ent[d] = i; side[d] = s; e[d] = lim; st[d] = stp; tg[d] = lim + s * tp_r * risk
                    break
                # invalidated if it runs to the target first without filling
                if (s > 0 and H[d, i] >= lim + tp_r * risk) or (s < 0 and L[d, i] <= lim - tp_r * risk):
                    break
            break  # first qualifying FVG only
    return ent, side, e, st, tg


def gen_silver(D, ref="overnight", need_sweep=1, tp_r=2.0, min_gap=1.0, window=(10, 11), use_trend=False, exit_at=None):
    t = empty(D["nd"])
    hi, lo = (D["on_hi"], D["on_lo"]) if ref == "overnight" else (D["pd_hi"], D["pd_lo"]) if ref == "prior_day" else (D["or15_hi"], D["or15_lo"])
    w0 = max(8, int((window[0] - 9) * 12)); w1 = int((window[1] - 9) * 12)
    fill_until = int((window[1] - 9) * 60) + 30
    a = _silver(D["h5"], D["l5"], D["c5"], D["H"], D["L"], hi, lo, w0, w1, need_sweep, tp_r, min_gap, D["trend"], use_trend, fill_until)
    t["ent_i"], t["side"], t["entry"], t["stop"], t["tgt"] = a
    t["limit_fill"][:] = True
    t["exit_i"][:] = exit_at if exit_at else m(12)
    return t


@numba.njit(cache=True)
def _sweep(h5, l5, c5, ref_hi, ref_lo, w0, w1, tp_r, min_risk, trend, use_trend, tgt_mid):
    nd = c5.shape[0]
    ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64); e = np.zeros(nd); st = np.zeros(nd); tg = np.zeros(nd)
    for d in range(nd):
        if np.isnan(ref_hi[d]):
            continue
        swept_hi = False; swept_lo = False; ext_hi = -1e18; ext_lo = 1e18
        for j in range(6, w1):
            if h5[d, j] > ref_hi[d]:
                swept_hi = True; ext_hi = max(ext_hi, h5[d, j])
            if l5[d, j] < ref_lo[d]:
                swept_lo = True; ext_lo = min(ext_lo, l5[d, j])
            if j < w0:
                continue
            s = 0
            if swept_hi and c5[d, j] < ref_hi[d]:
                s = -1
            elif swept_lo and c5[d, j] > ref_lo[d]:
                s = 1
            if s == 0:
                continue
            if use_trend and s * trend[d] <= 0:
                break
            px = c5[d, j]
            stp = (ext_hi + 0.25) if s < 0 else (ext_lo - 0.25)
            risk = max(abs(px - stp), min_risk)
            stp = px - s * risk
            if tgt_mid:
                tgt = (ref_hi[d] + ref_lo[d]) / 2
                if (tgt - px) * s < risk:
                    tgt = px + s * risk
            else:
                tgt = px + s * tp_r * risk
            ent[d] = 5 * j + 4; side[d] = s; e[d] = px; st[d] = stp; tg[d] = tgt
            break
    return ent, side, e, st, tg


def gen_sweep(D, ref="overnight", window=(9.5, 11), tp_r=2.0, min_risk_atr=0.05, use_trend=False, tgt_mid=False, exit_at=None):
    t = empty(D["nd"])
    hi, lo = (D["on_hi"], D["on_lo"]) if ref == "overnight" else (D["pd_hi"], D["pd_lo"])
    w0 = int((window[0] - 9) * 12) + 1; w1 = int((window[1] - 9) * 12)
    min_risk = np.nan_to_num(D["atr"] * min_risk_atr, nan=10.0)
    a = _sweep(D["h5"], D["l5"], D["c5"], hi, lo, w0, w1, tp_r, 0.0, D["trend"], use_trend, tgt_mid)
    ent, side, e, st, tg = a
    # enforce a minimum stop distance (in ATR) so tiny sweeps don't give absurd sizes
    r = np.abs(e - st); need = (side != 0) & (r < min_risk)
    st = np.where(need, e - side * min_risk, st)
    if not tgt_mid:
        tg = np.where(need, e + side * tp_r * min_risk, tg)
    t["ent_i"], t["side"], t["entry"], t["stop"], t["tgt"] = ent, side, e, st, tg
    t["exit_i"][:] = exit_at if exit_at else m(15, 55)
    return t


@numba.njit(cache=True)
def _vwap(H, L, C, V, start, last, k, stop_k, min_sd):
    nd, nm = C.shape
    ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64); e = np.zeros(nd); st = np.zeros(nd); tg = np.zeros(nd)
    for d in range(nd):
        pv = 0.0; vv = 0.0; n = 0; s1 = 0.0; s2 = 0.0
        for i in range(30, nm - 5):
            tp = (H[d, i] + L[d, i] + C[d, i]) / 3; v = max(V[d, i], 1.0)
            pv += tp * v; vv += v
            vw = pv / vv
            dev = C[d, i] - vw
            n += 1; s1 += dev; s2 += dev * dev
            if i < start or i > last or n < 30:
                continue
            sd = np.sqrt(max(s2 / n - (s1 / n) ** 2, 0.0))
            if sd < min_sd:
                continue
            s = 0
            if dev > k * sd:
                s = -1
            elif dev < -k * sd:
                s = 1
            if s == 0:
                continue
            px = C[d, i]
            ent[d] = i; side[d] = s; e[d] = px; st[d] = px - s * stop_k * sd; tg[d] = vw
            break
    return ent, side, e, st, tg


def gen_vwap(D, start=m(10, 30), last=m(15), k=2.0, stop_k=1.0, use_trend=False):
    t = empty(D["nd"])
    a = _vwap(D["H"], D["L"], D["C"], D["V"], start, last, k, stop_k, 2.0)
    ent, side, e, st, tg = a
    if use_trend:  # fade only against an extension that goes against the trend (buy dips in uptrends)
        bad = side * D["trend"] <= 0
        side = np.where(bad, 0, side)
    t["ent_i"], t["side"], t["entry"], t["stop"], t["tgt"] = ent, side, e, st, tg
    t["exit_i"][:] = m(15, 55)
    return t


def gen_gap(D, gmin=0.2, gmax=0.8, stop_frac=1.0, exit_at=m(12), use_trend=False):
    t = empty(D["nd"])
    o = D["O"][:, 30]; pc = D["prev_close"]; atr = D["atr"]
    gap = o - pc
    g = np.abs(gap) / atr
    ok = (g >= gmin) & (g <= gmax) & np.isfinite(g)
    side = np.where(ok, -np.sign(gap), 0).astype(np.int64)
    if use_trend:
        side = np.where(side * D["trend"] > 0, side, 0)
    # enter at the close of the 9:30 minute (no peeking at the open tick)
    e = D["C"][:, 30]
    risk = np.abs(gap) * stop_frac
    t["ent_i"][:] = 30; t["side"] = side; t["entry"] = e
    t["stop"] = e - side * risk; t["tgt"] = pc
    bad = (t["tgt"] - e) * side <= 0  # already filled
    t["side"] = np.where(bad, 0, side)
    t["exit_i"][:] = exit_at
    return t


# ------------------------------------------------------------------ documented strategies from research papers

def gen_orb5_paper(D, tp_r=10.0, use_trend=False):
    """Zarattini & Aziz (2023) 5-minute ORB: direction of the first 5-minute candle (9:30-9:35),
    enter at the next candle's open, stop at the other end of the first candle, target tp_r x risk
    or the close."""
    t = empty(D["nd"])
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    o1, c1 = O[:, 30], C[:, 34]
    h1, l1 = H[:, 30:35].max(1), L[:, 30:35].min(1)
    side = np.sign(c1 - o1).astype(np.int64)
    if use_trend:
        side = np.where(side * D["trend"] > 0, side, 0)
    e = O[:, 35]
    st = np.where(side > 0, l1 - TICK, h1 + TICK)
    risk = np.abs(e - st)
    side = np.where(risk >= 2.0, side, 0)
    t["ent_i"][:] = 34; t["side"] = side; t["entry"] = e; t["stop"] = st; t["tgt"] = e + side * tp_r * risk
    t["exit_i"][:] = 419
    return t


def gen_intraday_mom(D, min_move_atr=0.0, stop_atr=0.5, use_trend=False):
    """Gao, Han, Li & Zhou (JFE 2018) market intraday momentum: the return from yesterday's close
    to 10:00 ET predicts the last half hour. Enter at 15:30 in that direction, exit at 16:00."""
    t = empty(D["nd"])
    r = D["C"][:, 59] - D["prev_close"]
    atr = D["atr"]
    side = np.where(np.abs(r) >= min_move_atr * atr, np.sign(r), 0)
    side = np.nan_to_num(side).astype(np.int64)
    if use_trend:
        side = np.where(side * D["trend"] > 0, side, 0)
    e = D["C"][:, 389]
    risk = np.nan_to_num(stop_atr * atr, nan=50.0)
    t["ent_i"][:] = 389; t["side"] = side; t["entry"] = e; t["stop"] = e - side * risk; t["tgt"] = e + side * 100 * risk
    t["exit_i"][:] = 419
    return t


@numba.njit(cache=True)
def _noise(O, H, L, C, V, prev_close, sig, vm, step, trend, use_trend):
    """Zarattini, Aziz & Barbon (2024) 'noise area' intraday momentum. Checks at every `step`
    minutes from 10:00: above the upper band -> long, below the lower band -> short; a long exits
    when price is back below max(upper band, VWAP) (mirror for shorts). Flat at 16:00.
    Returns points per contract, max adverse excursion in points, number of round trips."""
    nd, nm = C.shape
    pts = np.zeros(nd); mae = np.zeros(nd); ntr = np.zeros(nd, np.int64); risk = np.zeros(nd)
    for d in range(nd):
        if np.isnan(prev_close[d]) or np.isnan(sig[d, 0]):
            continue
        o = O[d, 30]
        up_ref = max(o, prev_close[d]); lo_ref = min(o, prev_close[d])
        pv = 0.0; vv = 0.0
        pos = 0; e = 0.0; real = 0.0; worst = 0.0
        risk[d] = sig[d, 30] * vm * o
        for i in range(30, nm):
            tp = (H[d, i] + L[d, i] + C[d, i]) / 3; v = max(V[d, i], 1.0)
            pv += tp * v; vv += v
            vw = pv / vv
            if pos != 0:
                adv = (e - L[d, i]) * pos if pos > 0 else (H[d, i] - e)
                if real - adv < worst:
                    worst = real - adv
            if i < 59 or (i + 1 - 30) % step != 0 or i >= nm - 1:
                continue
            s_ = sig[d, i - 30] * vm
            ub = up_ref * (1 + s_); lb = lo_ref * (1 - s_)
            c = C[d, i]
            # exits
            if pos > 0 and c < max(ub, vw):
                real += (c - e); pos = 0
            elif pos < 0 and c > min(lb, vw):
                real += (e - c); pos = 0
            # entries / reversals
            want = 0
            if c > ub:
                want = 1
            elif c < lb:
                want = -1
            if use_trend and want * trend[d] <= 0:
                want = 0
            if want != 0 and want != pos:
                if pos != 0:
                    real += (c - e) * pos
                pos = want; e = c; ntr[d] += 1
        if pos != 0:
            real += (C[d, nm - 1] - e) * pos
        pts[d] = real; mae[d] = -worst
    return pts, mae, ntr, risk


def noise_sigma(D, lookback=14):
    """sigma[d, k] = mean over the previous `lookback` days of |close at minute 30+k / 9:30 open - 1|."""
    O, C = D["O"], D["C"]
    mv = np.abs(C[:, 30:] / O[:, 30:31] - 1)
    s = pd.DataFrame(mv).rolling(lookback).mean().shift(1).to_numpy()
    return s


def run_noise(D, vm=1.0, step=30, use_trend=False, lookback=14):
    sig = noise_sigma(D, lookback)
    return _noise(D["O"], D["H"], D["L"], D["C"], D["V"], D["prev_close"], sig, vm, step, D["trend"], use_trend)
