"""Round 16: do small edges spread over 19 futures markets beat one Nasdaq rule on a prop account?

Written down before any result was seen (Dec 27 2026)
  Prop firms want flat by the close, so every trade lives inside one futures day (18:00 to 16:00 New York) and is closed at 16:00.
  Data    : hourly bars, 2010-06 to 2026-12. Days on which the front contract rolls are not traded.
  Unit    : one trade risks the same share of each market's own 20-day average daily range ("range units"), so every market counts equally.
  Costs   : commission plus slippage on the contract a small account would use, as a share of that market's current range, in every year.
  Fills   : entries at the close of an hourly bar. If a bar touches the stop and the target, the stop counts.
  Families: session trend (hold the slow trend from 18:00 or later to 16:00), breakout of the first hours or of the night, momentum and
            reversal of the move since yesterday's close, dip buying flattened daily, currency local hours (Breedon and Ranaldo).
  Picking : 2010-18 only. Finalists = best t-value per family over all markets, plus the best setting for each group of markets.
  Exam    : 2019-26, once per finalist. Pass = average above zero with one-sided p < 0.05 / number of finalists.
  Correction after the first run: currencies were first charged at micro size, where costs eat 5-12% of the daily range. Now they use the full
            contract (range $300-800 a day, one tick of slippage per round trip), which a 50K account can hold. Every other choice is unchanged.
            The same grid is also run with no costs at all, to tell "no edge" from "edge smaller than costs".
  Data fix : currency bars before Nov 20, 2015 carry bad highs and lows, so currencies are picked on 2016-18 only. The "last hour" of the grains is
            13:00 to their 14:20 close (they do not trade at 15:00).
  NQ, ES, RTY and gold were partly seen in earlier rounds; the other 15 markets never were.
Run: python round16.py [nocost]"""
import itertools
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from scipy.stats import norm

from round16_data import HOURLY, MARKETS

OUT = Path(__file__).resolve().parent.parent / "results" / "round16"
# contract traded, dollars per price unit, round-trip cost in dollars (commission + slippage), first active hour as bar number (0 = 18:00)
SPEC = {"ES": ("MES", 5, 4.0, 15), "NQ": ("MNQ", 2, 2.5, 15), "YM": ("MYM", .5, 2.5, 15), "RTY": ("M2K", 5, 2.5, 15), "GC": ("MGC", 10, 3.5, 14), "SI": ("SIL", 1000, 11.5, 14),
        "HG": ("MHG", 2500, 4.0, 14), "CL": ("MCL", 100, 3.5, 15), "NG": ("MNG", 1000, 3.5, 15), "6E": ("6E", 125000, 10.25, 9), "6J": ("6J", 1.25e7, 10.25, 9), "6B": ("6B", 62500, 10.25, 9),
        "6A": ("6A", 100000, 9.0, 9), "6C": ("6C", 100000, 9.0, 9), "ZN": ("ZN", 1000, 19.6, 14), "ZB": ("ZB", 1000, 35.0, 14), "ZC": ("ZC", 50, 16.5, 15), "ZS": ("ZS", 50, 16.5, 15), "ZW": ("ZW", 50, 16.5, 15)}
GROUPS = {"all": MARKETS, "indexes": ["ES", "NQ", "YM", "RTY"], "metals": ["GC", "SI", "HG"], "energy": ["CL", "NG"], "currencies": ["6E", "6J", "6B", "6A", "6C"], "bonds": ["ZN", "ZB"], "grains": ["ZC", "ZS", "ZW"]}
OLD, NEW, LAST = ("2010-01-01", "2018-12-31"), ("2019-01-01", "2026-12-31"), ("2025-12-24", "2026-12-31")
FX_FROM = "2015-11-20"   # earlier currency bars hold bad highs and lows (the same stale price repeated for hours, 500-800 bars per market)
END = 22            # bars 0..21 cover 18:00 to 16:00
FX_LOCAL = {"6E": (9, 15), "6B": (9, 15), "6J": (1, 8), "6A": (1, 8), "6C": (14, 21)}   # home business hours as bar numbers


def load(s):
    d = pd.read_parquet(HOURLY / f"{s}.parquet"); d = d[FX_FROM:] if s[0] == "6" else d; t = d.index.tz_convert("America/New_York"); h = (t.hour - 18) % 24; keep = h < END; d, t, h = d[keep], t[keep], np.asarray(h[keep])
    day = pd.DatetimeIndex((t + pd.Timedelta(hours=6)).tz_localize(None)).normalize(); idx = pd.DatetimeIndex(np.unique(day)); idx = idx[idx.dayofweek < 5]
    ok = day.isin(idx); d, day, h = d[ok], day[ok], h[ok]; row = idx.get_indexer(day); n = len(idx)
    A = {k: np.full((n, END), np.nan) for k in ("open", "high", "low", "close", "instrument_id")}
    for k in A:
        A[k][row, h] = d[k].to_numpy()
    bars = np.isfinite(A["close"]).sum(1); I = pd.DataFrame(A["instrument_id"]); roll = (I.nunique(axis=1) > 1).to_numpy(); first = I.bfill(axis=1).iloc[:, 0].to_numpy()
    C = pd.DataFrame(A["close"]).ffill(axis=1).to_numpy(); C0 = pd.DataFrame(A["open"]).bfill(axis=1).iloc[:, 0].to_numpy(); C = np.where(np.isfinite(C), C, C0[:, None])
    O, H, L = (np.where(np.isfinite(A[k]), A[k], np.c_[C0, C[:, :-1]]) for k in ("open", "high", "low")); H = np.where(np.isfinite(A["high"]), A["high"], O); L = np.where(np.isfinite(A["low"]), A["low"], O)
    full = bars >= (14 if s[0] == "Z" and s not in ("ZN", "ZB") else 19)
    last = np.r_[np.nan, C[:-1, -1]]; same = np.r_[False, first[1:] == I.ffill(axis=1).iloc[:-1, -1].to_numpy()]
    chg = np.where(same & ~roll, C[:, -1] - last, 0.0)               # a day's change, zero when the contract changed
    adj = np.cumsum(chg)
    rng = pd.Series(np.where(full & ~roll, H.max(1) - L.min(1), np.nan)); atr = rng.shift(1).rolling(20, min_periods=12).mean().to_numpy()
    name, mult, cost, act = SPEC[s]; now = np.nanmedian(atr[idx >= LAST[0]]) * mult
    return dict(s=s, idx=idx, O=O, H=H, L=L, C=C, prev=np.where(same & ~roll, last, np.nan), adj=adj, atr=atr, ok=full & ~roll & np.isfinite(atr) & (atr > 0), act=act, cost=cost / now, usd=now)


@numba.njit(cache=True)
def trade(O, H, L, C, atr, side, ent, stop, tgt, out):
    """Result, worst open loss and best open profit in range units. ent -1 = the 18:00 open. stop / tgt in price distance (inf = none)."""
    n = len(atr); r = np.zeros((n, 3))
    for d in range(n):
        if side[d] == 0:
            continue
        s = side[d]; e = O[d, 0] if ent[d] < 0 else C[d, ent[d]]; st = e - s * stop[d]; tg = e + s * tgt[d]; x = C[d, out[d]]; mae = 0.0; mfe = 0.0
        for i in range(ent[d] + 1, out[d] + 1):
            if (s > 0 and L[d, i] <= st) or (s < 0 and H[d, i] >= st):
                x = min(st, O[d, i]) if s > 0 else max(st, O[d, i]); mae = min(mae, (x - e) * s); break
            mae = min(mae, (L[d, i] - e) if s > 0 else (e - H[d, i])); mfe = max(mfe, (H[d, i] - e) if s > 0 else (e - L[d, i]))
            if (s > 0 and H[d, i] >= tg) or (s < 0 and L[d, i] <= tg):
                x = tg; break
        r[d, 0] = (x - e) * s / atr[d]; r[d, 1] = mae / atr[d]; r[d, 2] = mfe / atr[d]
    return r


def run(m, side, ent, stop=None, tgt=None, out=END - 1):
    n = len(m["idx"]); f = lambda x, t=float: np.broadcast_to(np.asarray(x, t), (n,)).copy(); side = np.where(m["ok"], np.nan_to_num(side), 0).astype(np.int64)
    r = trade(m["O"], m["H"], m["L"], m["C"], np.where(m["ok"], m["atr"], 1.0), side, f(ent, np.int64), f(np.inf if stop is None else stop), f(np.inf if tgt is None else tgt), f(out, np.int64)); on = side != 0
    r[on, 0] -= m["cost"]; r[on, 1] = np.minimum(r[on, 1] - m["cost"], np.minimum(r[on, 0], 0)); r[on, 2] = np.maximum(r[on, 2] - m["cost"], np.maximum(r[on, 0], 0)); r[~m["ok"]] = np.nan
    return r


def lag(m, k):
    a = m["adj"]; y = np.r_[np.nan, a[:-1]]; z = np.r_[np.full(k + 1, np.nan), a[:-k - 1]]; return np.sign(y - z)


def session_trend(m, L, e, stop, way):
    s = lag(m, L); s = np.where(s > 0, 1, 0 if way == "long" else np.nan_to_num(s)); return run(m, s, e, None if stop is None else stop * m["atr"])


def breakout(m, n, stop, tgt, trend):
    a = m["act"]; r0, r1 = (0, a) if n == "night" else (a, a + n); hi, lo = m["H"][:, r0:r1].max(1), m["L"][:, r0:r1].min(1); w = hi - lo; N = len(w); side = np.zeros(N); ent = np.zeros(N, np.int64)
    for i in range(r1, min(r1 + 4, END - 2)):
        s = np.where(m["C"][:, i] > hi, 1, np.where(m["C"][:, i] < lo, -1, 0)); new = (side == 0) & (s != 0); side[new] = s[new]; ent[new] = i
    if trend:
        side = np.where(side * lag(m, 20) > 0, side, 0)
    side = np.where(w > 0, side, 0); return run(m, side, ent, np.where(w > 0, w * stop, 1), None if tgt is None else w * tgt)


def since_close(m, h, k, stop, sign):
    e = (18 if m["s"] in ("ZC", "ZS", "ZW") else 20) if h == "last hour" else m["act"] + h; mv = (m["C"][:, e] - m["prev"]) / m["atr"]; side = np.where(np.abs(mv) > k, np.sign(mv), 0) * sign
    return run(m, side, e, None if stop is None else stop * m["atr"])


def dips(m, thr, trend, way):
    p = pd.Series(m["adj"]); d = p.diff(); u = d.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); v = (-d.clip(upper=0)).ewm(alpha=.5, adjust=False).mean(); rsi = (100 * u / (u + v)).fillna(50).to_numpy(); q = p.to_numpy()
    m200, m5 = p.rolling(200).mean().to_numpy(), p.rolling(5).mean().to_numpy(); pos = np.zeros(len(q)); h = 0
    for i in range(200, len(q)):
        if h == 0:
            h = 1 if rsi[i] < thr and (not trend or q[i] > m200[i]) else (-1 if way == "both" and rsi[i] > 100 - thr and (not trend or q[i] < m200[i]) else 0)
        elif (h > 0 and q[i] > m5[i]) or (h < 0 and q[i] < m5[i]):
            h = 0
        pos[i] = h
    return run(m, np.r_[0, pos[:-1]], -1)


def local_hours(m, part):
    if m["s"] not in FX_LOCAL:
        return np.full((len(m["idx"]), 3), np.nan)
    a, b = FX_LOCAL[m["s"]]
    return run(m, np.full(len(m["idx"]), -1.0), a - 1, out=b)


FAM = {"session trend": (session_trend, [(20, 60, 120, 250), (-1, 8, 14), (None, .5, 1.0), ("both", "long")]), "breakout": (breakout, [(1, 2, 3, "night"), (.5, 1.0), (1.0, 2.0, None), (False, True)]),
       "momentum since close": (lambda m, h, k, s: since_close(m, h, k, s, 1), [(0, 1, 3, "last hour"), (0., .25, .5), (None, .5)]), "reversal since close": (lambda m, h, k, s: since_close(m, h, k, s, -1), [(0, 1, 3, "last hour"), (0., .25, .5), (None, .5)]),
       "daily-flat dips": (dips, [(5, 10), (False, True), ("long", "both")]), "currency local hours": (local_hours, [("home hours short",)])}


def stat(x):
    """x: daily portfolio result in range units (NaN = closed)."""
    x = x[np.isfinite(x)]; t = x.mean() / x.std() * len(x) ** .5 if len(x) > 50 and x.std() > 0 else 0.0
    return {"sharpe": round(float(t / max(len(x), 1) ** .5 * 252 ** .5), 2), "t": round(float(t), 2), "p": round(float(norm.sf(t)), 4), "days": int(len(x))}


def main(costs=True):
    OUT.mkdir(exist_ok=True); tag = '' if costs else '_no_costs'; M = {s: {**load(s), **({} if costs else {'cost': 0.0})} for s in MARKETS}; idx = pd.DatetimeIndex(sorted(set().union(*[set(m["idx"]) for m in M.values()]))); cut = lambda p: np.asarray((idx >= p[0]) & (idx <= p[1])); R, rows = {}, []
    for fam, (fn, grid) in FAM.items():
        for g in itertools.product(*grid):
            R[fam, g] = np.column_stack([pd.Series(fn(M[s], *g)[:, 0], M[s]["idx"]).reindex(idx).to_numpy() for s in MARKETS])
    np.seterr(all="ignore"); import warnings; warnings.simplefilter("ignore")
    for (fam, g), X in R.items():
        for u, ms in GROUPS.items():
            x = np.nanmean(X[:, [MARKETS.index(s) for s in ms]], 1); rows.append({"family": fam, "setting": str(g), "group": u, **{f"old_{k}": v for k, v in stat(x[cut(OLD)]).items()}})
    T = pd.DataFrame(rows); T.to_csv(OUT / f"grid_2010_18{tag}.csv", index=False)
    pick = [T[(T.family == f) & (T.group == "all")].sort_values("old_t").iloc[-1] for f in FAM] + [T[T.group == u].sort_values("old_t").iloc[-1] for u in GROUPS if u != "all"]
    out = {"settings": len(R), "looks": len(T), "finalists": len(pick), "bar_p": .05 / len(pick), "markets": {s: {"usd_range_now": round(M[s]["usd"]), "cost_share": round(float(M[s]["cost"]), 4), "contract": SPEC[s][0]} for s in MARKETS}, "exam": []}
    for q in pick:
        g = next(k for k in R if k[0] == q.family and str(k[1]) == q.setting); X = R[g]; ms = GROUPS[q.group]; x = np.nanmean(X[:, [MARKETS.index(s) for s in ms]], 1); n = X[cut(NEW)]; tr = n[np.isfinite(n) & (n != 0)]
        e = {"family": q.family, "setting": q.setting, "group": q.group, "old": stat(x[cut(OLD)]), "new": stat(x[cut(NEW)]), "last12": stat(x[cut(LAST)]), "per_market_new_t": {s: stat(X[cut(NEW), MARKETS.index(s)])["t"] for s in ms}}
        e["pass"] = e["new"]["t"] > 0 and e["new"]["p"] < out["bar_p"]; out["exam"].append(e); print(e, flush=True)
    json.dump(out, open(OUT / f"exam{tag}.json", "w"), indent=1); print({k: v for k, v in out.items() if k != "exam"})
    print(T[T.group == "all"].groupby("family").old_t.describe().round(2).to_string())


if __name__ == "__main__":
    main("nocost" not in sys.argv)
