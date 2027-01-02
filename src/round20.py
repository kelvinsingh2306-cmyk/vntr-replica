"""Round 20b: order flow as its OWN strategy on Nasdaq futures. WRITTEN DOWN BEFORE ANY RESULT WAS SEEN (Jan 2 2027).
Delta per minute is estimated from price and volume (bulk volume classification), because true delta for 16 years costs $1,300+. On 20 sessions of real trades it agrees with
the true 5 to 30 minute delta 80-82% of the time (corr 0.78; round20_real.py). Book data is real: one best bid/ask snapshot a minute, NQ and ES.
  1 opening delta   : delta of 9:30 to 9:45 / 10:00 / 10:30, follow or fade, out after 60 min or 16:00
  2 delta burst     : 5 / 15 / 30 min delta beyond 2 or 3 sd of that window's last 20 days, follow or fade, hold 15 / 30 / 60 min
  3 divergence      : new session high (low) at least 15 min after the last one, cumulative delta lower (higher) than at the last one -> fade, stop .1/.2 range, target 1R/2R
  4 absorption      : 5 or 15 min with heavy volume (1.5x / 2x its time of day), small range (under .7x) and one-sided delta (> 1 sd) -> against the delta, hold 15/30/60
  5 day's delta     : cumulative delta at 12:00 / 14:00 / 15:00 / 15:30, agreeing or disagreeing with price -> trade with the delta to 16:00
  6 closing flow    : delta of the last 30 / 60 / 120 min beyond 0 / 1 sd -> against it from 18:00 to 03:00 / 09:00 (NY Fed's inventory story)
  7 value area      : open outside yesterday's 70% value area, 1 or 2 half-hour closes back inside -> to the other side, stop .1/.2 range outside (the "80% rule")
  8 book imbalance  : best bid size against best ask size, mean of 1 / 5 / 15 / 30 snapshots, NQ or ES book, beyond 1 / 2 sd, follow or fade, hold 5/15/30/60, trade NQ
Fill at the next minute's open, one position at a time, costs today's $2.50 per micro scaled with the average range, stop first if both touch.
Pick one setting per family on 2010-18 (best t of daily sums). One exam on 2019-26: pass = p < .05 / 8 and positive in both halves. Gross numbers shown too.
Run: python round20.py [book]   (book needs the two book files)"""
import itertools, json, sys
import numba, numpy as np, pandas as pd
from scipy.stats import norm
import round12 as Z

OUT = Z.R.RES / "round20"; DATA = Z.R.DATA; SPLIT = "2019-01-01"; TOD = np.arange(420)


@numba.njit(cache=True)
def walk(O, H, L, C, a, cost, side, stp, tgt, hold):
    """side[d, i] known at the close of bar i, in at the open of i + 1. stp / tgt in points (inf = none). Rows: day, net, gross (in ranges), side, entry bar."""
    res = []
    for d in range(len(a)):
        if not a[d] > 0: continue
        i = 30
        while i < 418:
            s = side[d, i]
            if s == 0: i += 1; continue
            e = O[d, i + 1]; last = min(i + hold, 419); x = C[d, last]; k = i + 1
            while k <= last:
                if (e - L[d, k] if s > 0 else H[d, k] - e) >= stp[d, i]:
                    x = e - s * stp[d, i]; break
                if (H[d, k] - e if s > 0 else e - L[d, k]) >= tgt[d, i]:
                    x = e + s * tgt[d, i]; break
                k += 1
            g = (x - e) * s / a[d]; res.append((d, g - cost[d] / a[d], g, s, i + 1)); i = min(k, last)
    return np.array(res) if len(res) else np.zeros((0, 5))


def st(r, sel):
    r = r[sel[r[:, 0].astype(int)]]
    if len(r) < 30: return dict(n=len(r), win=0., avg=0., gross=0., pf=0., t=0., gt=0., p=1.)
    f = lambda c: (lambda y: float(y.mean() / y.std() * len(y) ** .5))(pd.Series(r[:, c]).groupby(r[:, 0]).sum()); n, t = r[:, 1], f(1)
    return dict(n=len(r), win=round(float((n > 0).mean()), 3), avg=round(float(n.mean()), 4), gross=round(float(r[:, 2].mean()), 4), pf=round(float(n[n > 0].sum() / -n[n < 0].sum()), 2), t=round(t, 2), gt=round(f(2), 2), p=round(float(norm.sf(t)), 4))


def delta(D):
    """Estimated delta in contracts: minute volume x (2 x normal cdf(price change / its sd over the last 30 minutes) - 1)."""
    C, n = D["C"], 420; dp = np.diff(C, axis=1, prepend=C[:, :1]); s = pd.DataFrame(dp.T).rolling(30, min_periods=5).std().T.to_numpy(); q = D["V"] * (2 * norm.cdf(np.nan_to_num(dp / np.where(s > 0, s, np.nan))) - 1); q[:, :30] = 0; return q


def sd20(x):
    """Spread of a per-day reading over the last 20 days, column by column, past only."""
    return pd.DataFrame(x).rolling(20, min_periods=15).std().shift(1).to_numpy()


def roll(x, w):
    c = np.cumsum(x, 1); o = c.copy(); o[:, w:] = c[:, w:] - c[:, :-w]; return o


def valuearea(D, d, bins=60):
    h, l, v = D["H"][d, 30:], D["L"][d, 30:], D["V"][d, 30:]; lo, hi = l.min(), h.max()
    if hi <= lo: return np.nan, np.nan
    p = np.histogram((h + l + D["C"][d, 30:]) / 3, bins, (lo, hi), weights=v)[0]; a = b = int(p.argmax()); s = p[a]
    while s < .7 * p.sum():
        u, w = p[b + 1] if b + 1 < bins else -1, p[a - 1] if a else -1
        if u >= w: b += 1; s += u
        else: a -= 1; s += w
    return lo + a * (hi - lo) / bins, lo + (b + 1) * (hi - lo) / bins


def build(m):
    D = m["D"]; O, H, L, C, V = (np.asarray(D[k], float) for k in "OHLCV"); a = np.asarray(m["atr"], float); nd = len(a); A = a[:, None]; q = delta(D); cd = np.cumsum(q, 1); inf = np.full((nd, 420), np.inf); J = {}; z0 = lambda: np.zeros((nd, 420), np.int64)
    go = lambda s, stp=inf, tgt=inf, hold=390: walk(O, H, L, C, a, m["cost_today"], s, stp, tgt, hold)
    for end, th, way, h in itertools.product((44, 59, 89), (0, 1), (1, -1), (60, 390)):
        x = cd[:, [end]]; s = z0(); s[:, [end]] = np.where(np.abs(x) > th * sd20(x), np.sign(x), 0) * way; J["1 opening delta", (end + 1 - 30, th, "follow" if way > 0 else "fade", h)] = go(s, hold=h)
    for w, th, way, h in itertools.product((5, 15, 30), (2, 3), (1, -1), (15, 30, 60)):
        x = roll(q, w); s = np.where(np.abs(x) > th * sd20(x), np.sign(x), 0).astype(np.int64) * way; s[:, :30 + w - 1] = 0; J["2 delta burst", (w, th, "follow" if way > 0 else "fade", h)] = go(s, hold=h)
    dv = z0()
    for d in range(nd):
        hi = lo = 30
        for i in range(31, 390):
            if H[d, i] > H[d, hi]: dv[d, i] = -1 if i - hi >= 15 and cd[d, i] < cd[d, hi] else 0; hi = i
            if L[d, i] < L[d, lo]: dv[d, i] = 1 if i - lo >= 15 and cd[d, i] > cd[d, lo] else dv[d, i]; lo = i
    for k, rr, late in itertools.product((.1, .2), (1, 2), (150, 390)):
        s = dv.copy(); s[:, late:] = 0; J["3 divergence", (k, rr, "until 11:30" if late == 150 else "all day")] = go(s, np.broadcast_to(k * A, (nd, 420)).copy(), np.broadcast_to(rr * k * A, (nd, 420)).copy())
    for w, vt, h in itertools.product((5, 15), (1.5, 2.), (15, 30, 60)):
        v = roll(V, w); hh, ll = (pd.DataFrame(y.T).rolling(w) for y in (H, L)); g = (hh.max() - ll.min()).T.to_numpy(); mu = lambda y: pd.DataFrame(y).rolling(20, min_periods=15).mean().shift(1).to_numpy(); x = roll(q, w)
        s = np.where((v > vt * mu(v)) & (g < .7 * np.sqrt(vt) * mu(g)) & (np.abs(x) > sd20(x)), -np.sign(x), 0).astype(np.int64); s[:, :30 + w - 1] = 0; J["4 absorption", (w, vt, h)] = go(s, hold=h)
    for t, kind, th in itertools.product((179, 299, 359, 389), ("agree", "disagree"), (0, 1)):
        x = cd[:, [t]]; mv = np.sign(C[:, [t]] - O[:, [30]]); s = z0(); s[:, [t]] = np.where((np.abs(x) > th * sd20(x)) & ((np.sign(x) == mv) if kind == "agree" else (np.sign(x) == -mv)), np.sign(x), 0); J["5 day's delta", ((t + 1) // 60 + 9, (t + 1) % 60, kind, th)] = go(s)
    va = np.array([valuearea(D, d) for d in range(nd)]); va = np.vstack([[np.nan, np.nan], va[:-1]])
    for need, k in itertools.product((1, 2), (.1, .2)):
        s = z0(); S, T = inf.copy(), inf.copy()
        for d in range(1, nd):
            lo, hi = va[d]; o = O[d, 30]; sd = 1 if o < lo else (-1 if o > hi else 0); run = 0
            if not sd: continue
            for i in range(59, 330, 30):
                run = run + 1 if lo < C[d, i] < hi else 0
                if run >= need:
                    s[d, i] = sd; S[d, i] = (C[d, i] - lo if sd > 0 else hi - C[d, i]) + k * a[d]; T[d, i] = (hi - C[d, i]) if sd > 0 else (C[d, i] - lo); break
        J["7 value area", (need, k)] = go(s, S, T)
    return J, q


def closing(m, q):
    """Family 6 on the hourly overnight bars of round 16."""
    import round16 as R, round17 as W
    h = W.prep("NQ"); pos = pd.Series(np.arange(len(h["idx"])), h["idx"]); new = {}; idx = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize()
    for w, th, ex, way in itertools.product((30, 60, 120), (0, 1), (9, 14), ("fade both ways", "buy after selling only")):
        x = q[:, 420 - w:].sum(1, keepdims=True); s = pd.Series(np.where(np.abs(x) > th * sd20(x), -np.sign(x), 0)[:, 0], idx); nxt = pos.index.searchsorted(s.index, side="right"); sd = np.zeros(len(pos) + 1); sd[nxt] = s.to_numpy(); sd = sd[:-1]; sd = np.maximum(sd, 0) if way[0] == "b" else sd
        r = R.run(h, sd, -1, out=ex); on = (sd != 0) & h["ok"]; new["6 closing flow", (w, th, "03:00" if ex == 9 else "09:00", way)] = np.c_[np.flatnonzero(on), r[on, 0], r[on, 0] + h["cost"], sd[on], sd[on] * 0]
    return new, np.asarray(h["idx"] >= SPLIT), np.asarray(h["idx"] >= "2023")


def books(m):
    D = m["D"]; nd = len(m["atr"]); idx = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize(); inf = np.full((nd, 420), np.inf); O, H, L, C = (np.asarray(D[k], float) for k in "OHLC"); J = {}
    for sym in ("NQ", "ES"):
        b = pd.read_parquet(DATA / f"{sym}_book_1m_rth.parquet"); t = pd.to_datetime(b.ts_recv, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None); i = idx.get_indexer(t.dt.normalize()); k = (t.dt.hour * 60 + t.dt.minute - 540).to_numpy() - 1; ok = (i >= 0) & (k >= 30) & (k < 420)     # snapshot at 9:31:00 belongs to bar 9:30, known at its close
        x = ((b.bid_sz_00 - b.ask_sz_00) / (b.bid_sz_00 + b.ask_sz_00)).to_numpy(float); M = np.full((nd, 420), np.nan); M[i[ok], k[ok]] = x[ok]
        for w in (1, 5, 15, 30):
            y = pd.DataFrame(M.T).rolling(w, min_periods=max(1, w // 2)).mean().T.to_numpy().copy(); y[:, :30 + w - 1] = np.nan; sd = pd.Series(np.nanstd(y, 1)).rolling(20, min_periods=15).mean().shift(1).to_numpy()[:, None]
            for th, way, h in itertools.product((1, 2), (1, -1), (5, 15, 30, 60)):
                with np.errstate(invalid="ignore"): s = (np.where(np.abs(y) > th * sd, np.sign(np.nan_to_num(y)), 0) * way).astype(np.int64)
                J["8 book imbalance", (sym, w, th, "follow" if way > 0 else "fade", h)] = walk(O, H, L, C, np.asarray(m["atr"], float), m["cost_today"], s, inf, inf, h)
    return J


def main():
    OUT.mkdir(exist_ok=True); m = Z.market(); m["cost_today"] = np.broadcast_to(np.asarray(m["cost_today"], float), (len(m["atr"]),)).copy(); ix = pd.DatetimeIndex(m["idx"]); new, late = np.asarray(ix >= SPLIT), np.asarray(ix >= "2023"); book = "book" in sys.argv
    if book: sets = [(books(m), new, late)]
    else: J, q = build(m); c, n6, l6 = closing(m, q); sets = [(J, new, late), (c, n6, l6)]
    rows = []
    for J, n, l in sets:
        for (f, g), r in J.items(): rows.append({"family": f, "setting": str(g), **{f"{p}_{k}": v for p, sel in (("old", ~n), ("new", n), ("h1", n & ~l), ("h2", l)) for k, v in st(r, sel).items()}})
    T = pd.DataFrame(rows); T.to_csv(OUT / ("grid_book.csv" if book else "grid.csv"), index=False); P = T.loc[T.groupby("family").old_t.idxmax()].copy(); P["pass"] = (P.new_p < .05 / 8) & (P.h1_avg > 0) & (P.h2_avg > 0); pd.set_option("display.width", 250)
    print(P[["family", "setting", "old_n", "old_win", "old_avg", "old_gross", "old_t", "new_n", "new_win", "new_avg", "new_gross", "new_pf", "new_t", "new_gt", "new_p", "pass"]].to_string(index=False)); print(len(T), "settings")
    print(T.groupby("family")[["old_t", "old_gt", "new_t", "new_gt"]].agg(["median", "max"]).round(2).to_string()); P.to_json(OUT / ("exam_book.json" if book else "exam.json"), orient="records", indent=1)


if __name__ == "__main__":
    main()
