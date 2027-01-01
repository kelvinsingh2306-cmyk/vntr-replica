"""Round 17b: the intraday reversal ideas from YouTube and a public research repo, on 1-minute bars. Fixed before the first run.
  open magnet  : JJ Simon ("$1.8M in payouts", Chart Fanatics, Oct 2026). 9:30-11:00. Price is away from the 9:30 open; a 1-minute candle turns back towards it
                 (bigger body than the last one and close beyond its wick; or a break of the last swing) -> trade to the open. Stop 25 / target 38 Nasdaq points as he
                 states them, scaled with the daily range (0.065 / 0.099 of it), or target = the open price itself. Repeats all window long.
  first candle : his other trade. Colour of the 9:30 candle, same stop and target, one a day.
  10 AM        : Words of Rizdom (Dec 2026). Price trades below the 10:00 price after being under the 9:30 open, then breaks the last swing up -> long back to the
                 10:00 price, stop at the day's extreme, only if the reward is at least 1.5 times the risk. Mirror image short. Until 11:30.
  RSI fade     : 15-minute RSI stretched -> fade until RSI crosses 50 or 15:59 (dylbryant28/futures-strategy-research keeps it on Russell futures).
NQ: picked on 2010-18, exam 2019-26. RTY starts in 2017: picked 2017-20, exam 2021-26. Costs: today's $2.50 per micro round trip, scaled with the range. Stop first if both touch.
Run: python round17_minute.py"""
import itertools
import json

import numba
import numpy as np
import pandas as pd

import round12 as Z
import round12_rty as RT
from round17 import OUT, st


@numba.njit(cache=True)
def walk(O, H, L, C, a, cost, mode, entry, tk, sk, rr, t0, t1):
    """mode 0 open magnet, 1 first candle, 2 ten o'clock. Bars count from 9:00 (30 = 9:30). Returns per day: net points / range summed, trades, wins."""
    nd = len(a); res = []; 
    for d in range(nd):
        if not a[d] > 0:
            continue
        op = O[d, 30]; A = a[d]; i = t0
        if mode == 2:
            op = O[d, 60]
        while i < t1:
            s = 0; stp = sk * A; tgt = tk * A
            if mode == 1:
                if i > t0:
                    break
                s = 1 if C[d, 30] > O[d, 30] else -1
            else:
                s = 1 if C[d, i] < op else -1
                if entry == 0:
                    b, pb = abs(C[d, i] - O[d, i]), abs(C[d, i - 1] - O[d, i - 1]); ok = b > pb and ((C[d, i] > H[d, i - 1]) if s > 0 else (C[d, i] < L[d, i - 1]))
                else:
                    ok = False
                    for j in range(i - 2, max(i - 15, 31), -1):       # last swing against us
                        if s > 0 and H[d, j] > H[d, j - 1] and H[d, j] > H[d, j + 1]:
                            ok = C[d, i] > H[d, j] and C[d, i - 1] <= H[d, j]; break
                        if s < 0 and L[d, j] < L[d, j - 1] and L[d, j] < L[d, j + 1]:
                            ok = C[d, i] < L[d, j] and C[d, i - 1] >= L[d, j]; break
                room = abs(op - C[d, i])
                if mode == 2:
                    if s > 0:
                        ok = ok and C[d, 59] < O[d, 30]; stp = C[d, i] - L[d, 30:i + 1].min()
                    else:
                        ok = ok and C[d, 59] > O[d, 30]; stp = H[d, 30:i + 1].max() - C[d, i]
                    tgt = room; ok = ok and stp > .01 * A and tgt >= rr * stp
                elif tk == 0:
                    tgt = room; ok = ok and tgt >= rr * stp
                else:
                    ok = ok and room >= tgt
                if not ok:
                    i += 1; continue
            e = C[d, i]; x = np.nan; k = i + 1
            while k < 420:
                if (L[d, k] <= e - stp) if s > 0 else (H[d, k] >= e + stp):
                    x = min(e - stp, O[d, k]) if s > 0 else max(e + stp, O[d, k]); break
                if (H[d, k] >= e + tgt) if s > 0 else (L[d, k] <= e - tgt):
                    x = e + s * tgt; break
                k += 1
            if k >= 420:
                x = C[d, 419]
            res.append((d, ((x - e) * s - cost[d]) / A, (x - e) * s / A)); i = k + 1
            if mode == 2:
                break
    return res


@numba.njit(cache=True)
def fade(H, L, C, rsi, a, cost, th, stp, t1):
    nd = len(a); res = []
    for d in range(nd):
        if not a[d] > 0:
            continue
        pos = 0; e = 0.0
        for q in range(2, 28):                       # 15-min closes: bar 44 = 9:45 ... 419 = 16:00
            i = 15 * q + 14; r = rsi[d, q]
            if pos != 0:
                x = np.nan
                if stp > 0:
                    for k in range(i - 14, i + 1):
                        if (e - L[d, k] if pos > 0 else H[d, k] - e) >= stp * a[d]:
                            x = e - pos * stp * a[d]; break
                if np.isnan(x) and ((r > 50 if pos > 0 else r < 50) or i == 419):
                    x = C[d, i]
                if not np.isnan(x):
                    res.append((d, ((x - e) * pos - cost[d]) / a[d], (x - e) * pos / a[d])); pos = 0; continue
            if pos == 0 and i < t1:
                if r < th:
                    pos = 1; e = C[d, i]
                elif r > 100 - th:
                    pos = -1; e = C[d, i]
    return res


def rsi15(C, n):
    c = pd.Series(C[:, 14::15].ravel()); d = c.diff(); u, v = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean(); return (100 * u / (u + v)).fillna(50).to_numpy().reshape(len(C), -1)


def main():
    if not RT.F.exists():          # round12_rty would buy this file again from Databento ($11.44); the parquet holds the same bars
        pd.read_parquet(RT.F.with_suffix(".parquet")).to_csv(RT.F)
    rows = []
    for name, m, split in (("NQ", Z.market(), "2019-01-01"), ("RTY", RT.rty(), "2021-01-01")):
        D = m["D"]; O, H, L, C = (np.asarray(D[k], float)[:, :420].copy() for k in "OHLC"); a = np.asarray(m["atr"], float); c = np.broadcast_to(np.asarray(m["cost_today"], float), a.shape).copy(); idx = pd.DatetimeIndex(m["idx"]); new = np.asarray(idx >= split); J = {}
        for en, (tk, rr), w in itertools.product((0, 1), ((.099, 0), (0, 1.0), (0, 1.5)), (1, 2)):
            J["open magnet", ("candle" if en == 0 else "swing", "fixed target" if tk else f"to the open, at least {rr}R", f"size {w}x")] = walk(O, H, L, C, a, c, 0, en, tk * w, .065 * w, rr, 32, 120)
        for w in (1, 2, 4):
            J["first candle", (f"size {w}x",)] = walk(O, H, L, C, a, c, 1, 0, .099 * w, .065 * w, 0., 30, 31)
        for en, rr in itertools.product((0, 1), (1.0, 1.5)):
            J["10 AM reversal", ("candle" if en == 0 else "swing", f"at least {rr}R")] = walk(O, H, L, C, a, c, 2, en, 0., 0., rr, 62, 150)
        for n, th, s in itertools.product((2, 3, 7, 14), (10, 20, 30), (0., .25, .5)):
            J["RSI fade", (n, th, s)] = fade(H, L, C, rsi15(C, n), a, c, th, s, 390)
        for (f, g), r in J.items():
            r = np.array(r) if len(r) else np.zeros((0, 3)); q = new[r[:, 0].astype(int)] if len(r) else np.zeros(0, bool); rows.append({"market": name, "family": f, "setting": str(g), **{f"old_{k}": v for k, v in st(r[~q, 1]).items()}, **{f"new_{k}": v for k, v in st(r[q, 1]).items()}, "new_gross_t": st(r[q, 2])["t"]})
    T = pd.DataFrame(rows); T.to_csv(OUT / "minute.csv", index=False); P = T.loc[T.groupby(["market", "family"]).old_t.idxmax()]; print(P.to_string()); print(T.groupby(["market", "family"])[["old_t", "new_t", "new_gross_t"]].agg(["count", "median", "max"]).round(2).to_string()); print("his own settings\n", T[T.setting.str.contains("fixed target") & T.setting.str.contains("1x")].to_string())


if __name__ == "__main__":
    main()
