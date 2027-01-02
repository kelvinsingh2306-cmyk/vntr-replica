"""Round 21: the TikTok S&P screenshot (ES, 1 minute, Dec 2 2026): Supertrend flip + volume level (POC) + 3.5 to 1 target. WRITTEN BEFORE RESULTS WERE SEEN.
Data   : ES 1-minute bars 9:30-16:00 New York, 2019-01 to 2026-12-09 (Databento, about $2.80).
Signal : Supertrend flip at a bar's close, 10:00-15:45. Act at the next open, or with a limit halfway back to the Supertrend line (30 minutes). One position at a time. Flat at the last bar.
Settings: matched to the screenshot (25 bars, 2.9, ohlc4, simple ATR), the TradingView default (10, 3, hl2) and a slow one (20, 5, hl2).
Stop   : 0.0437% of price (3.25 points that day), 2 ATR, or the Supertrend line. Target 1 / 2 / 3.5 times the stop, or out on the opposite flip.
Level  : none; price beyond today's POC; POC still ahead (as drawn); beyond yesterday's POC; yesterday's POC ahead.
Costs  : 0.5 point round trip on MES ($2.50: fees about $1.25 + one tick). Stop is checked before target inside a bar; limits need one tick of trade-through.
Pick   : best t per level filter on 2019-22 (5 picks). Exam 2023-26: one-sided p < .05/5 after costs. The drawn trade itself (matched, market, 3.25 points, 3.5 to 1, short, POC ahead) is reported whatever wins."""
import itertools, json, sys
from pathlib import Path
import numba, numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "data"; OUT = ROOT / "results/round21"; COST = .5; TICK = .25
STS = {"matched": (25, 2.9, "ohlc4", "sma"), "default": (10, 3., "hl2", "rma"), "slow": (20, 5., "hl2", "rma")}


def load(f="ES_1m_rth_2019_26"):
    x = pd.read_parquet(DATA / f"{f}.parquet"); x.columns = [c.lower() for c in x.columns]; x.index = x.index.tz_convert("America/New_York"); m = x.index.hour * 60 + x.index.minute; x = x[(m >= 570) & (m < 960)]
    x["m"] = x.index.hour * 60 + x.index.minute; x["d"] = pd.factorize(x.index.normalize())[0]; return x


@numba.njit(cache=True)
def flips(c, u, w):
    u = u.copy(); w = w.copy(); n = len(c); t = np.ones(n); f = np.zeros(n); L = np.zeros(n)
    for i in range(1, n):
        if c[i - 1] <= u[i - 1]: u[i] = min(u[i], u[i - 1])
        if c[i - 1] >= w[i - 1]: w[i] = max(w[i], w[i - 1])
        t[i] = 1 if (t[i - 1] < 0 and c[i] > u[i - 1]) else -1 if (t[i - 1] > 0 and c[i] < w[i - 1]) else t[i - 1]
        L[i] = w[i] if t[i] > 0 else u[i]
        if t[i] != t[i - 1]: f[i] = t[i]
    return f, L


def supertrend(x, n, mult, src, kind):
    o, h, l, c = (x[k].to_numpy(float) for k in ("open", "high", "low", "close")); d = x.d.to_numpy(); pc = np.r_[c[0], c[:-1]]; first = np.r_[True, d[1:] != d[:-1]]; pc = np.where(first, o, pc)
    tr = pd.Series(np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))); a = (tr.ewm(alpha=1 / n, adjust=False).mean() if kind == "rma" else tr.rolling(n, min_periods=1).mean()).to_numpy()
    s = (h + l) / 2 if src == "hl2" else (o + h + l + c) / 4; f, L = flips(c, s + mult * a, s - mult * a); return f, L, a


@numba.njit(cache=True)
def pocs(h, l, v, d):
    """Price with the most volume so far today (each bar's volume spread evenly over its ticks), and yesterday's final one."""
    n = len(h); now = np.full(n, np.nan); y = np.full(n, np.nan); i = 0; last = np.nan
    while i < n:
        j = i
        while j < n and d[j] == d[i]: j += 1
        lo = l[i:j].min(); b = np.zeros(int(round((h[i:j].max() - lo) * 4)) + 1); best = 0
        for k in range(i, j):
            p, q = int(round((l[k] - lo) * 4)), int(round((h[k] - lo) * 4))
            for z in range(p, q + 1):
                b[z] += v[k] / (q - p + 1)
                if b[z] > b[best]: best = z
            now[k] = lo + best / 4; y[k] = last
        last = now[j - 1]; i = j
    return now, y


@numba.njit(cache=True)
def walk(o, h, l, c, d, m, f, L, atr, lvl, how, side, entry, stop, rr, t0, cost):
    """how: 0 none, 1 price beyond the level, 2 level still ahead. Rows: signal bar, entry bar, exit bar, side, entry, stop points, net points, worst, best, reason."""
    n = len(c); res = []; i = 0
    while i < n - 1:
        s = f[i]
        if s == 0 or (side != 0 and s != side) or m[i] < t0 or m[i] > 945 or d[i + 1] != d[i] or (how > 0 and not (lvl[i] > 0)): i += 1; continue
        if (how == 1 and (c[i] - lvl[i]) * s <= 0) or (how == 2 and (lvl[i] - c[i]) * s <= 0): i += 1; continue
        k = i + 1; e = o[k]; hit = entry == 0
        if not hit:
            e = np.round((c[i] + L[i]) / 2 * 4) / 4; last = min(i + 30, n - 1)
            while k <= last and d[k] == d[i] and m[k] < 955 and f[k - 1] * s >= 0:
                if (e - (l[k] if s > 0 else h[k])) * s >= .25: hit = True; break
                k += 1
            if not hit: i += 1; continue
            e = min(e, o[k]) if s > 0 else max(e, o[k])
        r = c[i] * .000437 if stop == 0 else 2 * atr[i] if stop == 1 else abs(e - L[i]); r = max(np.round(r * 4) / 4, 1.0); S = e - s * r; T = e + s * r * rr if rr > 0 else 1e12 * s; j = k; w = b = 0.0; x = np.nan; why = 0
        while True:
            a, g = (l[j], h[j]) if s > 0 else (h[j], l[j])
            if (a - S) * s <= 0: x = S if j == k or (o[j] - S) * s > 0 else o[j]; why = 1; w = min(w, (x - e) * s); break
            w = min(w, (a - e) * s)
            if (j > k or entry == 0) and (g - T) * s >= .25: x = T; why = 2; b = max(b, r * rr); break
            b = max(b, (g - e) * s) if (j > k or entry == 0) else b
            if j + 1 >= n or d[j + 1] != d[j]: x = c[j]; why = 3; break
            if rr == 0 and f[j] == -s: j += 1; x = o[j]; why = 4; break
            j += 1
        res.append((i, k, j, s, e, r, (x - e) * s - cost, w - cost, b - cost, why)); i = j if why == 4 and j > i + 1 and f[j - 1] != 0 else j
        if why == 4: i = j - 1
    return np.array(res) if len(res) else np.zeros((0, 10))


def st(r, cost=COST):
    if len(r) < 30: return dict(n=len(r), win=np.nan, avg=np.nan, gross=np.nan, R=np.nan, pf=np.nan, t=-9., gt=-9., p=1.)
    g = r[:, 6]; t = g.mean() / g.std() * len(g) ** .5; q = g + cost
    return dict(n=len(g), win=(g > 0).mean(), avg=g.mean(), gross=q.mean(), R=(g / r[:, 5]).mean(), pf=g[g > 0].sum() / -g[g < 0].sum(), t=t, gt=q.mean() / q.std() * len(g) ** .5, p=stats.norm.sf(t))


def setup(x):
    o, h, l, c, v = (x[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")); d = x.d.to_numpy(np.int64); m = x.m.to_numpy(np.int64); now, y = pocs(h, l, v, d); return dict(a=(o, h, l, c, d, m), now=now, y=y, st={k: supertrend(x, *p) for k, p in STS.items()})


LV = {"none": ("now", 0), "beyond today's POC": ("now", 1), "today's POC ahead": ("now", 2), "beyond yesterday's POC": ("y", 1), "yesterday's POC ahead": ("y", 2)}


def go(Z, name, side=0, entry=0, stop=0, rr=3.5, lv="none", t0=600, cost=COST):
    f, L, a = Z["st"][name]; q, how = LV[lv]; return walk(*Z["a"], f, L, a, Z[q], how, side, entry, stop, rr, t0, cost)


GRID = list(itertools.product(STS, (-1, 0), (0, 1), (0, 1, 2), (1., 2., 3.5, 0.), LV, (600, 900)))
DRAWN = ("matched", -1, 0, 0, 3.5, "today's POC ahead", 600)


def main():
    OUT.mkdir(exist_ok=True, parents=True); x = load(); Z = setup(x); yr = x.index.year.to_numpy(); rows = []
    for g in GRID:
        r = go(Z, *g); k = yr[r[:, 0].astype(int)]; rows.append({**dict(zip(("st", "side", "entry", "stop", "rr", "level", "from"), g)), **{f"{p}_{a}": b for p, s in (("old", k < 2023), ("new", k >= 2023)) for a, b in st(r[s]).items()}})
    T = pd.DataFrame(rows); T.to_csv(OUT / "grid.csv", index=False); pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    P = T.loc[T.groupby("level").old_t.idxmax()]; print(P.round(3).to_string(index=False)); print(len(T), "settings; profitable after costs 2019-22", (T.old_avg > 0).mean().round(3), "2023-26", (T.new_avg > 0).mean().round(3), "both", ((T.old_avg > 0) & (T.new_avg > 0)).mean().round(3), "| before costs", (T.old_gross > 0).mean().round(3), (T.new_gross > 0).mean().round(3))
    for lab, g in {"drawn": DRAWN, "drawn, both sides, no level": ("matched", 0, 0, 0, 3.5, "none", 600), "drawn, no level": ("matched", -1, 0, 0, 3.5, "none", 600), "default": ("default", -1, 0, 0, 3.5, "today's POC ahead", 600), "drawn last hour": DRAWN[:-1] + (900,), "drawn, limit": ("matched", -1, 1, 0, 3.5, "today's POC ahead", 600)}.items():
        r = go(Z, *g); print(lab, {k: round(float(v), 3) for k, v in st(r).items()}, "net $/MES", round(r[:, 6].sum() * 5), "ES-cost avg", round(r[:, 6].mean() + .5 - .34, 3), "target share", round((r[:, 9] == 2).mean(), 3))
    P.to_json(OUT / "exam.json", orient="records", indent=1)
    i = np.flatnonzero((x.index >= "2026-12-02 14:30") & (x.index < "2026-12-02 15:57")); f, L, a = Z["st"]["matched"]; print("Dec 2:", [(str(x.index[j])[11:16], f[j], x.close.iloc[j], Z["now"][j], Z["y"][j], round(a[j], 2)) for j in i if f[j]])
    for e, s in itertools.product((0, 1), (0, 1, 2)):
        r = go(Z, "matched", -1, e, s, 3.5); q = r[np.isin(r[:, 0], i)]; print("  entry", e, "stop", s, [(str(x.index[int(t[1])])[11:16], str(x.index[int(t[2])])[11:16], t[4], t[5], t[6], int(t[9])) for t in q])


if __name__ == "__main__":
    main()
