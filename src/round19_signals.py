"""Round 19b: new signals that fit prop rules (in and out between 18:00 and 16:00 New York, no Treasuries). WRITTEN DOWN BEFORE ANY RESULT WAS SEEN.
Each family has a small grid, pooled over its markets in units of average daily range after costs. The best setting on 2010-18 (currencies 2015-11 to 2019) gets one exam on the rest.
1 month-end currency hedging: on the last trading day, if US stocks rose this month foreign funds must sell dollars into the 11:00 fix: buy 6E 6B 6A 6C (sell if stocks fell) 18:00 or 03:00 -> 11:00; or fade it 11:00 -> 16:00.
2 late-day chase (leveraged funds and option dealers must trade with the day's move): at 14:00 or 15:00, if the move since yesterday's 16:00 is over .5 / .75 / 1 range, go with it to 16:00. ES NQ YM RTY.
3 shock fade (paid for supplying liquidity): hourly move over 2 / 3 / 4 usual hours, fade for 1 / 2 / 4 hours. All markets but bonds.
4 same-hour habit (Heston, Korajczyk, Sadka): hold hour h with the sign of its own average over the last 20 / 40 / 60 days if |t| > 1.5 or 2.
5 lead and lag: last hour's move in the leader over 1.5 / 2.5 usual hours -> follower next 1 / 2 hours. CL>6C, GC>SI, GC>6A, ES>6J(-), ES>HG, NQ>RTY, HG>6A.
6 oil and gas reports: Wednesday CL and Thursday NG, direction of the 10:00-11:00 bar, hold to 12:00 / 14:00 / 16:00, or fade.
7 jobs Friday premium: long ES NQ 18:00 -> 09:00 / 16:00 on the first Friday.
8 regression on many weak signals: ridge on 14 past-only features, refit each year on earlier years only, 11 cheap markets, trade 18:00-16:00 and 09:00-16:00 when the forecast beats 1 / 2 costs.
Bar: exam one-sided p < .05 / 8 = .006 and profitable in 2010-18."""
import itertools, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy import stats
import round16 as R
OUT = R.OUT.parent / "round19"; FX = ["6E", "6B", "6A", "6C", "6J"]; IDX = ["ES", "NQ", "YM", "RTY"]; ALL = [s for s in R.MARKETS if s not in ("ZN", "ZB")]
bar = lambda h: (h - 18) % 24          # bar that STARTS at hour h; its close is h+1


def pool(rs):
    """Average result per day over the trades open that day (range units), only days with a trade."""
    x = pd.concat(rs, axis=1); return x.sum(axis=1, min_count=1).div(x.notna().sum(axis=1)).dropna()


def res(m, side, ent, out):
    r = R.run(m, np.nan_to_num(side), ent, None, out=out)[:, 0]; return pd.Series(np.where((np.nan_to_num(side) != 0) & m["ok"], r, np.nan), m["idx"])


def st(x):
    return dict(days=len(x), avg=round(float(x.mean()), 4), win=round(float((x > 0).mean()), 2), t=round(float(x.mean() / x.std() * len(x) ** .5), 2) if len(x) > 5 else 0., p=round(float(1 - stats.t.cdf(x.mean() / x.std() * len(x) ** .5, len(x) - 1)), 4) if len(x) > 5 else 1.)


def main():
    M = {s: R.load(s) for s in ALL}; G = {}; es = pd.Series(M["ES"]["adj"], M["ES"]["idx"]); hr = {}
    for s, m in M.items():
        C = np.c_[m["O"][:, 0], m["C"]]; h = np.diff(C, axis=1) / m["atr"][:, None]; h[~m["ok"]] = np.nan; hr[s] = h; m["sd"] = np.nan_to_num(pd.DataFrame(h ** 2).rolling(60, min_periods=30).mean().shift(1).to_numpy() ** .5, nan=np.inf); m["sd"][m["sd"] == 0] = np.inf
    # 1
    for a, b, way in ((-1, bar(10), 1), (bar(2), bar(10), 1), (bar(10), bar(15), -1)):
        rs = []
        for s in FX[:4]:
            ix = M[s]["idx"]; l = pd.Series(1, ix).groupby([ix.year, ix.month]).cumcount(ascending=False).to_numpy() == 0; pm = es.groupby([es.index.year, es.index.month]).last().shift(1); last = es.shift(1).reindex(ix).to_numpy(); mv = np.sign(last - np.array([pm.get((d.year, d.month), np.nan) for d in ix])); rs.append(res(M[s], np.where(l, mv * way, 0), a, b))
        G["1 month-end currency", ("18-11", "03-11", "11-16 fade")[(-1, bar(2), bar(10)).index(a)]] = pool(rs)
    for h, k in itertools.product((14, 15), (.5, .75, 1.)):
        rs = []
        for s in IDX:
            m = M[s]; mv = (m["C"][:, bar(h - 1)] - m["prev"]) / m["atr"]; rs.append(res(m, np.where(np.abs(mv) > k, np.sign(mv), 0), bar(h - 1), bar(15)))
        G["2 late-day chase", (h, k)] = pool(rs)
    for k, n in itertools.product((2, 3, 4), (1, 2, 4)):
        rs = []
        for s in ALL:
            m = M[s]; z = (hr[s] / m["sd"]).copy(); z[:, :1] = 0; z[:, 21 - n + 1:] = 0; hit = np.abs(np.nan_to_num(z)) > k; on = hit.any(1); e = hit.argmax(1); sd = np.where(on, -np.sign(np.nan_to_num(z)[np.arange(len(e)), e]), 0); rs.append(res(m, sd, e, e + n))
        G["3 shock fade", (k, n)] = pool(rs)
    for L, t0 in itertools.product((20, 40, 60), (1.5, 2.)):
        rs = []
        for s in ALL:
            m = M[s]; d = pd.DataFrame(hr[s]); t = (d.rolling(L, min_periods=L - 5).mean() / d.rolling(L, min_periods=L - 5).std() * L ** .5).shift(1).to_numpy()
            for b in range(1, 22): rs.append(res(m, np.where(np.abs(np.nan_to_num(t[:, b])) > t0, np.sign(t[:, b]), 0), b - 1, b))
        G["4 same-hour habit", (L, t0)] = pool(rs)
    for k, n in itertools.product((1.5, 2.5), (1, 2)):
        rs = []
        for a, b, w in (("CL", "6C", 1), ("GC", "SI", 1), ("GC", "6A", 1), ("ES", "6J", -1), ("ES", "HG", 1), ("NQ", "RTY", 1), ("HG", "6A", 1)):
            m = M[b]; z = pd.DataFrame(np.nan_to_num(hr[a] / M[a]["sd"]), M[a]["idx"]).reindex(m["idx"]).fillna(0).to_numpy().copy(); z[:, :8] = 0; z[:, 21 - n + 1:] = 0; hit = np.abs(z) > k; on = hit.any(1); e = hit.argmax(1); rs.append(res(m, np.where(on, w * np.sign(z[np.arange(len(e)), e]), 0), e, e + n))
        G["5 lead and lag", (k, n)] = pool(rs)
    for o, w in itertools.product((12, 14, 16), (1, -1)):
        rs = []
        for s, dw in (("CL", 2), ("NG", 3)):
            m = M[s]; i = bar(10); rs.append(res(m, np.where(m["idx"].dayofweek == dw, w * np.sign(m["C"][:, i] - m["C"][:, i - 1]), 0), i, bar(o - 1)))
        G["6 oil and gas reports", (o, "go" if w > 0 else "fade")] = pool(rs)
    for o in (9, 16): G["7 jobs Friday", o] = pool([res(M[s], np.where((M[s]["idx"].dayofweek == 4) & (M[s]["idx"].day <= 7), 1, 0), -1, bar(o - 1)) for s in ("ES", "NQ")])
    # 8
    cheap = ["ES", "NQ", "YM", "RTY", "GC", "SI", "HG", "CL", "6E", "6J", "6B"]
    for ent, nm in ((-1, "18-16"), (bar(8), "09-16")):
        X, Y, K, S = [], [], [], []
        for s in cheap:
            m = M[s]; n = len(m["idx"]); a = pd.Series(m["adj"]); at = pd.Series(m["atr"]); rg = pd.Series((m["C"][:, 21] - m["L"].min(1)) / np.maximum(m["H"].max(1) - m["L"].min(1), 1e-9)); day = a.diff() / at; last4 = pd.Series((m["C"][:, 21] - m["C"][:, 17]) / m["atr"]); night = pd.Series((m["C"][:, 14] - m["O"][:, 0]) / m["atr"]); f = {f"m{k}": (a - a.shift(k)) / at / k ** .5 for k in (1, 2, 5, 20, 60, 250)}
            f.update(ibs=rg - .5, last4=last4, night=night, day=(pd.Series((m["C"][:, 21] - m["C"][:, 14]) / m["atr"])), vol=at / at.rolling(250, min_periods=100).mean() - 1, up=(a > a.rolling(200).mean()) - .5, ibsup=(rg - .5) * ((a > a.rolling(200).mean()) - .5)); x = pd.DataFrame(f).shift(1); x["now"] = 0. if ent < 0 else night
            r = R.run(m, np.ones(n), ent, None, out=21)[:, 0] + m["cost"]; X.append(x.to_numpy()); Y.append(r); K.append(np.full(n, m["cost"])); S.append(pd.DataFrame({"d": m["idx"], "s": s}))
        X, Y, K, S = np.vstack(X), np.concatenate(Y), np.concatenate(K), pd.concat(S); ok = np.isfinite(X).all(1) & np.isfinite(Y); X, Y, K, S = np.clip(X[ok], -4, 4), Y[ok], K[ok], S[ok]; yr = S.d.dt.year.to_numpy(); P = np.full(len(Y), np.nan)
        for y in range(2013, 2027):
            tr = yr < y; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; A = np.c_[np.ones(tr.sum()), (X[tr] - mu) / sd]; w = np.linalg.solve(A.T @ A + tr.sum() * .05 * np.diag([0.] + [1.] * X.shape[1]), A.T @ Y[tr]); te = yr == y; P[te] = np.c_[np.ones(te.sum()), (X[te] - mu) / sd] @ w
        for k in (1, 2): on = np.abs(P) > k * K; G["8 regression", (nm, k)] = pd.Series(np.sign(P[on]) * Y[on] - K[on], S.d.to_numpy()[on]).groupby(level=0).mean()
    out = []; 
    for fam in sorted({k[0] for k in G}):
        fx = fam.startswith("1"); cut = ("2019-12-31", "2020-01-01") if fx else ("2018-12-31", "2019-01-01"); g = {k[1]: x for k, x in G.items() if k[0] == fam}; a = {k: st(x[:cut[0]]) for k, x in g.items()}; best = max(a, key=lambda k: a[k]["t"]); e = st(g[best][cut[1]:]); al = {k: st(x[cut[1]:])["t"] for k, x in g.items()}
        print(fam.ljust(24), str(best).ljust(16), "pick", a[best], "| exam", e, "| all exam t", {str(k): v for k, v in al.items()}, flush=True); out.append(dict(family=fam, best=str(best), pick=a[best], exam=e, neighbours={str(k): (a[k]["t"], al[k]) for k in g}))
    json.dump(out, open(OUT / "signals.json", "w"), indent=1)


if __name__ == "__main__":
    main()
