"""Round 20g: do MACD or RSI play a part? Asked by Kelvin Jan 2 2027. WRITTEN DOWN BEFORE ANY RESULT WAS SEEN.
Indicators on the full 24-hour NQ tape (contract rolls taken out), standard settings: MACD 12/26/9, RSI 14 (and 2 and 7), on 5, 15, 30, 60 minute bars, last finished bar only.
  Alone   9 MACD cross    : MACD crosses its signal line (any, or only on the trend side of zero), follow or fade, hold 30 / 60 min or to 16:00
          10 RSI level    : RSI 14 / 7 / 2 crosses 30/70 or 20/80, fade it or follow it, hold 30 / 60 min or to 16:00
          11 RSI divergence, 12 MACD divergence: new session high (low) 15+ min after the last, indicator lower (higher) -> fade, stop .1/.2 range, target 1R/2R, until 11:30 or all day
  Filters on trades we already have: breakout D, night bounce W, and the order flow burst. Keep a trade only if MACD histogram agrees / MACD above zero agrees /
          RSI on the trade's side of 50 / RSI not yet stretched (30/70), each on 5, 15, 30, 60 minute and daily bars. For W also the opposite reading (a dip).
Pick on 2010-18, one exam on 2019-26. Alone: p < .05/4. Filters: kept trades beat dropped trades, p < .05/3 (one finalist per strategy), same sign in both periods.
Run: python round20_ind.py"""
import itertools, json
import numpy as np, pandas as pd
from scipy.stats import norm
import round12 as Z, round12_data as X, round16 as R, round17 as W, round19_size as S, round20 as Q, round20_prop as QP

TF = (5, 15, 30, 60)


def rsi(c, n): d = c.diff(); u, v = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean(); return 100 * u / (u + v)


def macd(c): a = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean(); return a, a - a.ewm(span=9, adjust=False).mean()


def tape():
    f = X._full(X.DATA / "NQ_1m_full.parquet"); d = f[["Open", "Close"]].copy(); i = f["instrument_id"].to_numpy() if "instrument_id" in f else None; gap = np.zeros(len(d))
    if i is not None:
        k = np.flatnonzero((i[1:] != i[:-1]) & np.isfinite(i[1:]) & np.isfinite(i[:-1])) + 1; gap[k] = d.Open.to_numpy()[k] - d.Close.to_numpy()[k - 1]
    c = d.Close - np.cumsum(gap); c.index = (c.index + pd.Timedelta(minutes=1)).tz_convert("America/New_York").tz_localize(None); return c[~c.index.duplicated()]      # stamped with the minute's END


def frames():
    c = tape(); o = {}
    for t in TF:
        b = c.resample(f"{t}min", label="right", closed="right").last().dropna(); m, h = macd(b); o[t] = pd.DataFrame({"macd": m, "mh": h, **{f"rsi{n}": rsi(b, n) for n in (2, 7, 14)}})
    b = c[c.index.hour * 60 + c.index.minute <= 960]; b = b.groupby(b.index.normalize()).last(); b = b[b.index.dayofweek < 5]; m, h = macd(b); o["day"] = pd.DataFrame({"macd": m, "mh": h, "rsi14": rsi(b, 14)}).set_axis(b.index + pd.Timedelta(hours=16)); return o


def alone(m, F):
    D = m["D"]; O, H, L, C = (np.asarray(D[k], float) for k in "OHLC"); nd = len(m["atr"]); A = np.asarray(m["atr"], float)[:, None]; inf = np.full((nd, 420), np.inf); idx = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize(); J = {}
    at = pd.DatetimeIndex((idx.to_numpy()[:, None] + (541 + np.arange(420)).astype("timedelta64[m]")).ravel()); go = lambda s, a=inf, b=inf, h=390: Q.walk(O, H, L, C, A[:, 0], m["cost_today"], s.astype(np.int64), a, b, h)
    def grid(s, t): g = np.zeros(nd * 420); p = at.get_indexer(s.index); ok = p >= 0; g[p[ok]] = s.to_numpy()[ok]; return g.reshape(nd, 420)
    for t in TF:
        f = F[t]; x = np.sign(f.mh); cr = x.where((x != x.shift()) & (x.shift() != 0), 0).fillna(0)
        for z, way, h in itertools.product(("any", "zero side"), (1, -1), (30, 60, 390)): J["9 MACD cross", (t, z, "follow" if way > 0 else "fade", h)] = go(grid(cr if z == "any" else cr.where(np.sign(f.macd) == cr, 0), t) * way, h=h)
        for n, lv in itertools.product((14, 7, 2), (30, 20)):
            r = f[f"rsi{n}"]; s = pd.Series(np.where((r > 100 - lv) & (r.shift() <= 100 - lv), 1, np.where((r < lv) & (r.shift() >= lv), -1, 0)), r.index); g = grid(s, t)
            for way, h in itertools.product((1, -1), (30, 60, 390)): J["10 RSI level", (t, n, lv, "follow" if way > 0 else "fade", h)] = go(g * way, h=h)
        for fam, col in (("11 RSI divergence", "rsi14"), ("12 MACD divergence", "macd")):
            y = f[col].reindex(at, method="ffill").to_numpy().reshape(nd, 420); dv = np.zeros((nd, 420))
            for d in range(nd):
                hi = lo = 30
                for i in range(31, 390):
                    if H[d, i] > H[d, hi]: dv[d, i] = -1 if i - hi >= 15 and y[d, i] < y[d, hi] else 0; hi = i
                    if L[d, i] < L[d, lo]: dv[d, i] = 1 if i - lo >= 15 and y[d, i] > y[d, lo] else dv[d, i]; lo = i
            for k, rr, late in itertools.product((.1, .2), (1, 2), (150, 390)):
                s = dv.copy(); s[:, late:] = 0; J[fam, (t, k, rr, "until 11:30" if late == 150 else "all day")] = go(s, np.broadcast_to(k * A, (nd, 420)).copy(), np.broadcast_to(rr * k * A, (nd, 420)).copy())
    return J


def trades(m):
    """(time the decision is made, side, result in ranges) for D, W (stop half the range) and the burst (same stop)."""
    idx = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize(); atr = np.asarray(m["atr"], float); mt, T, U = S.F.intraday(); u = U["D"]; ix = pd.DatetimeIndex(mt["idx"]).tz_localize(None).normalize(); d = T["D"]; on = d["side"] != 0; k = 2 * 150.0 / Z.R.cap_points(mt, True) * np.asarray(mt["atr"], float); pn = u.pnl.reindex(ix).fillna(0).to_numpy() / k; o = {}
    on &= pn != 0; o["breakout D"] = pd.DataFrame({"t": ix[on] + pd.to_timedelta(541 + d["ent"][on], unit="min"), "side": d["side"][on], "r": pn[on]})
    h = W.prep("NQ"); r = np.nan_to_num(R.run(h, np.where((h["ibs"] < .3) & h["up200"], 1, 0), -1, .5 * h["atr"], out=14))[:, 0]; on = r != 0; o["night bounce W"] = pd.DataFrame({"t": h["idx"][on] - pd.Timedelta(hours=6), "side": 1, "r": r[on]})
    q = QP.rule(m, .5); o["order flow burst"] = pd.DataFrame({"t": idx[q[:, 0].astype(int)] + pd.to_timedelta(540 + q[:, 4], unit="min"), "side": q[:, 3], "r": q[:, 1]}); return o


def filters(T, F):
    rows = []
    for nm, t in T.items():
        for tf, f in F.items():
            x = f.sort_index().reindex(pd.DatetimeIndex(t.t), method="ffill"); s = t.side.to_numpy(float); K = {"MACD histogram agrees": x.mh.to_numpy() * s > 0, "MACD above zero agrees": x.macd.to_numpy() * s > 0, "RSI over 50 agrees": (x.rsi14.to_numpy() - 50) * s > 0, "RSI not stretched": (x.rsi14.to_numpy() - 50) * s < 20}
            if nm[0] == "n": K.update({"MACD histogram against": ~K["MACD histogram agrees"], "MACD below zero": ~K["MACD above zero agrees"], "RSI under 50": ~K["RSI over 50 agrees"], "RSI under 30": x.rsi14.to_numpy() < 30})
            for kn, k in K.items():
                e = {"strategy": nm, "bars": tf, "filter": kn}
                for p, c in (("old", (t.t < Q.SPLIT).to_numpy()), ("new", (t.t >= Q.SPLIT).to_numpy())):
                    a, b = t.r[k & c], t.r[~k & c]; ok = min(len(a), len(b)) >= 20; z = (a.mean() - b.mean()) / (a.var() / len(a) + b.var() / len(b)) ** .5 if ok else 0.; e.update({f"{p}_kept": len(a), f"{p}_drop": len(b), f"{p}_avg_kept": round(a.mean(), 4), f"{p}_win_kept": round((a > 0).mean(), 3), f"{p}_avg_drop": round(b.mean(), 4), f"{p}_avg_all": round(t.r[c].mean(), 4), f"{p}_sum_kept": round(a.sum(), 2), f"{p}_sum_all": round(t.r[c].sum(), 2), f"{p}_z": round(z, 2)})
                rows.append(e)
    return pd.DataFrame(rows)


def main():
    m = Z.market(); m["cost_today"] = np.broadcast_to(np.asarray(m["cost_today"], float), (len(m["atr"]),)).copy(); ix = pd.DatetimeIndex(m["idx"]); new, late = np.asarray(ix >= Q.SPLIT), np.asarray(ix >= "2023"); F = frames(); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    T = pd.DataFrame([{"family": f, "setting": str(g), **{f"{p}_{k}": v for p, sel in (("old", ~new), ("new", new), ("h1", new & ~late), ("h2", late)) for k, v in Q.st(r, sel).items()}} for (f, g), r in alone(m, F).items()]); T.to_csv(Q.OUT / "grid_ind.csv", index=False); P = T.loc[T.groupby("family").old_t.idxmax()].copy(); P["pass"] = (P.new_p < .05 / 4) & (P.h1_avg > 0) & (P.h2_avg > 0)
    print(P[["family", "setting", "old_n", "old_win", "old_avg", "old_t", "new_n", "new_win", "new_avg", "new_gross", "new_pf", "new_t", "new_gt", "new_p", "pass"]].to_string(index=False)); print(len(T), "settings"); print(T.groupby("family")[["old_t", "old_gt", "new_t", "new_gt"]].agg(["median", "max"]).round(2).to_string())
    G = filters(trades(m), F); G.to_csv(Q.OUT / "filters_ind.csv", index=False); B = G.loc[G.groupby("strategy").old_z.idxmax()].copy(); B["p"] = norm.sf(B.new_z).round(4); B["pass"] = B.p < .05 / 3; print(B.T.to_string()); print(len(G), "filters")
    G["both"] = np.where(np.sign(G.old_z) == np.sign(G.new_z), G[["old_z", "new_z"]].abs().min(axis=1), 0); print(G.sort_values("both", ascending=False).head(8)[["strategy", "bars", "filter", "old_z", "new_z", "new_kept", "new_avg_kept", "new_avg_all"]].to_string()); print("old/new agreement", G.groupby("strategy")[["old_z", "new_z"]].corr().iloc[::2, 1].round(2).to_dict())
    json.dump({"alone": P.to_dict("records"), "filters": B.to_dict("records"), "n": [len(T), len(G)]}, open(Q.OUT / "indicators.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
