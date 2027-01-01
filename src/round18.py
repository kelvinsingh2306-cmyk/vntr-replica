"""Round 18: edges with a structural reason (someone pays a premium, or someone is forced to trade). WRITTEN DOWN BEFORE ANY RESULT WAS SEEN.

One published rule per family, no tuning. "Exam" = years after the paper's own data. Neighbours are only a robustness check and are never picked from.
 1 month-end bonds   Hartley & Schwarz (data to 2018): index funds must buy longer bonds at month end. Long ZN over the last 3 trading days. Exam 2019-26.
 2 short volatility  VIX insurance premium: short VIXY at half size while VIX < VIX3M, else cash. Exam 2015-26 (holds the Feb 2018 crash).
 3 put writing       Cboe PUT index against the S&P 500 with dividends. Exam 2008-26.
 4 currency fixes    Krohn, Mueller, Whelan (data to 2019): foreign currency sold before the fixes, bought back after. Short 6E/6B 03:00-08:00 and long 11:00-16:00 New York;
                     short 6J/6A 18:00-20:00 and long 21:00-02:00 (Tokyo fix). Exam 2020-26.
 5 vol targeting     Moreira & Muir (data to 2015): SPY weight = 15% / last month's volatility, at most 1.5. Exam 2016-26.
 6 expiry week       Stivers & Sun (data to 2010): market makers unwind hedges. Long SPY from the Friday before to the third Friday. Exam 2011-26.
 7 stock+bond trend  Pitkajarvi et al. (data to 2016): hold SPY only while 12-month excess returns of stocks AND bonds (IEF) are above zero. Exam 2017-26.
 8 futures trend     Moskowitz et al. (2012): 19 markets, long/short, average of the 21, 63 and 252-day direction, equal risk, 10% volatility goal. Exam 2013-26.
 9 pairs             Gatev et al. (2006): closest 20 ETF pairs of the past year, open at 2 sigma, close at 0, trade for 6 months. Exam 2007-26.
10 sector reversal   Short-term liquidity premium: each week long the 3 worst, short the 3 best of 9 US sectors. Exam 2011-26.
11 bond carry        Koijen et al. (data to 2012): hold IEF while the 10-year yield is above the 3-month yield. Exam 2013-26.
Bar: one-sided p < 0.05 / 11 = 0.0045 in the exam, on the return that stocks (SPY) and bonds (IEF) do not explain, after costs.
Mix: every family with Sharpe > 0.3 BEFORE its exam gets equal risk; the mix is then judged on 2019-26."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "results" / "round18"; H = ROOT / "data" / "hourly"; C = .0005
FUT = "ES NQ YM RTY GC SI HG CL NG 6E 6J 6B 6A 6C ZN ZB ZC ZS ZW".split()
# one-way cost as a share of price: half a tick-wide spread to one tick plus micro/mini fees (round 16 costs are of this order)
COST = dict(ES=.00008, NQ=.00006, YM=.00008, RTY=.00012, GC=.00010, SI=.00022, HG=.00025, CL=.00030, NG=.00070, **{"6E": .00006, "6J": .00008, "6B": .00009, "6A": .00012, "6C": .00010}, ZN=.00009, ZB=.00016, ZC=.00060, ZS=.00035, ZW=.00060)
SECT = "XLB XLE XLF XLI XLK XLP XLU XLV XLY".split(); CTRY = "EWA EWC EWG EWH EWJ EWL EWP EWQ EWU EWS EWW EWY EWT EWZ EWI EWN EWD".split(); MISC = "SPY QQQ IWM DIA MDY EFA EEM GLD SLV GDX USO XOP OIH XME KRE KBE XHB XRT SMH IBB IYR VNQ TLT IEF LQD HYG".split()


def prices():
    f = ROOT / "data" / "round18_close.csv"
    if not f.exists():
        import yfinance as yf
        d = yf.download(sorted(set(SECT + CTRY + MISC + ["VIXY", "^VIX", "^VIX3M", "^PUT", "^SP500TR", "^TNX", "^IRX"])), start="1990-01-01", auto_adjust=True, progress=False)["Close"]; d.to_csv(f)
    d = pd.read_csv(f, index_col=0, parse_dates=True)[:"2026-12-31"]; return d[d["^SP500TR"].notna()]


def fut(s):
    """Hourly percent moves without roll jumps, and hour in New York."""
    d = pd.read_parquet(H / f"{s}.parquet"); d = d[~d.index.duplicated()].sort_index()
    if s[0] == "6":
        d = d["2015-11-20":]
    pc = d.close.shift(); same = d.instrument_id == d.instrument_id.shift(); r = pd.Series(np.where(same, d.close / pc - 1, d.close / d.open - 1), d.index).fillna(0); o = pd.Series(np.where(same, d.open / pc - 1, 0), d.index).fillna(0)
    t = d.index.tz_convert("America/New_York"); return pd.DataFrame({"r": r, "gap": o, "h": t.hour, "day": (t + pd.Timedelta(hours=8)).tz_localize(None).normalize()}, d.index)   # day: 16:00 to 16:00


def fday(s):
    d = fut(s); d = d[d.day.dt.dayofweek < 5]; return d.groupby("day").r.apply(lambda x: (1 + x).prod() - 1)


def window(s, a, b, side):
    """Return of holding from hour a to hour b (New York) each day; b excluded; net of a round trip."""
    d = fut(s); off = lambda h: (h - 18) % 24; k = off(d.h); d = d[(k >= off(a)) & (k < off(b))]; key = (d.index.tz_convert("America/New_York") + pd.Timedelta(hours=6)).tz_localize(None).normalize(); g = d.groupby(key)
    x = g.r.apply(lambda q: (1 + q).prod() - 1) - g.gap.first(); n = g.size(); x = x[(n >= (off(b) - off(a)) - 1) & (x.index.dayofweek < 5)]; return side * x - 2 * COST[s]


def left(ix):
    return pd.Series(1, ix).groupby([ix.year, ix.month]).cumcount(ascending=False)


def third_friday(ix):
    f = pd.DatetimeIndex([d for d in pd.date_range(ix[0], ix[-1] + pd.Timedelta(days=31), freq="W-FRI") if 15 <= d.day <= 21]); w = ix.to_period("W-FRI").end_time.normalize(); return pd.Series(w.isin(f), ix)


def sh(x):
    x = x.dropna(); return round(float(x.mean() / x.std() * 252 ** .5), 2) if len(x) > 50 and x.std() else None


def judge(r, a, b, S, B):
    """Net daily excess returns r on [a, b): Sharpe, yearly return, worst drop, and alpha against SPY and IEF with HAC t."""
    import statsmodels.api as sm
    x = r[a:b].dropna(); e = (1 + x).cumprod(); j = pd.concat([x, S, B], axis=1, keys=list("rsb")).dropna(); m = sm.OLS(j.r, sm.add_constant(j[["s", "b"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 10}); t = m.tvalues["const"]
    return {"from": str(x.index[0].date()), "to": str(x.index[-1].date()), "sharpe": sh(x), "year%": round(x.mean() * 25200, 1), "vol%": round(x.std() * 25200 / 252 ** .5, 1), "drop%": round(float((e / e.cummax() - 1).min()) * 100, 1), "worst_day%": round(x.min() * 100, 1),
            "alpha%": round(m.params["const"] * 25200, 1), "t": round(float(t), 2), "p": round(float(1 - stats.norm.cdf(t)), 4), "beta_spy": round(m.params["s"], 2), "years_up": f"{(x.groupby(x.index.year).sum() > 0).sum()}/{x.index.year.nunique()}"}


def pairs(P, n=20, z=2.0, cost=C):
    P = P[[c for c in P if not c.startswith("^") and c != "VIXY"]]; out = []; starts = pd.date_range("2003-01-01", "2026-07-01", freq="6MS")
    for s in starts:
        f, t = P[s - pd.DateOffset(years=1):s - pd.Timedelta(days=1)], P[s:s + pd.DateOffset(months=6) - pd.Timedelta(days=1)]; f = f.dropna(axis=1); t = t[f.columns].ffill(); N = f / f.iloc[0]; q = {}
        for a, b in itertools.combinations(f.columns, 2):
            d = N[a] - N[b]; q[(a, b)] = ((d ** 2).sum(), d.std())
        top = sorted(q, key=lambda k: q[k][0])[:n]; T = t / f.iloc[0]; R = t.pct_change(fill_method=None).fillna(0); tot = 0
        for a, b in top:
            d = (T[a] - T[b]).to_numpy(); sd = q[(a, b)][1]; pos = np.zeros(len(d)); h = 0
            for i in range(len(d)):
                if h == 0 and abs(d[i]) > z * sd: h = -np.sign(d[i])
                elif h and d[i] * h >= 0: h = 0
                pos[i] = h if i < len(d) - 1 else 0
            p = pd.Series(pos, t.index); tot = tot + p.shift(1).fillna(0) * (R[a] - R[b]) - p.diff().abs().fillna(p.abs()) * 2 * cost
        out.append(tot / n)
    return pd.concat(out)


def main():
    P = prices(); R = P.pct_change(fill_method=None); rf = (P["^IRX"].ffill() / 100 / 252).shift(1); ix = P.index; S = R["SPY"] - rf; B = R["IEF"] - rf; F = {}; N = {}
    fd = {s: fday(s) for s in FUT}; zn = fd["ZN"]
    def mend(r, k, c): r = r[:"2026-11-30"] if r.index[-1] < pd.Timestamp("2026-12-30") else r; on = (left(r.index) < k); return r.where(on, 0) - 2 * c * (left(r.index) == 0)
    F["1 month-end bonds"] = (mend(zn, 3, COST["ZN"]), "2019"); N["1 month-end bonds"] = {**{f"{s} last {k}": mend(fd[s], k, COST[s]) for s in ("ZN", "ZB") for k in (2, 3, 4, 5)}, **{f"{s} last {k}": mend(R[s].dropna() - rf, k, C) for s in ("IEF", "TLT") for k in (3, 5)}}
    def vol(cut, lag=1, size=.5): g = (P["^VIX"] / P["^VIX3M"] < cut).astype(float).where(P["^VIX3M"].notna()); w = -size * g.shift(lag); return (w * (R["VIXY"] - rf) - w.diff().abs() * .001).where(R["VIXY"].notna())
    F["2 short volatility"] = (vol(1.0), "2015"); N["2 short volatility"] = {f"cut {c} lag {l}": vol(c, l) for c in (.9, .95, 1.0, 9) for l in (1, 2)}
    F["3 put writing"] = (R["^PUT"] - rf - .002 / 252, "2008"); N["3 put writing"] = {}
    w = {(s, t): window(s, a, b, k) for s, legs in (("6E", ((3, 8, -1), (11, 16, 1))), ("6B", ((3, 8, -1), (11, 16, 1))), ("6J", ((18, 20, -1), (21, 2, 1))), ("6A", ((18, 20, -1), (21, 2, 1)))) for t, (a, b, k) in zip(("before", "after"), legs)}
    F["4 currency fixes"] = (sum(v.reindex(zn.index).fillna(0) for v in w.values())["2015-11-23":] / 4, "2020"); N["4 currency fixes"] = {f"{s} {t} fix": v for (s, t), v in w.items()}; gross = sum((v + 2 * COST[s]).reindex(zn.index).fillna(0) for (s, _), v in w.items())["2015-11-23":] / 4; N["4 currency fixes"]["all, before costs"] = gross
    def vt(n, cap=1.5): w = (.15 / (R["SPY"].rolling(n).std() * 252 ** .5)).clip(upper=cap); last = left(ix) == 0; w = w.where(last).ffill().shift(1); return w * S - w.diff().abs() * C
    F["5 vol targeting"] = (vt(21), "2016"); N["5 vol targeting"] = {f"{n} days cap {c}": vt(n, c) for n in (10, 21, 63) for c in (1.0, 1.5)}
    op = third_friday(ix); pos = op.astype(float); F["6 expiry week"] = (pos * S - 2 * C * (pos.diff() == 1), "2011"); wk = pos.shift(5, fill_value=0); N["6 expiry week"] = {"week after (paper: weak)": wk * S - 2 * C * (wk.diff() == 1), "QQQ": pos * (R["QQQ"] - rf) - 2 * C * (pos.diff() == 1)}
    def xm(m): ex = lambda s: (1 + s).rolling(m * 21).apply(np.prod, raw=True) - 1; g = ((ex(S) > 0) & (ex(B) > 0)).astype(float).where(ex(B).notna()); g = g.where(left(ix) == 0).ffill().shift(1); return g * S - g.diff().abs() * C
    F["7 stock+bond trend"] = (xm(12), "2017"); N["7 stock+bond trend"] = {f"{m} months": xm(m) for m in (3, 6, 9, 12)}
    D = pd.DataFrame(fd)["2010-06-08":]; D = D[D["ES"].notna()]; L = (1 + D.fillna(0)).cumprod().where(D.notna())
    def tr(hs, gross=False):
        sg = sum(np.sign(L / L.shift(h) - 1) for h in hs) / len(hs); v = D.rolling(60, min_periods=40).std() * 252 ** .5; w = sg / v; n = w.notna().sum(axis=1); w = w.div(n, axis=0) * .10; raw = (w.shift(1) * D).sum(axis=1); k = (.10 / (raw.rolling(250, min_periods=120).std() * 252 ** .5)).clip(upper=4).shift(1); W = w.mul(k, axis=0); W = W.where(pd.Series(W.index.dayofweek == 4, W.index)).ffill(limit=8)
        x = (W.shift(1) * D).sum(axis=1) - (0 if gross else (W.diff().abs() * pd.Series(COST)).sum(axis=1)); return x["2011-12-01":]
    F["8 futures trend"] = (tr((21, 63, 252)), "2013"); N["8 futures trend"] = {str(h): tr(h) for h in ((21,), (63,), (126,), (252,), (63, 126, 252))}
    F["9 pairs"] = (pairs(P), "2007"); N["9 pairs"] = {"before costs": pairs(P, cost=0), "1.5 sigma": pairs(P, z=1.5), "5 pairs": pairs(P, n=5)}
    wkend = pd.Series(ix.to_period("W-FRI"), ix); last = wkend != wkend.shift(-1); X = R[SECT]
    def rev(k, c=C): m = P[SECT] / P[SECT].shift(5) - 1; rk = m.rank(axis=1); w = ((rk <= k).astype(float) - (rk > 9 - k)) / k / 2; w = w.where(last).ffill().shift(1); return (w * X).sum(axis=1).where(X.notna().all(axis=1)) - w.diff().abs().sum(axis=1) * c
    F["10 sector reversal"] = (rev(3), "2011"); N["10 sector reversal"] = {"before costs": rev(3, 0), "worst 1 / best 1": rev(1)}
    g = (P["^TNX"] > P["^IRX"]).astype(float).where(left(ix) == 0).ffill().shift(1); F["11 bond carry"] = (g * B - g.diff().abs() * C, "2013"); N["11 bond carry"] = {"always hold IEF": B, "TLT": g * (R["TLT"] - rf)}
    res = {}; rows = []
    for k, (r, y) in F.items():
        r = r.dropna(); pre = r[:str(int(y) - 1)]; res[k] = {"exam": judge(r, y, None, S, B), "sharpe_before": sh(pre), "last5": sh(r["2022":]), "neighbours": {n: judge(v.dropna(), y, None, S, B) for n, v in N[k].items()}}; rows.append({"family": k, "before": sh(pre), **res[k]["exam"], "2022-26": sh(r["2022":])})
    T = pd.DataFrame(rows); print(T.to_string(index=False)); print()
    for k in N:
        print(k, {n: (v["sharpe"], v["alpha%"], v["t"]) for n, v in res[k]["neighbours"].items()})
    print("SPY", judge(S, "2019", None, S * 0 + np.random.default_rng(0).normal(0, 1e-9, len(S)), B)["sharpe"]); A = pd.DataFrame({k: v[0] for k, v in F.items()}); A.to_csv(OUT / "daily.csv"); print(A["2019":].corr().round(2).to_string())
    pick = [k for k, (r, y) in F.items() if (sh(r.dropna()[:str(int(y) - 1)]) or 0) > .3]; V = A.rolling(120, min_periods=60).std().shift(1); W = (.10 / 252 ** .5 / V[pick]).clip(upper=6); mix = (W * A[pick]).sum(axis=1) / len(pick); res["mix"] = {"picked": pick, **judge(mix, "2019", None, S, B)}; print("MIX", res["mix"]); print("SPY excess 2019-26 sharpe", sh(S["2019":]))
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=str); T.to_csv(OUT / "main.csv", index=False)


if __name__ == "__main__":
    main()
