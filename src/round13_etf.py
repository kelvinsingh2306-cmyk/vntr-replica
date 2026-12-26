"""Round 13a: published edges that need multi-day holding, on Yahoo ETF prices with dividends (free). One textbook setting
each, no tuning. Trend: hold an ETF only while its own past 12-month return is above zero, each sized to
equal volatility (60-day), monthly, 15 ETFs across stocks, bonds, metals, energy, crops, currencies; long-only and long/short.
Dip buying (Connors): 2-day RSI under 10 while above the 200-day average, buy that close, sell the first close above the 5-day average.
Turn of month: hold from the close two days before month end to the close of day +3. Costs 0.05% a side."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUTD = ROOT / "results" / "round13"; OUTD.mkdir(exist_ok=True)
F = ROOT / "data" / "etf_daily.csv"
T15 = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "SLV", "USO", "DBA", "DBB", "FXE", "FXY"]
C = 0.0005


def load():
    if not F.exists():
        import yfinance as yf
        d = yf.download(T15, start="1993-01-01", auto_adjust=True, progress=False)["Close"]; d.to_csv(F)
    return pd.read_csv(F, index_col=0, parse_dates=True).loc[:"2026-12-24"]


def st(r):
    r = r.dropna(); e = (1 + r).cumprod()
    return {"from": str(r.index[0].date()), "cagr": round(float(e.iloc[-1] ** (252 / len(r)) - 1), 3), "vol": round(float(r.std() * 252 ** .5), 3), "sharpe": round(float(r.mean() / r.std() * 252 ** .5), 2),
            "worst_dip": round(float((e / e.cummax() - 1).min()), 3)}


def trades(pos, px):
    """Trade returns from a 0/1 series known at each close and applied from that close."""
    p = pos.astype(int); en = p[(p == 1) & (p.shift(1, fill_value=0) == 0)].index; out = []
    for e in en:
        x = p[e:][p[e:] == 0].index
        if len(x):
            out.append((e, px[x[0]] / px[e] - 1 - 2 * C))
    return pd.Series(dict(out))


def ts(t):
    w, l = t[t > 0], t[t <= 0]
    return {"trades": len(t), "win": round(float((t > 0).mean()), 3), "avg_win": round(float(w.mean()), 4), "avg_loss": round(float(l.mean()), 4), "avg": round(float(t.mean()), 4), "pf": round(float(w.sum() / -l.sum()), 2),
            "t": round(float(t.mean() / t.std() * len(t) ** .5), 2)}


def main():
    P = load(); R = P.pct_change(fill_method=None); out = {}
    daily = {}; vol = R.rolling(60).std() * 252 ** .5; me = P.groupby([P.index.year, P.index.month]).tail(1).index[:-1]
    for name, short in (("trend long-only", 0), ("trend long/short", -1)):
        mom = P / P.shift(252) - 1; sig = np.where(mom > 0, 1, short); sig = pd.DataFrame(sig, P.index, P.columns).where(mom.notna())
        w = (sig * .10 / vol).clip(-1, 1).loc[me]; n = w.notna().sum(1); w = w.div(n, axis=0).mul(2.0)   # about 10% book volatility before diversification
        g = w.abs().sum(1); w = w.div(np.maximum(g, 1), axis=0)       # never more than 100% invested
        W = w.reindex(P.index).ffill().shift(1); r = (W * R).sum(1) - (W.fillna(0).diff().abs().sum(1) * C); r = r["2007-01-01":]
        daily[name] = r
        # trades = runs of an unchanged signal per ETF
        tr = []
        for c in P:
            s = sig[c].loc[me].dropna(); s = s["2007-01-01":]; k = (s != s.shift()).cumsum()
            for _, q in s.groupby(k):
                if q.iloc[0] == 0:
                    continue
                a = q.index[0]; j = me.get_loc(q.index[-1]) + 1; b = me[min(j, len(me) - 1)]
                if b > a:
                    tr.append((P.loc[b, c] / P.loc[a, c] - 1) * q.iloc[0] - 2 * C)
        out[name] = {"all": st(r), "2007-12": st(r[:"2012-12-31"]), "2013-26 (after the famous 2012 paper)": st(r["2013-01-01":]), "2019-26": st(r["2019-01-01":]), "trades": ts(pd.Series(tr)),
                     "years": {int(y): round(float((1 + q).prod() - 1), 3) for y, q in r.groupby(r.index.year)}}
    out["SPY buy and hold 2007-26"] = st(R["SPY"]["2007-01-01":]); out["QQQ buy and hold 2007-26"] = st(R["QQQ"]["2007-01-01":])
    for c in ("SPY", "QQQ", "IWM", "EFA", "EEM"):
        p = P[c].dropna(); d = p.diff(); u = d.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); v = (-d.clip(upper=0)).ewm(alpha=.5, adjust=False).mean(); rsi = 100 * u / (u + v)
        up = p > p.rolling(200).mean(); s5 = p.rolling(5).mean(); pos = np.zeros(len(p), int); h = 0
        for i in range(200, len(p)):
            h = 1 if (h == 0 and rsi.iloc[i] < 10 and up.iloc[i]) else (0 if h and p.iloc[i] > s5.iloc[i] else h); pos[i] = h
        pos = pd.Series(pos, p.index); t = trades(pos, p); dr = pos.shift(1) * p.pct_change() - pos.diff().abs().shift(1).fillna(0) * C; daily[f"dips {c}"] = dr
        out[f"dip buying {c}"] = {"before 2009 (book)": ts(t[:"2008-12-31"]), "2009-26 (after the book)": ts(t["2009-01-01":]), "2019-26": ts(t["2019-01-01":]), "book2009_26": st(dr["2009-01-01":]), "in_market": round(float(pos["2009-01-01":].mean()), 2)}
        g = p.groupby([p.index.year, p.index.month]); left = g.cumcount(ascending=False); day = g.cumcount() + 1
        tm = ((left <= 1) | (day <= 2)).astype(int); tm.iloc[-5:] = 0; t = trades(tm, p); dd = p.pct_change(); inn = dd[tm.shift(1) == 1]; oo = dd[tm.shift(1) == 0]
        out[f"turn of month {c}"] = {"to 2008 (paper)": ts(t[:"2008-12-31"]), "2009-26": ts(t["2009-01-01":]), "2019-26": ts(t["2019-01-01":]), "avg_day_in_vs_other_2009_26_bp": [round(float(q["2009-01-01":].mean() * 1e4), 1) for q in (inn, oo)]}
    pd.DataFrame(daily).to_csv(ROOT / "data" / "round13_daily.csv")
    json.dump(out, open(OUTD / "etf.json", "w"), indent=1)
    for a, b in out.items():
        print(a); [print("   ", k, v) for k, v in b.items()]


if __name__ == "__main__":
    main()
