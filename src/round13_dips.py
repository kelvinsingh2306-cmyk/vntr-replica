"""Round 13c: is "buy the dip" a real edge? The round 12 checks on 108 neighbouring versions of the Connors rule (RSI length 2/3/4, trigger
5/10/15/20, exit average 3/5/10 days, trend filter 100/200 days or none), SPY and QQQ after the book (2009-26), costs 0.05% a side.
  luck      : same number of trades and same lengths, bought on random days that are also above the 200-day average (5,000 sets).
  market    : daily result after taking out the average return of days above the 200-day average (so plain rising prices earn nothing).
  PBO, White's Reality Check on that excess, deflated Sharpe counting all earlier trials.
Then: what happens when unrelated edges are run together (trend + dips + our A7)."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12 as Z  # noqa: E402
import round12_video as VD  # noqa: E402
import round13_etf as E  # noqa: E402

C = E.C
GRID = list(itertools.product((2, 3, 4), (5, 10, 15, 20), (3, 5, 10), (100, 200, 0))); TEXT = GRID.index((2, 10, 5, 200))
EXTRA = 2 * len(GRID) + 2 + 5 + 5 + 14 + 8      # both ETFs' grids, trend x2, dips x5, turn of month x5, futures 7 x 2 markets, target sweep


def state(p, n, th, ex, tr):
    d = p.diff(); a = 1 / n; u = d.clip(lower=0).ewm(alpha=a, adjust=False).mean(); v = (-d.clip(upper=0)).ewm(alpha=a, adjust=False).mean()
    rsi = (100 * u / (u + v)).to_numpy(); up = (p > p.rolling(tr).mean()).to_numpy() if tr else np.ones(len(p), bool); out = (p > p.rolling(ex).mean()).to_numpy(); h = 0; pos = np.zeros(len(p), int)
    for i in range(200, len(p)):
        h = 1 if (h == 0 and rsi[i] < th and up[i]) else (0 if h and out[i] else h); pos[i] = h
    return pd.Series(pos, p.index)


def main():
    P = E.load(); res = {"versions": len(GRID), "trials_total": Z.TRIALS + EXTRA}
    for c in ("SPY", "QQQ"):
        p = P[c].dropna(); r = p.pct_change(); above = (p > p.rolling(200).mean()).shift(1, fill_value=False); post = p.index >= "2009-01-01"
        base = r[above & post].mean(); M, X, tr, use = [], [], [], []
        for g in GRID:
            pos = state(p, *g); held = pos.shift(1, fill_value=0); cost = pos.diff().abs().shift(1).fillna(0) * C
            t = E.trades(pos, p); t = t[t.index >= "2009-01-01"] if len(t) else t
            if len(t) < 20:
                continue          # too few trades to judge
            use.append(g); M.append((held * r - cost)[post]); X.append((held * (r - base) - cost)[post]); tr.append(E.ts(t))
        M, X = (np.column_stack([x.fillna(0) for x in q]) for q in (M, X)); k = use.index(GRID[TEXT]); sr, sx = VD.sharpe(M), VD.sharpe(X); o = {"versions": len(use), "textbook": tr[k], "sharpe": float(sr[k]), "rank": int((sr > sr[k]).sum() + 1)}
        o["best"] = {"rule": use[int(sr.argmax())], **tr[int(sr.argmax())]}; o["share_profitable"] = float((M.sum(0) > 0).mean()); o["share_beating_market_drift"] = float((X.sum(0) > 0).mean())
        o["win_range"] = [min(t["win"] for t in tr), float(np.median([t["win"] for t in tr])), max(t["win"] for t in tr)]
        o["pbo"] = VD.pbo(M, "sharpe")[0]["pbo"]; o["pbo_excess"] = VD.pbo(X, "sharpe")[0]["pbo"]
        o["reality_p_excess"] = VD.reality_check(X, k, studentized=True)[0]["p"]
        for n, x, s in (("raw", M, sr), ("excess", X, sx)):
            h, q = Z.dsr(x[:, k], float(s.std()), res["trials_total"]); o[f"dsr_{n}"] = {"luck_sharpe": h, "sharpe": float(s[k]), "prob": q}
        # luck: same lengths, random entries above the 200-day average, 2009-26
        pos = state(p, 2, 10, 5, 200); px = p.to_numpy(); q = pos[post]; en = [i for i in np.flatnonzero((pos == 1) & (pos.shift(1, fill_value=0) == 0)) if p.index[i] >= pd.Timestamp("2009-01-01")]
        z = pos.to_numpy(); ln = np.array([next((j - i for j in range(i, len(z)) if z[j] == 0), 0) for i in en]); en = np.array(en)[ln > 0]; ln = ln[ln > 0]
        ok = np.flatnonzero((p > p.rolling(200).mean()).to_numpy() & post); ok = ok[ok < len(px) - ln.max() - 1]; rng = np.random.default_rng(3); e = rng.choice(ok, (5000, len(ln)))
        y = px[e + ln] / px[e] - 1 - 2 * C; real = px[en + ln] / px[en] - 1 - 2 * C
        o["luck"] = {"real_avg": float(real.mean()), "random_avg": float(y.mean()), "random_win": float((y > 0).mean()), "real_win": float((real > 0).mean()), "p_avg": float((y.mean(1) >= real.mean()).mean()), "p_win": float(((y > 0).mean(1) >= (real > 0).mean()).mean()), "avg_days": float(ln.mean()), "worst": float(real.min())}
        o["years"] = {int(k): round(float(v), 3) for k, v in pd.Series(M[:, k], p.index[post]).groupby(p.index[post].year).sum().items()}
        res[c] = o
    # together
    D = pd.read_csv(E.ROOT / "data" / "round13_daily.csv", index_col=0, parse_dates=True); m = Z.market(); a, _ = Z.in_r(m, Z.rules(m)["A7"]); a = pd.Series(np.nan_to_num(a), pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize())
    B = pd.DataFrame({"trend": D["trend long-only"], "dips": (D["dips SPY"] + D["dips QQQ"]) / 2, "A7": a}).loc["2010-06-01":].fillna(0); B = B[B.index.isin(D.index)]
    S = lambda x: float(x.mean() / x.std() * 252 ** .5); res["together"] = {}
    for n, w in (("2010-18", slice(None, "2018-12-31")), ("2019-26", slice("2019-01-01", None))):
        b = B[w]; u = b / b.std(); res["together"][n] = {**{k: S(b[k]) for k in b}, "trend+dips": S(u["trend"] + u["dips"]), "all three": S(u.sum(axis=1)), "corr": b.corr().round(2).to_dict()}
    json.dump(res, open(E.OUTD / "dips.json", "w"), indent=1, default=float); print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
