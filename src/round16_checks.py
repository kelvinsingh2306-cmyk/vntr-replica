"""Round 16c: is the Nasdaq night breakout (N) real enough to paper trade? Overlap with the older rules, its neighbours, doubled costs, sides, and a
replay on the 1-minute data bought in earlier rounds (a different download, minute-by-minute stops). Run: python round16_checks.py"""
import itertools
import json

import numpy as np
import pandas as pd

import round12_data as X12
import round14 as F
import round16 as R
from round16_prop import RULE


def minute_replay():
    """The same rule on 1-minute bars, in dollars per MNQ at today's size: list of (day, result)."""
    d = X12._full(X12.DATA / "NQ_1m_full.parquet"); t = d.index.tz_convert("America/New_York"); mins = (t.hour * 60 + t.minute - 1080) % 1440; day = pd.DatetimeIndex((t + pd.Timedelta(hours=6)).tz_localize(None)).normalize()
    m = R.load("NQ"); trend = pd.Series(np.where(m["ok"], R.lag(m, 20), 0), m["idx"]); atr = pd.Series(m["atr"], m["idx"]); out = {}
    H, L, C, O = (d[c].to_numpy() for c in ("High", "Low", "Close", "Open")); mins = np.asarray(mins)
    for k, ix in pd.Series(np.arange(len(d))).groupby(day.to_numpy()):
        i = ix.to_numpy(); i = i[mins[i] < 1320]; q = mins[i]; k = pd.Timestamp(k)
        if not trend.get(k, 0) or not (q < 900).any():
            continue
        r = i[q < 900]; hi, lo = H[r].max(), L[r].min(); w = hi - lo
        for h in (960, 1020, 1080, 1140):
            b = i[(q >= h - 60) & (q < h)]
            s = 0 if not len(b) else 1 if C[b[-1]] > hi else -1 if C[b[-1]] < lo else 0
            if s:
                break
        if s * trend[k] <= 0 or w <= 0:
            continue
        e = C[b[-1]]; st, tg = e - s * .5 * w, e + s * 2 * w; x = None
        for j in i[q >= h]:
            if (L[j] <= st) if s > 0 else (H[j] >= st):
                x = min(st, O[j]) if s > 0 else max(st, O[j]); break
            if (H[j] >= tg) if s > 0 else (L[j] <= tg):
                x = tg; break
        x = C[i[-1]] if x is None else x; out[k] = ((x - e) * s / atr[k] - m["cost"]) * m["usd"]
    return pd.Series(out)


def main():
    m = R.load("NQ"); idx = m["idx"]; per = {"2010-18": R.OLD, "2019-26": R.NEW, "last12": R.LAST}; out = {}; usd = lambda r: pd.Series(np.nan_to_num(r[:, 0]) * m["usd"], idx); N = usd(R.breakout(m, *RULE))
    def show(x):
        r = {}
        for q, p in per.items():
            y = x[p[0]:p[1]]; z = y[y != 0]; r[q] = {"trades": len(z), "win": round(float((z > 0).mean()), 3), "avg": round(float(z.mean()), 1), "net": round(float(z.sum())), "pf": round(float(z[z > 0].sum() / -z[z < 0].sum()), 2), "t": R.stat(y.to_numpy())["t"]}
        return r
    out["N"] = show(N); out["N doubled costs"] = show(usd(R.breakout({**m, "cost": 2 * m["cost"]}, *RULE))); rep = minute_replay(); out["N on 1-minute bars"] = show(rep)
    both = pd.concat([N[N != 0], rep], axis=1, keys=["h", "m"]); out["replay"] = {"both": int(both.notna().all(axis=1).sum()), "only_hourly": int(both.m.isna().sum()), "only_minute": int(both.h.isna().sum()), "median_gap_usd": round(float((both.h - both.m).abs().median()), 2), "gap_over_25usd": int(((both.h - both.m).abs() > 25).sum())}
    nb = [(g, show(usd(R.breakout(m, *g)))) for g in itertools.product(*R.FAM["breakout"][1])]
    out["neighbours"] = {q: {"profitable": sum(v[q]["net"] > 0 for _, v in nb), "of": len(nb), "median_pf": float(np.median([v[q]["pf"] for _, v in nb])), "rank_of_N": 1 + sum(v[q]["t"] > out["N"][q]["t"] for _, v in nb)} for q in per}
    _, _, U = F.intraday(); P = pd.DataFrame({**{k: v["pnl"] for k, v in U.items()}, "N": N}).dropna(); out["corr_all_days_2019_26"] = P["2019":].corr()["N"].round(2).to_dict()
    out["same_day_share"] = {k: round(float(((P[k] != 0) & (P["N"] != 0))["2019":].sum() / (P["N"] != 0)["2019":].sum()), 2) for k in U}
    json.dump(out, open(R.OUT / "checks.json", "w"), indent=1); print(json.dumps(out, indent=0))


if __name__ == "__main__":
    main()
