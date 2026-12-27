"""Round 16b: the night breakout on the markets where costs are small, alone and next to D, on real prop accounts (rules from round 14).

Why these: round 16 showed breakouts make money before costs on most markets, and costs eat all of it except where they are a tiny share of the daily
range. The rule is the breakout setting that was best over all markets before costs on 2010-18: range 18:00 to the market's active hour, first hourly close outside it
in the next four hours, 20-day trend agrees, stop half the range, target two ranges, out 16:00. No setting is chosen per market.
The cheap markets with a stop that fits a 50K account are Nasdaq (MNQ) and gold (MGC). This second step was designed after round 16's exam was seen,
so it is a lead to follow on paper, not a clean pass.
Coin flip = the same trades with the average profit taken out. Half edge = half of the average profit taken out.
Run: python round16_prop.py"""
import json

import numpy as np
import pandas as pd

import round14 as F
import round16 as R

RULE = ("night", .5, 2.0, True)
CONTRACT = {"NQ": "N", "GC": "G"}
ACCOUNTS = ["Lucid Daily 50K", "Lucid Flex 50K", "Tradeify Growth Gauntlet 50K", "Topstep Standard 50K", "Lucid Flex 100K", "Tradeify Growth Gauntlet 100K"]
MIX = {"D": "D", "N": "N", "G": "G", "D+N": "DN", "D+G": "DG", "N+G": "NG", "D+N+G": "DNG"}


def dollars():
    _, _, U = F.intraday(); X = {"D": U["D"]}
    for s, k in CONTRACT.items():
        m = R.load(s); X[k] = pd.DataFrame(np.nan_to_num(R.breakout(m, *RULE)) * m["usd"], m["idx"], ["pnl", "worst", "best"])
    idx = X["D"].index
    return {k: v.reindex(idx).fillna(0) for k, v in X.items()}


def demean(d, share):
    """Take a share of the average profit per trade out of one strategy, over the period given."""
    on = (d["pnl"] != 0) | (d["worst"] != 0); s = d.loc[on, "pnl"].mean() * share; e = d.copy(); e.loc[on, "pnl"] -= s
    e.loc[on, "worst"] = np.minimum(e.loc[on, "worst"] - max(s, 0), np.minimum(e.loc[on, "pnl"], 0)); e.loc[on, "best"] = np.maximum(e.loc[on, "best"] - max(s, 0), np.maximum(e.loc[on, "pnl"], 0)); return e


def main():
    X = dollars(); out = {"rule": str(RULE), "stats": {}, "corr": {}, "costs": {}, "sims": []}; per = {"2010-18": R.OLD, "2019-26": R.NEW, "2023-26": ("2023-01-01", "2026-12-31"), "last12": R.LAST}
    for k, ks in MIX.items():
        s = sum(X[c]["pnl"] for c in ks); out["stats"][k] = {}
        for q, p in per.items():
            x = s[p[0]:p[1]]; y = x[x != 0]; c = x.cumsum(); out["stats"][k][q] = {"days": len(y), "win": round(float((y > 0).mean()), 3), "avg": round(float(y.mean()), 1), "net": round(float(x.sum())), "pf": round(float(y[y > 0].sum() / -y[y < 0].sum()), 2), "worst_dip": round(float((c - c.cummax()).min())), **R.stat(x.to_numpy())}
        print(k, out["stats"][k])
    P = pd.DataFrame({k: v["pnl"] for k, v in X.items()})[R.NEW[0]:]; out["corr"] = P.corr().round(2).to_dict(); print(out["corr"])
    out["years"] = {k: v["pnl"].groupby(v.index.year).sum().round().astype(int).to_dict() for k, v in X.items()}; print(out["years"])
    acc = {a["name"]: a for a in F.FIRMS}
    for name in ACCOUNTS:
        for k, ks in MIX.items():
            for size in (1, 2) if "50K" in name else (1, 2, 3):
                r = {"account": name, "mix": k, "size": size}
                for q, p in (("2019-26", R.NEW), ("last12", R.LAST)):
                    for lab, sh in (("real", 0), ("half", .5), ("coin", 1.0)):
                        u = sum(demean(X[c][p[0]:p[1]], sh) for c in ks).to_numpy(); r[f"{q} {lab}"] = F.play(u, acc[name], size)
                out["sims"].append(r)
    json.dump(out, open(R.OUT / "prop.json", "w"), indent=1)
    for r in out["sims"]:
        g = lambda q: " / ".join(f"{r[q + ' ' + l]['pass']:.0%} ${r[q + ' ' + l]['value']}" for l in ("real", "half", "coin")); print(r["account"][:28].ljust(29), r["mix"].ljust(6), r["size"], "| 19-26", g("2019-26").ljust(38), "| 12m", g("last12").ljust(38), "| days to pass", r["2019-26 real"]["days"], "first pay", r["2019-26 real"]["first_pay_days"], "paid", r["2019-26 real"]["paid_share"])


if __name__ == "__main__":
    main()
