"""Round 19e: twenty accounts at once, trading D and the bounce (Kelvin's question, 2027-01-01). Written before its results.
Firms cap accounts per person, so 20 = 5 Lucid Flex 50K + 5 Tradeify Growth Gauntlet 50K + 5 Tradeify Select Flex 50K + 5 Phidias Premium 50K (first run used MyFundedFutures Builder, which bars index futures overnight).
All accounts see the SAME days (same redraw), so they win and lose together. 'same' starts all on day one; 'spread' starts one per firm every 21 sessions.
The bounce is bought about a minute late ($15 a trade worse, measured on 1-minute data). Calm sizing (.10 / .05 / .05). An ended account is replaced. 1,500 redraws."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import round14 as F, round16 as R, round19_size as S, round19_plan as P
A = {**S.firms(), **P.accounts()}; SET = ["Lucid Flex 50K", "Tradeify Growth Gauntlet 50K", "Tradeify Select Flex 50K", "Phidias Premium 50K"]; YR = 252
B = S.bets(); w = B["Wn"]; on = (w.pnl != 0) | (w.worst != 0); w.loc[on, ["pnl", "worst", "best"]] -= 15


def cash(U, a, path, off=0):
    k = 20. if a["firm"] == "Lucid" else float(S.KMAX[a["size"]]); c, i = P.chains(U, path[:, off:], *F.pack(a), .1, .05, .05, k, 1e9, 2); o = np.zeros((len(path), path.shape[1] + 1)); o[:, off:] = c; return o, i


def show(t, i, y):
    c = t.cumsum(1); e = min(YR, c.shape[1] - 1); q = lambda x, p: round(float(np.quantile(x, p)))
    return dict(per_year=round(c[:, -1].mean() / y), y1_avg=round(c[:, e].mean()), y1_up=round(float((c[:, e] > 0).mean()), 2), y1_p10=q(c[:, e], .1), y1_med=q(c[:, e], .5), y1_p90=q(c[:, e], .9), up=round(float((c[:, -1] > 0).mean()), 2), p10=q(c[:, -1], .1), med=q(c[:, -1], .5), p90=q(c[:, -1], .9), hole=q(c.min(1), .1), evals_y=round(i[0] / y, 1), passed=round(i[1] / i[0], 2), pays_y=round(i[2] / y, 1))


def port(U, path, how, y):
    t = 0; n = np.zeros(3)
    for s in SET:
        for j in range(5 if how == "spread" else 1):
            m = 1 if how == "spread" else 5; c, i = cash(U, A[s], path, 21 * j); t = t + m * c; n += m * i.mean(0)
    return t, show(t, n, y)


if __name__ == "__main__":
    o = {}
    print("first fees", 5 * sum(A[s]["cost"]["fee"] for s in SET), {s: A[s]["cost"] for s in SET})
    for mx, ks in (("both", ["Wn", "D"]), ("breakout", ["D"]), ("bounce", ["Wn"])):
        for l, e in (("full", 1), ("half", .5), ("none", 0)):
            U = S.stack(B, ks, R.NEW, e); pa = P.boot(len(U), 3 * YR, 1500)
            if mx == "bounce":      # fix after the first run: alone it waits weeks for a signal, which the 15-idle-sessions rule read as a dead account. Count signal nights only (one year = its usual number).
                yr0 = 252; U = U[(U[:, 0, 3] > 0) & ((U[:, 0, 0] != 0) | (U[:, 0, 1] != 0))]; YR = round(len(U) / 1990 * 252); pa = P.boot(len(U), 3 * YR, 1500)
            for how in ("same", "spread") if mx == "both" else ("same",): o[f"{mx}|{l}|{how}"] = port(U, pa, how, 3)[1]; print(mx, l, how, o[f"{mx}|{l}|{how}"], flush=True)
            if mx == "both": c, i = cash(U, A[SET[0]], pa); o[f"one|{l}"] = show(c, i.mean(0), 3); print("one Lucid", l, o[f"one|{l}"])
    YR = 252; U = S.stack(B, ["Wn", "D"], R.NEW, 1); n = len(U)
    L = np.array([(lambda c: (c[-1] / ((n - s) / YR), c[YR], c.min()))(port(U, np.arange(s, n)[None], "same", 1)[0][0].cumsum()) for s in range(0, n - YR, 20)]); o["real"] = dict(per_year_2019=round(L[0, 0]), med=round(np.median(L[:, 0])), worst=round(L[:, 0].min()), y1_up=round((L[:, 1] > 0).mean(), 2), y1_worst=round(L[:, 1].min()), y1_best=round(L[:, 1].max()), hole=round(L[:, 2].min())); print("real order", o["real"])
    for lab, k in (("last 252 sessions", 252), ("last 378", 378)): t, r = port(U, np.arange(n - k, n)[None], "same", k / YR); print(lab, round(t.sum()), "lowest", round(t[0].cumsum().min()), r); o[lab] = r
    ix = B["D"][R.NEW[0]:R.NEW[1]].index; import pandas as pd
    t = port(U, np.arange(n)[None], "same", 1)[0][0][:-1]; o["by_year"] = pd.Series(t, ix).groupby(ix.year).sum().round().to_dict(); print("20 by year", o["by_year"])
    t = 5 * cash(U, A[SET[0]], np.arange(n)[None])[0][0][:-1]; o["by_year_5_lucid"] = pd.Series(t, ix).groupby(ix.year).sum().round().to_dict(); print("5 Lucid by year", o["by_year_5_lucid"], "low", t.cumsum().min())
    json.dump(o, open(S.OUT / "twenty.json", "w"), indent=1, default=float)
