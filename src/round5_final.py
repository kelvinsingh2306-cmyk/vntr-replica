"""Round 5 final numbers and dashboard datasets for strategy A on Lucid 25K.
Versions: round-4 rule (A + wild-day skip), + 9:30-9:45 candle filter, + 150-point range cap.
Reads results/improve_a_grid.csv and improve_a_filters.csv (from improve_a.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import improve_a as I  # noqa: E402
import strategies as S  # noqa: E402
import zoo  # noqa: E402
from research_v2 import DISC_END  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
OUT = RES / "dashboard"


def streak(x):
    best = cur = 0
    for v in x:
        cur = 0 if v > 0 else cur + 1
        best = max(best, cur)
    return best


def main():
    D, F = zoo.prep()
    idx = D["idx"]; O, H, Lo, C = D["O"], D["H"], D["L"], D["C"]
    start12 = idx.max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    T0 = DISC_END + pd.Timedelta(days=1)
    prev_rng = np.r_[np.nan, (H[:, 30:].max(1) - Lo[:, 30:].min(1))[:-1]] / D["atr"]
    trend = np.where(~(prev_rng > 1.3), D["trend"], 0).astype(np.int64)
    ent, side, e, st, tg, lim = I._entries(O, H, Lo, C, 30, 45, 5, S.m(11), 0, 1.0, 2.0, trend, S.m(12))
    ex = np.full(D["nd"], 419, np.int64); side = np.where(ent < ex, side, 0)
    pts, mae, xi = I.exits_be(O, H, Lo, C, ent, side, e, st, tg, ex, lim, 0.0)
    risk = np.abs(e - st)
    drive = np.sign(C[:, 44] - O[:, 30])
    s_candle = np.where(drive * side > 0, side, 0)
    s_cap = np.where(risk <= 150, s_candle, 0)
    versions = [("r4", "Round 4 rule: A + wild-day skip", side),
                ("candle", "+ 9:30-9:45 candle must agree with the trend", s_candle),
                ("cap", "+ skip if the range is over 150 points (pick for Lucid 25K)", s_cap)]
    vrows, eq = [], {}
    for key, name, s in versions:
        d = I.to_daily(D, pts, mae, s, risk, qty=1)
        p = I.periods(d, start12)
        lt, l12 = zoo.lucid_score(d, T0), zoo.lucid_score(d, start12)
        x12 = d[(d.index >= start12) & (d.side != 0)]
        vrows.append({"key": key, "version": name,
                      "pf_2019_22": p["disc"]["pf"], "pf_2023_26": p["test"]["pf"], "pf_last12": p["last12"]["pf"],
                      "win_rate_2023_26": p["test"]["win_rate"], "win_rate_last12": p["last12"]["win_rate"],
                      "trades_last12": p["last12"]["trades"], "net_last12": p["last12"]["net"], "worst_dip_last12": p["last12"]["max_dd"],
                      "losing_streak_last12": streak(x12.pnl.to_numpy()), "median_risk_last12": round(float(x12.risk_usd.median())),
                      "lucid_pass_2023_26": lt["pass"], "lucid_days_2023_26": lt["median_days_to_pass"], "lucid_value_2023_26": lt["ev_per_eval"],
                      "lucid_pass_last12": l12["pass"], "lucid_value_last12": l12["ev_per_eval"]})
        eq[key] = d[d.index >= start12].pnl.cumsum()
    V = pd.DataFrame(vrows); print(V.T.to_string())
    E = pd.DataFrame(eq); E.index = E.index.strftime("%Y-%m-%d")
    erows = [{"key": dt, "date": dt, **{k: round(float(v)) for k, v in r.items()}} for dt, r in E.iterrows()]

    # size choices on the final rule
    zrows = []
    for zn, kw in [("1 micro", dict(qty=1)), ("2 micros", dict(qty=2)), ("3 micros", dict(qty=3)), ("risk $250 a trade", dict(risk_budget=250))]:
        d = I.to_daily(D, pts, mae, s_cap, risk, **kw)
        a, b, c = zoo.lucid_score(d[d.index <= DISC_END]), zoo.lucid_score(d, T0), zoo.lucid_score(d, start12)
        zrows.append({"key": zn, "size": zn, "value_2019_22": a["ev_per_eval"], "pass_2023_26": b["pass"], "value_2023_26": b["ev_per_eval"],
                      "pass_last12": c["pass"], "value_last12": c["ev_per_eval"]})
    Z = pd.DataFrame(zrows); print(Z.to_string())

    # how NQ's swings have grown: median stop distance in $ per MNQ, by year
    tr = side != 0
    ry = pd.Series(risk[tr] * zoo.MULT, index=idx[tr]).groupby(idx[tr].year).median()
    yrows = [{"key": str(y), "year": str(y), "median_risk": round(float(v))} for y, v in ry.items()]

    # what was tried (structure, one change at a time) and filters on the round-4 rule
    g = pd.read_csv(RES / "improve_a_grid.csv"); fx = pd.read_csv(RES / "improve_a_filters.csv")
    base = dict(entry="5-min close (current)", stop="1.0x range (current)", target="2R (current)", exit="16:00", breakeven="no")
    nice = {"entry": "Entry", "stop": "Stop", "target": "Target", "exit": "Exit time", "breakeven": "Move stop to entry"}
    trows = []
    for dim, opts in (("entry", I.ENTRY), ("stop", I.STOP), ("target", I.TARGET), ("exit", I.EXIT), ("breakeven", I.BE)):
        for o in opts:
            if o == base[dim]:
                continue
            q = dict(base); q[dim] = o
            r = g[(g.entry == q["entry"]) & (g.stop == q["stop"]) & (g.target == q["target"]) & (g.exit == q["exit"]) & (g.breakeven == q["breakeven"])].iloc[0]
            better = r.disc_pf > 1.452 + 0.02
            verdict = ("better on 2019-22 and after: kept" if better and r.test_pf > 1.489 else
                       "slightly better on 2019-22, worse after: not kept" if better else "not better on 2019-22")
            trows.append({"key": f"{dim}|{o}", "group": nice[dim], "change": o, "pf_2019_22": r.disc_pf, "pf_2023_26": r.test_pf, "pf_last12": r.last12_pf,
                          "win_rate_2023_26": r.test_win_rate, "net_2023_26": int(r.test_net),
                          "verdict": verdict})
    for _, r in fx[(fx.structure == "current rule") & (fx["filter"] != "no extra filter")].iterrows():
        if r["filter"].startswith("range not tiny") or r["filter"].startswith("range between"):
            continue
        trows.append({"key": f"filter|{r['filter']}", "group": "Extra filter", "change": r["filter"], "pf_2019_22": r.disc_pf, "pf_2023_26": r.test_pf,
                      "pf_last12": r.last12_pf, "win_rate_2023_26": r.test_win_rate, "net_2023_26": int(r.test_net),
                      "verdict": "passed 2019-22 test" if r.kept_on_2019_22 == "yes" else "not better on 2019-22"})
    T = pd.DataFrame(trows)
    T.loc[T.key == "filter|first 15 minutes moved with the trade", "verdict"] = "kept (best for Lucid on 2019-22)"
    T.loc[T.key == "filter|VIX 15 or higher", "verdict"] = "passed, but no Lucid gain on 2019-22"
    T.loc[T.key == "breakeven|at +1R", "verdict"] = "not better on 2019-22 (win rate falls to 41%)"

    out = {"r5_versions": V.to_dict("records"), "r5_equity": erows, "r5_sizing": Z.to_dict("records"),
           "r5_risk_by_year": yrows, "r5_tests": T.to_dict("records")}
    for k, v in out.items():
        json.dump(v, open(OUT / f"{k}.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    json.dump({"versions": V.to_dict("records"), "sizing": Z.to_dict("records"), "risk_by_year": yrows}, open(RES / "round5_final.json", "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return out


if __name__ == "__main__":
    main()
