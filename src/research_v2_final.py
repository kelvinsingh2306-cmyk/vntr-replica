"""Research round 2, step 2: combine the ideas that passed the discovery-only keep rule,
score the combination once on the 2023-2026 test period, check robustness, and size it
for a Topstep 150K account. Writes results/research_v2_final.json and results/v2_daily.csv."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_v2 import DISC_END, RES, build_days, features, hour_vol_avg, run, split_stats, by_year  # noqa: E402
from analytics import payout_sim, monte_carlo  # noqa: E402
from engine import stats  # noqa: E402


def apply_filters(d, F, trend_len=20, vix_min=15.0, trend=True):
    d = d.copy()
    ok = np.ones(len(d), dtype=bool)
    if trend:
        ok &= (d["side"].to_numpy() * F[f"trend_{trend_len}"].to_numpy()) > 0
    if vix_min:
        ok &= (F["vix"].to_numpy() >= vix_min)
    d.loc[~ok, ["pnl", "side", "qty"]] = 0
    return d


def main():
    days, O, H, L, C, V, df = build_days()
    F = features(days, O, H, L, C, V, df)
    close = pd.Series(C[:, -1], index=F.index)
    for n in (10, 20, 30, 50, 100, 200):
        F[f"trend_{n}"] = np.sign(close.shift(1) - close.shift(1).rolling(n).mean()).fillna(0)
    M = (O, H, L, C, V, hour_vol_avg(V), pd.DatetimeIndex(days))
    out = {}

    base = run(M, {})
    combos = {
        "Current rule (no filters)": base,
        "+ trade only with 20-day trend": apply_filters(base, F, vix_min=0),
        "+ trend + VIX at least 15": apply_filters(base, F),
        "+ trend + VIX + no entries after 1pm": apply_filters(run(M, {"last_entry": 240}), F),
    }
    rows = []
    for name, d in combos.items():
        s = split_stats(d)
        rows.append({"book": name, **{f"{k}_{m}": round(s[k][m], 2) for k in ("discovery", "test", "all")
                                       for m in ("net", "profit_factor", "trades", "per_trade", "max_dd", "sharpe", "win_rate")}})
        print(f"{name:40s} DISC net {s['discovery']['net']:>7,.0f} PF {s['discovery']['profit_factor']:.2f} | TEST net {s['test']['net']:>7,.0f} PF {s['test']['profit_factor']:.2f} trades {s['test']['trades']} maxDD {s['test']['max_dd']:,.0f} sharpe {s['test']['sharpe']:.2f}")
    out["combos"] = rows
    best = combos["+ trend + VIX at least 15"]
    out["years"] = {"base": by_year(base), "filtered": by_year(best)}
    for y in out["years"]["base"]:
        print(y, out["years"]["base"][y], out["years"]["filtered"].get(y))

    # robustness surface: trend length x VIX floor, net $/trade on DISCOVERY and TEST
    surf = []
    for n in (10, 20, 30, 50, 100, 200):
        for vmin in (0, 12, 15, 18, 20):
            d = apply_filters(base, F, trend_len=n, vix_min=vmin)
            s = split_stats(d)
            surf.append({"trend_days": n, "vix_min": vmin, "disc_pf": round(s["discovery"]["profit_factor"], 3),
                         "test_pf": round(s["test"]["profit_factor"], 3), "all_pf": round(s["all"]["profit_factor"], 3),
                         "all_net": round(s["all"]["net"]), "trades": s["all"]["trades"]})
    out["surface"] = surf
    sp = pd.DataFrame(surf)
    print(sp.pivot(index="trend_days", columns="vix_min", values="test_pf"))
    print(sp.pivot(index="trend_days", columns="vix_min", values="disc_pf"))

    # sizing for Topstep 150K: fixed contracts vs fixed $ risk per trade, full 2019-2026 sequence
    size_rows = []
    for label, kw in [("2 MNQ", {"qty": 2}), ("4 MNQ", {"qty": 4}), ("6 MNQ", {"qty": 6}), ("10 MNQ", {"qty": 10}),
                      ("risk $250/trade", {"risk_dollars": 250}), ("risk $400/trade", {"risk_dollars": 400}),
                      ("risk $600/trade", {"risk_dollars": 600}), ("risk $900/trade", {"risk_dollars": 900})]:
        for fname, filtered in (("current", False), ("filtered", True)):
            d = run(M, {}, **kw)
            if filtered:
                d = apply_filters(d, F)
            pnl = d["pnl"]  # daily stop already enforced intrabar in run()
            p = payout_sim(pnl)
            s = stats(pnl)
            size_rows.append({"size": label, "rule": fname, "net": round(s["net"]), "max_dd": round(s["max_dd"]),
                              "eligible": round(p["eligible"], 3), "blown": round(p["blown"], 3),
                              "median_days": p["median_days"], "stop_days": int(d["stopped"].sum()), "avg_qty": round(float(d.loc[d["side"] != 0, "qty"].mean()), 1)})
    out["sizing"] = size_rows
    print(pd.DataFrame(size_rows).to_string())

    best.assign(base_pnl=base["pnl"], eq=best["pnl"].cumsum(), base_eq=base["pnl"].cumsum()).to_csv(RES / "v2_daily.csv")
    out["monte_carlo_filtered"] = {k: v for k, v in monte_carlo(best["pnl"]).items() if k != "pct"}
    out["monte_carlo_base"] = {k: v for k, v in monte_carlo(base["pnl"]).items() if k != "pct"}
    print(out["monte_carlo_base"], out["monte_carlo_filtered"])
    (RES / "research_v2_final.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
