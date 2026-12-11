"""Dashboard datasets for round 3 (strategy zoo + Lucid 25K Flex). Each file is {rows, meta}."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zoo  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, SRC = ROOT / "results", Path(__file__).resolve().parent
OUT = RES / "dashboard"; OUT.mkdir(exist_ok=True)
SHORT = {"ORB 9:00-11:00 (current)": "ORB 9-11am", "ORB from 9:30 open": "ORB 9:30 open",
         "ICT Silver Bullet (FVG 10-11am after sweep)": "ICT Silver Bullet", "ICT liquidity sweep reversal": "ICT liquidity sweep",
         "ICT FVG in 9:30-11 killzone": "ICT FVG killzone", "VWAP reversion": "VWAP reversion", "Gap fade": "Gap fade",
         "5-min ORB (Zarattini paper)": "5-min ORB (paper)", "Intraday momentum (Gao et al.)": "Last-half-hour momentum",
         "Noise-area momentum (Zarattini et al.)": "Noise-area momentum"}


def meta(note):
    return [{"label": s, "value": (SRC / s).read_text(), "type": "code", "lang": "python"} for s in ("strategies.py", "zoo.py", "export_zoo.py")] + [
        {"label": "Data", "value": "Databento CME Globex 1-minute NQ bars (front month, volume roll), Jan 2019 to Dec 9 2026; VIX daily close from Yahoo Finance"},
        {"label": "Note", "value": note}]


def write(name, rows, note):
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta(note)}, default=str))
    print(name, len(rows))


def verdict(b):
    t, r, f = b["test"]["profit_factor"], b["recent"]["profit_factor"], b["family_median_test_pf"] or 0
    if t >= 1.2 and r >= 1.2 and f >= 1.1:
        return "Real edge, robust"
    if t >= 1.2 and r >= 1.2:
        return "Promising, fragile"
    if t >= 1.0:
        return "Break-even"
    return "No edge"


def main():
    D, best, lu, dailies = zoo.main()
    G = zoo.grids(D)
    league = []
    for fam, b in best.items():
        league.append({"key": SHORT[fam], "strategy": SHORT[fam], "full_name": fam, "settings": b["params"], "configs": b["configs"],
                       "disc_pf": b["discovery"]["profit_factor"], "test_pf": b["test"]["profit_factor"], "recent_pf": b["recent"]["profit_factor"],
                       "test_net": round(b["test"]["net"]), "test_trades": b["test"]["trades"], "test_max_dd": round(b["test"]["max_dd"]),
                       "family_median_test_pf": b["family_median_test_pf"], "verdict": verdict(b)})
    league.sort(key=lambda r: -r["test_pf"])
    write("zoo_league", league, "Settings picked on 2019-2022 only (best profit factor with at least 150 trades). Test = 2023 to Dec 2026, never used to pick. Recent = 2025-2026. Family median = median test profit factor over every setting tried, which shows whether the idea works broadly or only at one lucky setting. 2 MNQ, costs included.")

    eq, yrs = [], []
    for fam, b in best.items():
        fn = [f for p, f in G[fam] if str(p) == b["params"]][0]
        d = zoo.daily(D, fn(), qty=2)
        w = d["pnl"].cumsum().resample("W-FRI").last().dropna()
        eq += [{"date": str(i.date()), "strategy": SHORT[fam], "eq": round(float(v))} for i, v in w.items()]
        for y, g in d.groupby(d.index.year):
            yrs.append({"key": f"{SHORT[fam]}|{y}", "strategy": SHORT[fam], "year": int(y), "net": round(float(g["pnl"].sum()))})
    write("zoo_equity", eq, "Weekly cumulative P&L of each strategy's picked settings, 2 MNQ, after costs. Left of 2023 was used to pick settings.")
    write("zoo_years", yrs, "Net $ per year, 2 MNQ, picked settings. 2026 runs to Dec 9.")

    g = pd.read_csv(RES / "zoo_grid.csv")
    picks = {b["params"] for b in best.values()}
    write("zoo_configs", [{"key": f"{SHORT[r.family]}|{r.params}", "strategy": SHORT[r.family], "settings": r.params,
                           "disc_pf": r.discovery_profit_factor, "test_pf": r.test_profit_factor, "recent_pf": r.recent_profit_factor,
                           "test_trades": int(r.test_trades), "picked": "yes" if (r.params in picks and best[r.family]["params"] == r.params) else "no"}
                          for r in g.itertuples()], "Every setting tried for every strategy (all of them). Each dot is one setting's profit factor on 2023-2026.")

    lrows = []
    for r in lu.itertuples():
        lrows.append({"key": f"{SHORT[r.family]}|{r.risk_per_trade}|{r.vix_min}", "strategy": SHORT[r.family], "risk_per_trade": int(r.risk_per_trade),
                      "vix_filter": "VIX 15+" if r.vix_min else "Any VIX", "pass": getattr(r, "_5"), "fail": r.fail, "still_open": r.open,
                      "median_days_to_pass": None if pd.isna(r.median_days_to_pass) else r.median_days_to_pass, "avg_payout_if_pass": r.avg_payout_if_pass, "ev_per_eval": r.ev_per_eval,
                      "avg_micros": r.avg_micros})
    write("zoo_lucid", lrows, "Lucid 25K Flex: an evaluation started on every trading day of 2023-2026 and walked forward (no time limit, up to 250 days). Pass = +$1,250 with no day above 40% of profit, before the $1,000 end-of-day trailing loss. $600 daily loss limit enforced inside the day. Funded: $1,000 trailing loss locking at +$100, payouts need 5 days of +$100, up to 50% of profit and $1,000 each, 90% split, 5 payouts max. Expected value = pass rate x average payout - $53.20 fee.")


if __name__ == "__main__":
    main()
