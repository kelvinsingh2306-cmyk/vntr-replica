"""Turn research round 2 results into {rows, meta} JSON files for the dashboard's new section."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, SRC = ROOT / "results", Path(__file__).resolve().parent
OUT = RES / "dashboard"; OUT.mkdir(exist_ok=True)


def meta(note):
    return [{"label": s, "value": (SRC / s).read_text(), "type": "code", "lang": "python"} for s in ("research_v2.py", "research_v2_final.py")] + [
        {"label": "Data", "value": "Databento CME Globex 1-minute bars, NQ.v.0 (volume-rolled front month), Jan 2019 to Dec 2026; VIX daily close from Yahoo Finance"},
        {"label": "Note", "value": note}]


def write(name, rows, note):
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta(note)}, default=str))
    print(name, len(rows))


fin = json.loads((RES / "research_v2_final.json").read_text())
d = pd.read_csv(RES / "v2_daily.csv", index_col=0, parse_dates=True)
w = d[["eq", "base_eq"]].resample("W-FRI").last().dropna()
write("v2_equity", [{"date": str(i.date()), "filtered": round(r["eq"]), "current": round(r["base_eq"]),
                     "period": "Discovery" if i <= pd.Timestamp("2022-12-31") else "Test"} for i, r in w.iterrows()],
      "2 MNQ, costs included, $1,500 daily stop enforced inside the day. Weekly closes of cumulative P&L. Filters chosen on 2019-2022 only.")
yrs = fin["years"]
write("v2_years", [{"year": int(y), "current": yrs["base"][y]["net"], "filtered": yrs["filtered"][y]["net"],
                    "current_trades": yrs["base"][y]["trades"], "filtered_trades": yrs["filtered"][y]["trades"]} for y in yrs["base"]],
      "Net $ per calendar year on 2 MNQ. 2026 runs to Dec 9.")
ideas = pd.read_csv(RES / "research_v2_ideas.csv")
base = json.loads((RES / "research_v2.json").read_text())["baseline"]["split"]
rows = [{"idea": "Current rule (baseline)", "disc_net": round(base["discovery"]["net"]), "disc_pf": round(base["discovery"]["profit_factor"], 2),
         "test_net": round(base["test"]["net"]), "test_pf": round(base["test"]["profit_factor"], 2), "kept": "baseline"}]
for _, r in ideas.iterrows():
    rows.append({"idea": r.idea, "disc_net": round(r.discovery_net), "disc_pf": round(r.discovery_profit_factor, 2),
                 "test_net": round(r.test_net), "test_pf": round(r.test_profit_factor, 2), "kept": "kept" if r.keep else "dropped"})
for c in fin["combos"][1:]:
    rows.append({"idea": "COMBO " + c["book"].lstrip("+ "), "disc_net": round(c["discovery_net"]), "disc_pf": c["discovery_profit_factor"],
                 "test_net": round(c["test_net"]), "test_pf": c["test_profit_factor"], "kept": "combination"})
write("v2_ideas", rows, "Each idea judged on 2019-2022 only. Keep rule, fixed in advance: $/trade up 15% with net at least 80% of baseline, or net up 15% with drawdown no worse. Test = 2023 to Dec 2026, looked at only after.")
write("v2_surface", [{"key": f"{r['trend_days']}|{r['vix_min']}", **r} for r in fin["surface"]],
      "Profit factor of the trend + VIX filter for each trend length and VIX floor. A broad patch of good values (a plateau) is more trustworthy than one lucky peak.")
write("v2_sizing", [{"key": f"{r['size']}|{r['rule']}", **r} for r in fin["sizing"]],
      "Topstep 150K: a fresh account started on every day 2019-2026 and walked forward 60 trading days. Eligible = 5 days of +$150 before hitting the $4,500 trailing loss limit.")
