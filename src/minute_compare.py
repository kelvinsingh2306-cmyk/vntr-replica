"""Compare the NQ opening-range breakout on hourly vs 1-minute bars.

Same rules everywhere (2-hour range from 9:00 ET, stop 0.5x range, 1R target, 2 MNQ,
$1,500 daily stop). What changes is the data and how finely fills are simulated:
  A  Yahoo 1-hour bars (the original backtest)
  B  Databento bars rolled up to 1 hour (checks the data source alone)
  C  Databento 1-minute bars, entry still only on an hourly close (true stop/target order)
  D  Databento 1-minute bars, entry on the first 1-minute close outside the range
Then re-tunes D's settings on the in-sample period only and scores them out-of-sample.
Writes results/minute_compare.json.
"""
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load  # noqa: E402
from engine import run_book, stats  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
SPLIT = pd.Timestamp("2025-08-15")
BASE = dict(or_bars=2, tp_r=1.0, stop_frac=0.5, side="both")
QTY = 2


def hourly(m):
    return m.resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()


def run(df, params):
    d = run_book({"NQ": df}, [dict(sym="NQ", strat="orb", params=params, qty=QTY)], 1500)
    return d


def summarize(d, lo, hi):
    d = d[(d.index >= lo) & (d.index <= hi)]
    return {"all": stats(d["pnl"]), "in_sample": stats(d[d.index < SPLIT]["pnl"]),
            "out_of_sample": stats(d[d.index >= SPLIT]["pnl"]), "trades": int(d["trades"].sum())}, d


def main():
    m = load("NQ", "1m")
    y = load("NQ", "1h")
    lo, hi = m.index.min().normalize().tz_localize(None), m.index.max().normalize().tz_localize(None)
    variants = {
        "A_yahoo_1h": (y, BASE),
        "B_databento_1h": (hourly(m), BASE),
        "C_1m_hourly_entry": (m, {**BASE, "entry": "hour"}),
        "D_1m_minute_entry": (m, {**BASE, "entry": "bar"}),
    }
    out = {"window": [str(lo.date()), str(hi.date())], "split": str(SPLIT.date()), "variants": {}}
    dailies = {}
    for name, (df, p) in variants.items():
        s, d = summarize(run(df, p), lo, hi)
        out["variants"][name] = {"params": p, **s}
        dailies[name] = d["pnl"]
        print(f"{name:20s} days {s['all']['days']} net {s['all']['net']:>9,.0f}  IS {s['in_sample']['net']:>8,.0f}  "
              f"OOS {s['out_of_sample']['net']:>8,.0f} PF {s['out_of_sample']['profit_factor']:.2f}  maxDD {s['all']['max_dd']:>7,.0f}  trades {s['trades']}")
    pd.DataFrame(dailies).to_csv(RES / "minute_compare_daily.csv")

    # re-tune on 1-minute data, in-sample only
    grid = [dict(or_bars=k, tp_r=t, stop_frac=s, side=sd, entry=e) for k, t, s, sd, e in itertools.product(
        [1, 2], [1.0, 1.5, 2.0, 3.0], [0.5, 1.0], ["both", "long"], ["hour", "bar"])]
    rows = []
    full = {}
    for p in grid:
        d = run(m, p)
        d = d[(d.index >= lo) & (d.index <= hi)]
        full[json.dumps(p)] = d
        s = stats(d[d.index < SPLIT]["pnl"])
        rows.append({**p, "is_net": s["net"], "is_dd": s["max_dd"], "score": s["net"] / max(1.0, -s["max_dd"])})
    g = pd.DataFrame(rows)
    # robustness: average score across the target axis (same as research.py)
    g["robust"] = g.groupby(["or_bars", "stop_frac", "side", "entry"])["score"].transform("mean")
    g = g.sort_values(["robust", "score"], ascending=False)
    g.to_csv(RES / "grid_NQ_1m.csv", index=False)
    best = {k: g.iloc[0][k] for k in ("or_bars", "tp_r", "stop_frac", "side", "entry")}
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}
    d = full[json.dumps(best)]
    out["retuned_1m"] = {"params": best, "all": stats(d["pnl"]), "in_sample": stats(d[d.index < SPLIT]["pnl"]),
                         "out_of_sample": stats(d[d.index >= SPLIT]["pnl"]), "trades": int(d["trades"].sum())}
    r = out["retuned_1m"]
    print("retuned", best, "IS", round(r["in_sample"]["net"]), "OOS", round(r["out_of_sample"]["net"]),
          "PF", round(r["out_of_sample"]["profit_factor"], 2))
    (RES / "minute_compare.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
