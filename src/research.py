"""Research run: grid-search NQ (and gold) strategies on the in-sample period only,
pick robust settings, then score them once on the held-out out-of-sample period.

Usage: python research.py   (writes ../results/*.json and *.csv)
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import load  # noqa: E402
from engine import run_book, stats  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
RES.mkdir(exist_ok=True)
DAILY_STOP = 1500
IS_FRACTION = 0.45  # same share the TikTok backtest used (195 / 431)

GRIDS = {
    "orb": [dict(or_bars=k, tp_r=t, stop_frac=s, side=sd)
            for k, t, s, sd in itertools.product([1, 2], [1.0, 1.5, 2.0, 3.0], [0.5, 1.0], ["both", "long"])],
    "vwap": [dict(band=b, stop_r=s, max_trades=m)
             for b, s, m in itertools.product([0.0, 0.25, 0.5, 1.0], [0.5, 1.0, 1.5], [1, 2])],
}
QTY = {"NQ": 2, "GC": 5}


def split(df):
    cut = df.index[int(len(df) * IS_FRACTION)]
    return df[df.index < cut], df[df.index >= cut], cut


def score(s):
    # reward return per unit of drawdown; ignore tiny samples
    return s["net"] / max(1.0, -s["max_dd"]) if s["days"] > 50 else -1e9


def neighbour_score(results, strat, params, key_fields):
    """Average score of the params and its grid neighbours -> prefers flat, robust regions."""
    same = [r for r in results if r["strat"] == strat and all(
        r["params"][k] == params[k] for k in params if k not in key_fields)]
    return float(np.mean([r["score"] for r in same])) if same else -1e9


def search(data, sym):
    rows = []
    for strat, grid in GRIDS.items():
        for p in grid:
            book = [dict(sym=sym, strat=strat, params=p, qty=QTY[sym])]
            daily = run_book(data, book, DAILY_STOP)
            is_d, _, _ = split(daily)
            s = stats(is_d["pnl"])
            rows.append(dict(sym=sym, strat=strat, params=p, score=score(s), **{f"is_{k}": v for k, v in s.items()}))
    # robustness: average with neighbours along the target / band axis
    for r in rows:
        axis = ["tp_r"] if r["strat"] == "orb" else ["band"]
        r["robust"] = neighbour_score(rows, r["strat"], r["params"], axis)
    rows.sort(key=lambda r: r["robust"], reverse=True)
    return rows


def main():
    data = {"NQ": load("NQ"), "GC": load("GC")}
    summary = {}
    picks = []
    for sym in ["NQ", "GC"]:
        rows = search(data, sym)
        pd.DataFrame(rows).to_csv(RES / f"grid_{sym}.csv", index=False)
        best = rows[0]
        picks.append(dict(sym=sym, strat=best["strat"], params=best["params"], qty=QTY[sym]))
        print(sym, "pick:", best["strat"], best["params"], "IS net", round(best["is_net"]), "robust", round(best["robust"], 2))

    books = {"NQ only": [p for p in picks if p["sym"] == "NQ"], "NQ + gold": picks}
    for name, book in books.items():
        daily = run_book(data, book, DAILY_STOP)
        is_d, oos_d, cut = split(daily)
        summary[name] = {
            "book": book,
            "split_date": str(cut.date()),
            "all": stats(daily["pnl"]),
            "in_sample": stats(is_d["pnl"]),
            "out_of_sample": stats(oos_d["pnl"]),
            "no_stop": stats(daily["no_stop"]),
            "tiktok_posthoc_clip": stats(daily["tiktok_clip"]),
            "stopped_days": int(daily["stopped"].sum()),
        }
        daily.to_csv(RES / f"daily_{name.replace(' ', '_').replace('+', 'plus')}.csv")
        print(f"\n== {name} ==  split {cut.date()}")
        for k in ["in_sample", "out_of_sample", "no_stop", "tiktok_posthoc_clip"]:
            s = summary[name][k]
            print(f"{k:22s} days {s['days']:4d} net {s['net']:>10,.0f} sharpe {s['sharpe']:5.2f} "
                  f"win {s['win_rate']:.1%} PF {s['profit_factor']:.2f} maxDD {s['max_dd']:>9,.0f}")
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
