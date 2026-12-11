"""Monte Carlo, Topstep payout-eligibility simulation, size x stop surface, and the
daily take/skip signal for NQ. Writes results/dashboard_data.json for the dashboard."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import DATA, load  # noqa: E402
from engine import SPECS, WINDOWS, _session_bars, run_book, stats  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"

# Topstep 150K funded-account rules (check topstep.com before relying on these)
TOPSTEP = {"start": 150_000, "mll": 4_500, "win_day_min": 150, "win_days_needed": 5, "max_micros": 150}


def monte_carlo(pnl, days=252, runs=10_000, seed=7):
    rng = np.random.default_rng(seed)
    sims = rng.choice(pnl.to_numpy(), size=(runs, days), replace=True).cumsum(axis=1)
    pct = {str(p): np.percentile(sims, p, axis=0).round(0).tolist() for p in (5, 25, 50, 75, 95)}
    final = sims[:, -1]
    return {"pct": pct, "median_year": float(np.median(final)), "losing_years": float((final < 0).mean()),
            "p5": float(np.percentile(final, 5)), "p95": float(np.percentile(final, 95))}


def payout_sim(pnl, horizon=60):
    """Start a fresh funded account on every day; walk forward through the real sequence.
    MLL trails the end-of-day high balance by $4,500 and stops trailing at the start balance."""
    x = pnl.to_numpy()
    out = []
    for s in range(len(x)):
        bal = TOPSTEP["start"]; peak = bal; wins = 0; result = ("open", None)
        for j in range(s, min(len(x), s + horizon)):
            bal += x[j]
            floor = min(peak - TOPSTEP["mll"], TOPSTEP["start"])
            if bal <= floor:
                result = ("blown", j - s + 1); break
            peak = max(peak, bal)
            if x[j] >= TOPSTEP["win_day_min"]:
                wins += 1
            if wins >= TOPSTEP["win_days_needed"]:
                result = ("eligible", j - s + 1); break
        if s + horizon <= len(x) or result[0] != "open":
            out.append(result)
    n = len(out)
    elig = [d for r, d in out if r == "eligible"]
    blown = [d for r, d in out if r == "blown"]
    hist = np.bincount(elig, minlength=horizon + 1)[1:horizon + 1].tolist() if elig else [0] * horizon
    return {"starts": n, "eligible": len(elig) / n if n else 0, "blown": len(blown) / n if n else 0,
            "open": 1 - (len(elig) + len(blown)) / n if n else 0,
            "median_days": float(np.median(elig)) if elig else None, "days_hist": hist}


def surface(data, base_leg, sizes=(1, 2, 3, 4, 6, 8, 10), stops=(500, 750, 1000, 1500, 2000, 3000, None)):
    rows = []
    for q in sizes:
        for st in stops:
            leg = {**base_leg, "qty": q}
            d = run_book(data, [leg], st)
            p = payout_sim(d["pnl"])
            s = stats(d["pnl"])
            rows.append({"qty": q, "stop": st or "none", "eligible": round(p["eligible"], 3),
                         "blown": round(p["blown"], 3), "net": round(s["net"]), "max_dd": round(s["max_dd"])})
    return rows


def calendar(daily, months=3):
    last = daily.index.max()
    start = (last - pd.offsets.MonthBegin(months)).normalize()
    d = daily[daily.index >= start]
    return [{"date": str(i.date()), "pnl": round(float(r.pnl), 2), "trades": int(r.trades)} for i, r in d.iterrows()]


def today_signal(df, leg):
    """Advice only. Builds the opening range for the latest session and says take or skip."""
    p = leg["params"]; sym = leg["sym"]; spec = SPECS[sym]
    bars = _session_bars(df, sym)
    last_day = bars["date"].iloc[-1]
    day = bars[bars["date"] == last_day]
    k = p["or_bars"]
    lo, hi = WINDOWS[sym]
    or_end_hour = lo + k
    sig = {"date": str(last_day), "symbol": "NQ (MNQ micro / NQ mini)", "rule": f"{k}-hour opening range from {lo}:00 ET, enter on an hourly close outside it, stop {p['stop_frac']}x range, target {p['tp_r']}R, flat by {hi + 1}:00 ET"}
    if len(day) < k:
        sig.update(status="WAIT", reason=f"Opening range not complete yet (finishes {or_end_hour}:00 ET).")
        return sig
    rh, rl = float(day["High"].iloc[:k].max()), float(day["Low"].iloc[:k].min())
    rng = rh - rl
    risk_pts = rng * p["stop_frac"]
    risk_mnq = risk_pts * spec["mult"]
    # history of range sizes to flag unusual days
    hist = bars.groupby("date").apply(lambda g: g["High"].iloc[:k].max() - g["Low"].iloc[:k].min())
    pct = float((hist < rng).mean())
    max_qty = int(1500 // max(risk_mnq, 1e-9))
    sig.update(range_high=round(rh, 2), range_low=round(rl, 2), range_pts=round(rng, 2), range_percentile=round(pct, 2),
               long_entry=f"hourly close above {rh:.2f}", long_stop=round(rh - risk_pts, 2), long_target=round(rh + p['tp_r'] * risk_pts, 2),
               short_entry=f"hourly close below {rl:.2f}", short_stop=round(rl + risk_pts, 2), short_target=round(rl - p['tp_r'] * risk_pts, 2),
               risk_per_mnq=round(risk_mnq, 2), max_mnq_within_daily_stop=max_qty)
    if pct > 0.9:
        sig.update(status="SKIP", reason=f"Opening range is bigger than {pct:.0%} of past days; stop would be unusually wide.")
    elif max_qty < 1:
        sig.update(status="SKIP", reason="One contract's stop is larger than the $1,500 daily stop.")
    else:
        sig.update(status="TAKE", reason=f"Normal-sized range ({pct:.0%} percentile). Trade only the side that confirms; up to {min(max_qty, 10)} MNQ keeps the stop inside $1,500.")
    return sig


BACKTEST_IV = os.environ.get("NQ_BACKTEST_IV", "1m")  # "1m" = Databento minute bars, "1h" = Yahoo


def main():
    hourly = {"NQ": load("NQ"), "GC": load("GC")}
    iv = BACKTEST_IV if (DATA / f"NQ_{BACKTEST_IV}.csv").exists() else "1h"
    data = {**hourly, "NQ": load("NQ", iv)}
    summary = json.loads((RES / "summary.json").read_text())
    leg = summary["NQ only"]["book"][0]
    daily = run_book(data, [leg], 1500)
    cut = pd.Timestamp(summary["NQ only"]["split_date"])
    eq = daily["pnl"].cumsum()
    out = {
        "backtest_data": "Databento CME 1-minute bars" if iv == "1m" else "Yahoo Finance 1-hour bars",
        "generated": str(pd.Timestamp.now(tz="America/New_York").floor("min")),
        "data_range": [str(daily.index.min().date()), str(daily.index.max().date())],
        "leg": leg,
        "split_date": str(cut.date()),
        "equity": [{"date": str(i.date()), "eq": round(float(v), 2), "pnl": round(float(p), 2)}
                   for (i, v), p in zip(eq.items(), daily["pnl"])],
        "stats": summary["NQ only"],
        "stats_bt": {"in_sample": stats(daily[daily.index < cut]["pnl"]), "out_of_sample": stats(daily[daily.index >= cut]["pnl"]),
                     "no_stop": stats(daily["no_stop"]), "tiktok_posthoc_clip": stats(daily["tiktok_clip"])},
        "combo": summary["NQ + gold"],
        "monte_carlo": monte_carlo(daily["pnl"]),
        "payout": payout_sim(daily["pnl"]),
        "surface": surface(data, leg),
        "calendar": calendar(daily),
        "signal": today_signal(hourly["NQ"], leg),  # latest session: Yahoo is same-day, Databento lags
    }
    (RES / "dashboard_data.json").write_text(json.dumps(out, default=str))
    print(json.dumps({k: out[k] for k in ("payout", "signal")}, indent=1, default=str)[:2500])
    print("MC", {k: v for k, v in out["monte_carlo"].items() if k != "pct"})


if __name__ == "__main__":
    main()
