"""Replay the last month of trading days with the final strategy-A rules (round 5) on a fresh
Lucid 25K Flex evaluation, trade by trade. 1 MNQ. Adds December 10 from a small Databento pull
(data/NQ_1m_dec10.csv, bars to 15:19 ET) if present. Writes results/dashboard/last_month.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
EXTRA = ROOT / "data" / "NQ_1m_dec10.csv"
_read_parquet = pd.read_parquet


def _read_with_extra(path, *a, **k):
    df = _read_parquet(path, *a, **k)
    if EXTRA.exists() and str(path).endswith("NQ_1m_full.parquet"):
        x = pd.read_csv(EXTRA, index_col=0)
        x.index = pd.to_datetime(x.index, utc=True)
        x = x[~x.index.isin(df.index)]
        df = pd.concat([df, x[df.columns]]).sort_index()
    return df


pd.read_parquet = _read_with_extra
import improve_a as I  # noqa: E402
import strategies as S  # noqa: E402
import zoo  # noqa: E402

START = pd.Timestamp("2026-11-11")
MAX_RANGE = 150.0


def hhmm(minute_index):
    t = 9 * 60 + int(minute_index)
    return f"{t // 60}:{t % 60:02d}"


def main():
    D, F = zoo.prep()
    idx = D["idx"]; O, H, Lo, C = D["O"], D["H"], D["L"], D["C"]
    nd = D["nd"]
    rth_rng = H[:, 30:].max(1) - Lo[:, 30:].min(1)
    ratio = np.r_[np.nan, rth_rng[:-1]] / D["atr"]
    wild = ratio > 1.3
    trend_raw = D["trend"]
    trend = np.where(~wild, trend_raw, 0).astype(np.int64)
    ent, side, e, st, tg, lim = I._entries(O, H, Lo, C, 30, 45, 5, S.m(11), 0, 1.0, 2.0, trend, S.m(12))
    ex = np.full(nd, 419, np.int64); side = np.where(ent < ex, side, 0)
    pts, mae, xi = I.exits_be(O, H, Lo, C, ent, side, e, st, tg, ex, lim, 0.0)
    risk = np.abs(e - st)
    orh, orl = H[:, 30:45].max(1), Lo[:, 30:45].min(1); rng = orh - orl
    drive = np.sign(C[:, 44] - O[:, 30])
    final_side = np.where((drive * side > 0) & (rng <= MAX_RANGE), side, 0)
    d_final = I.to_daily(D, pts, mae, final_side, risk, qty=1)
    d_r4 = I.to_daily(D, pts, mae, side, risk, qty=1)

    # first 5-minute close outside the range, 9:50-11:00, regardless of the trend (for the explanation)
    def first_break(d):
        for i in range(49, 120, 5):
            if C[d, i] > orh[d]:
                return i, 1
            if C[d, i] < orl[d]:
                return i, -1
        return None, 0

    L = zoo.LUCID
    rows = []; bal = 0.0; peak = 0.0; best = 0.0; status = "open"; r4bal = 0.0
    for d in np.where(idx >= START)[0]:
        day = idx[d]
        tr = int(trend_raw[d]); side_word = "longs" if tr > 0 else "shorts"
        candle = "green" if drive[d] > 0 else "red" if drive[d] < 0 else "flat"
        fb_i, fb_s = first_break(d)
        r = {"key": str(day.date()), "date": str(day.date()), "weekday": day.strftime("%a"),
             "trend": "up: longs only" if tr > 0 else "down: shorts only",
             "yesterday": f"{ratio[d]:.1f}x normal" + (" (wild)" if wild[d] else ""),
             "range_pts": round(float(rng[d]), 2), "range_hi": round(float(orh[d]), 2), "range_lo": round(float(orl[d]), 2),
             "candle": candle, "decision": "", "why": "", "entry_time": None, "entry": None, "stop": None, "target": None,
             "exit_time": None, "exit": None, "result": "", "pnl": 0, "balance": 0, "floor": 0, "to_target": 0, "r4_pnl": 0}
        if wild[d]:
            r["decision"], r["why"] = "SKIP", f"Yesterday was a wild day ({ratio[d]:.1f}x its normal range)"
        elif tr == 0:
            r["decision"], r["why"] = "SKIP", "No clear trend"
        elif rng[d] > MAX_RANGE:
            r["decision"], r["why"] = "SKIP", f"Range {rng[d]:.0f} points, over 150 (stop would be ${rng[d] * 2:,.0f} away)"
        elif drive[d] * tr <= 0:
            r["decision"], r["why"] = "SKIP", f"9:30-9:45 candle was {candle} on a {side_word}-only day"
        elif fb_s == 0:
            r["decision"], r["why"] = "NO TRADE", "No 5-minute close outside the range by 11:00"
        elif fb_s != tr:
            r["decision"], r["why"] = "NO TRADE", f"First breakout at {hhmm(fb_i + 1)} went the wrong way ({'up' if fb_s > 0 else 'down'})"
        else:
            s = int(final_side[d]); assert s == tr
            p = float(pts[d])
            reason = ("4 pm exit" if xi[d] >= 419 else "target hit" if p > 0 else "stopped out")
            r.update(decision="TRADE", why=f"{'Long' if s > 0 else 'Short'}: 5-minute close {'above' if s > 0 else 'below'} the range at {hhmm(ent[d] + 1)}",
                     entry_time=hhmm(ent[d] + 1), entry=round(float(e[d]), 2), stop=round(float(st[d]), 2), target=round(float(tg[d]), 2),
                     exit_time=hhmm(xi[d]) if xi[d] < 419 else "16:00", exit=round(float(e[d] + s * p), 2), result=reason)
        pnl = float(d_final.pnl.iloc[d]); worst = float(d_final.worst.iloc[d])
        r4p = float(d_r4.pnl.iloc[d]); r4bal += r4p
        if status == "open":
            floor = peak - L["mll"]
            if bal + worst <= floor:
                status = f"FAILED on {day.date()}"
            bal += pnl; peak = max(peak, bal); best = max(best, pnl)
            if bal <= floor:
                status = f"FAILED on {day.date()}"
            elif bal >= L["target"] and best <= L["consistency"] * bal:
                status = f"PASSED on {day.date()}"
            r.update(pnl=round(pnl), balance=round(bal), floor=round(peak - L["mll"]), to_target=round(L["target"] - bal))
        r["r4_pnl"] = round(r4p)
        r["account"] = status
        rows.append(r)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(out[["date", "weekday", "trend", "yesterday", "range_pts", "candle", "decision", "why", "entry", "stop", "target", "result", "pnl", "balance", "floor", "r4_pnl", "account"]].to_string())
    print("round-4 rule total:", round(r4bal), " final rule total:", round(out.pnl.sum()), " status:", status)
    summary = {"start": str(START.date()), "end": rows[-1]["date"], "days": len(rows), "trades": int((out.decision == "TRADE").sum()),
               "wins": int(((out.decision == "TRADE") & (out.pnl > 0)).sum()), "net": round(float(out.pnl.sum())), "status": status,
               "balance": rows[-1]["balance"], "to_target": rows[-1]["to_target"], "r4_net": round(r4bal),
               "skipped": int((out.decision == "SKIP").sum()), "no_trade": int((out.decision == "NO TRADE").sum())}
    print(summary)
    OUT = ROOT / "results" / "dashboard"
    json.dump(rows, open(OUT / "last_month.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else o)
    json.dump([{"key": "summary", **summary}], open(OUT / "last_month_summary.json", "w"))
    return out, summary


if __name__ == "__main__":
    main()
