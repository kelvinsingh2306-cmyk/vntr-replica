"""Paper scorekeeping for strategies A, A7, D and B-half (advice only, never places orders).

Run after the 16:00 ET close on a weekday. For that day it works out what each version would have
done on 1 MNQ, with the same rules as the backtest and the daily signal:

  A   9:30-9:45 range; skip the day after a wild day (yesterday's range > 1.3x its 20-day average),
      skip if the 9:30-9:45 candle went against the 20-day trend, skip if the range is over 150 points.
      Entry: first 5-minute close outside the range from 9:50 to 11:00, trend side only (a close on
      the other side first = no trade). Stop one range away, target two ranges, else out at 16:00.
  A7  the same, but when the range is over 150 points it still trades, with the stop cut to 150
      points ($300 on 1 MNQ) and the target still two ranges (round 7).
  D   (from Dec 28, 2026; round 12) 9:30-10:15 range; skip the day after a wild day. Entry: first 5-minute close
      outside the range from 10:15 to 11:00, either side, but only the way the 9:30-10:15 move went (a close the
      other way first = no trade). Stop half the range away, cut to 0.39 x the 20-day average range; target one
      full range from the entry; else out at 16:00.
  B-half (from Dec 28, 2026; round 15) 9:00-11:00 range; skip Fed days, days after VIX closed under 15, and the
      day after a wild day. Entry: first hourly close (12:00-15:00) outside the range, trend side only (the other
      side first = no trade). Stop half the range away, target a quarter of the range (half of B's 1:1); else 16:00.

Fills: entry at the 5-minute close; stop or target when a 1-minute bar touches it (stop first if
both in one minute); costs $2.50 per MNQ round trip. Data: Yahoo NQ=F 1-minute (last 7 days) for
the day, 5-minute (60 days) for the trend, wild-day and average-range checks, ^VIX daily for B-half.

Appends to results/dashboard/paper_ledger.json (re-running a day replaces that day) and prints a
one-line summary.   Usage: python3 src/paper_ledger.py [--date YYYY-MM-DD] [--dry]
"""
import argparse
import json
from pathlib import Path

import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_v2 import FOMC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "results" / "dashboard" / "paper_ledger.json"
MNQ, COST, CAP, WILD = 2.0, 2.50, 150.0, 1.3
CAP_ATR, B_TARGET = 0.39, 0.5  # D's stop cap (share of the 20-day average range); B-half's target (share of B's 1:1)
STRATS = ("A", "A7", "D", "B-half")
START = {"A": "2026-12-11", "A7": "2026-12-11", "D": "2026-12-28", "B-half": "2026-12-28"}  # first paper day of each
EARLY_CLOSE = {"2026-11-27", "2026-12-24", "2027-11-26"}  # 1:15 PM ET closes: never traded (backtest keeps full sessions only)


def yahoo(interval, period):
    import yfinance as yf
    df = yf.download("NQ=F", interval=interval, period=period, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_convert("America/New_York")
    return df


def rth(df, start=570):
    t = df.index.hour * 60 + df.index.minute
    return df[(t >= start) & (t < 960) & (df.index.dayofweek < 5)]


def day_context(d5, day):
    """20-day trend and wild-day flag known before `day` opens (same as signal2 / the backtest)."""
    r = rth(d5)
    prev = r[(r.index.normalize() < day) & ~r.index.normalize().strftime("%Y-%m-%d").isin(list(EARLY_CLOSE))]
    g = prev.groupby(prev.index.normalize())
    closes, ranges = g["Close"].last(), g["High"].max() - g["Low"].min()
    trend = 1 if closes.iloc[-1] > closes.iloc[-20:].mean() else -1
    atr = float(ranges.iloc[-20:].mean()); ratio = float(ranges.iloc[-1]) / atr
    return trend, ratio > WILD, ratio, atr


def vix_before(day):
    """Yesterday's VIX close (the last daily close before `day`), as in the backtest and signal2."""
    import yfinance as yf
    v = yf.download("^VIX", period="1mo", interval="1d", progress=False, auto_adjust=False)
    if isinstance(v.columns, pd.MultiIndex):
        v.columns = v.columns.get_level_values(0)
    v = v["Close"].dropna()
    v = v[v.index.normalize() < day.tz_localize(None)]
    return float(v.iloc[-1]) if len(v) else float("nan")


def fp(x):
    return None if x is None else round(float(x), 2)


def simulate(bars, trend, wild, ratio, cut):
    """bars: that day's 1-minute bars 9:30-15:59 ET. Returns a ledger row (without date/strategy)."""
    out = dict(decision="SKIP", why="", side="", entry_time="", entry=None, stop=None, target=None,
               exit_time="", exit=None, result="", pnl=0.0, range_pts=None)
    m = bars.index.hour * 60 + bars.index.minute
    first = bars[(m >= 570) & (m < 585)]
    if len(first) < 10:
        out.update(decision="NO DATA", why="Not enough 1-minute bars for 9:30-9:45.")
        return out
    hi, lo = float(first["High"].max()), float(first["Low"].min()); rng = hi - lo
    out["range_pts"] = round(rng, 2)
    drive = float(first["Close"].iloc[-1]) - float(first["Open"].iloc[0])
    if wild:
        out["why"] = f"Day after a wild day (yesterday's range was {ratio:.1f}x normal)."
        return out
    if rng > CAP and not cut:
        out["why"] = f"Range {rng:,.0f} points, over the 150-point limit."
        return out
    if drive * trend <= 0:
        out["why"] = f"9:30-9:45 candle went against the {'up' if trend > 0 else 'down'} trend."
        return out
    side, i0 = 0, None
    for hh, mm in [(9 + (49 + 5 * k) // 60, (49 + 5 * k) % 60) for k in range(15)]:  # closes of 9:45-9:50 ... 10:55-11:00
        b = bars[(bars.index.hour == hh) & (bars.index.minute == mm)]
        if not len(b):
            continue
        c = float(b["Close"].iloc[0])
        if c > hi:
            side = 1
        elif c < lo:
            side = -1
        if side:
            i0 = b.index[0]
            break
    if not side:
        out.update(decision="NO TRADE", why="No 5-minute close outside the range by 11:00.")
        return out
    if side != trend:
        out.update(decision="NO TRADE", why="Broke out against the trend first.")
        return out
    stop_pts = min(rng, CAP) if cut else rng
    e = float(bars.loc[i0, "Close"]); st = e - side * stop_pts; tg = e + side * 2 * rng
    after = bars[bars.index > i0]
    px, when, res = None, None, "16:00 close"
    for t, b in after.iterrows():
        if (side > 0 and b.Low <= st) or (side < 0 and b.High >= st):
            px = min(st, b.Open) if side > 0 else max(st, b.Open); when, res = t, "stop"; break
        if (side > 0 and b.High >= tg) or (side < 0 and b.Low <= tg):
            px = max(tg, b.Open) if side > 0 else min(tg, b.Open); when, res = t, "target"; break
    if px is None:
        px, when = float(after["Close"].iloc[-1]), after.index[-1]
    pnl = (px - e) * side * MNQ - COST
    entry_time = (i0 + pd.Timedelta(minutes=1)).strftime("%H:%M")
    exit_time = (when + pd.Timedelta(minutes=1)).strftime("%H:%M") if res == "16:00 close" else when.strftime("%H:%M")
    why = "Stop cut to 150 points (range too big for the full stop)." if stop_pts < rng else ""
    out.update(decision="TRADE", why=why, side="LONG" if side > 0 else "SHORT", entry_time=entry_time, entry=fp(e), stop=fp(st),
               target=fp(tg), exit_time=exit_time, exit=fp(px), result=res, pnl=round(pnl, 2))
    return out


def walk(bars, i0, side, e, st, tg):
    """1-minute bars after the entry bar: stop or target on a touch (stop first in the same minute, gaps fill at the open), else the 16:00 close."""
    after = bars[bars.index > i0]
    for t, b in after.iterrows():
        if (side > 0 and b.Low <= st) or (side < 0 and b.High >= st):
            return (min(st, b.Open) if side > 0 else max(st, b.Open)), t.strftime("%H:%M"), "stop"
        if (side > 0 and b.High >= tg) or (side < 0 and b.Low <= tg):
            return (max(tg, b.Open) if side > 0 else min(tg, b.Open)), t.strftime("%H:%M"), "target"
    return float(after["Close"].iloc[-1]), (after.index[-1] + pd.Timedelta(minutes=1)).strftime("%H:%M"), "16:00 close"


def first_close_outside(bars, minutes, hi, lo):
    """The first of the given closing minutes (hh*60+mm of the bar's last minute) whose close is outside hi/lo: (side, bar time)."""
    m = bars.index.hour * 60 + bars.index.minute
    for mm in minutes:
        b = bars[m == mm]
        if not len(b):
            continue
        c = float(b["Close"].iloc[0])
        if c > hi or c < lo:
            return (1 if c > hi else -1), b.index[0]
    return 0, None


def trade_row(out, bars, i0, side, e, st, tg, why=""):
    px, exit_time, res = walk(bars, i0, side, e, st, tg)
    out.update(decision="TRADE", why=why, side="LONG" if side > 0 else "SHORT", entry_time=(i0 + pd.Timedelta(minutes=1)).strftime("%H:%M"), entry=fp(e),
               stop=fp(st), target=fp(tg), exit_time=exit_time, exit=fp(px), result=res, pnl=round((px - e) * side * MNQ - COST, 2))
    return out


def blank():
    return dict(decision="SKIP", why="", side="", entry_time="", entry=None, stop=None, target=None, exit_time="", exit=None, result="", pnl=0.0, range_pts=None)


def simulate_d(bars, wild, ratio, atr):
    """D (round 12 rule_d): bars = that day's 1-minute bars 9:30-15:59 ET."""
    out = blank(); m = bars.index.hour * 60 + bars.index.minute
    first = bars[(m >= 570) & (m < 615)]
    if len(first) < 40:
        out.update(decision="NO DATA", why="Not enough 1-minute bars for 9:30-10:15.")
        return out
    hi, lo = float(first["High"].max()), float(first["Low"].min()); rng = hi - lo; out["range_pts"] = round(rng, 2)
    drive = float(first["Close"].iloc[-1]) - float(first["Open"].iloc[0])
    if wild:
        out["why"] = f"Day after a wild day (yesterday's range was {ratio:.1f}x normal)."
        return out
    raw = 0.5 * rng; risk = min(raw, CAP_ATR * atr)
    side, i0 = first_close_outside(bars, range(10 * 60 + 19, 11 * 60, 5), hi, lo)  # closes of 10:15-10:20 ... 10:55-11:00
    if not side:
        out.update(decision="NO TRADE", why="No 5-minute close outside the 9:30-10:15 range by 11:00.")
        return out
    if side * drive <= 0:
        out.update(decision="NO TRADE", why="Broke out against the 9:30-10:15 move first.")
        return out
    if risk < 1:
        out.update(decision="NO TRADE", why="Range too small.")
        return out
    e = float(bars.loc[i0, "Close"])
    return trade_row(out, bars, i0, side, e, e - side * risk, e + side * 2 * raw, "Stop cut to the cap (0.39 x the average range)." if risk < raw else "")


def simulate_b(bars9, trend, wild, ratio, vix_prev, fed):
    """B-half (round 14 rule_b with round 15's half target): bars9 = that day's 1-minute bars 9:00-15:59 ET."""
    out = blank(); m = bars9.index.hour * 60 + bars9.index.minute
    first = bars9[(m >= 540) & (m < 660)]
    if len(first) < 100:
        out.update(decision="NO DATA", why="Not enough 1-minute bars for 9:00-11:00.")
        return out
    hi, lo = float(first["High"].max()), float(first["Low"].min()); rng = hi - lo; out["range_pts"] = round(rng, 2)
    if fed:
        out["why"] = "Fed day."
        return out
    if vix_prev < 15:
        out["why"] = f"Yesterday's VIX closed at {vix_prev:.1f}, under 15."
        return out
    if wild:
        out["why"] = f"Day after a wild day (yesterday's range was {ratio:.1f}x normal)."
        return out
    side, i0 = first_close_outside(bars9, (11 * 60 + 59, 12 * 60 + 59, 13 * 60 + 59, 14 * 60 + 59), hi, lo)  # 12:00, 13:00, 14:00, 15:00 closes
    if not side:
        out.update(decision="NO TRADE", why="No hourly close outside the 9:00-11:00 range by 15:00.")
        return out
    if side != trend:
        out.update(decision="NO TRADE", why="Broke out against the trend first.")
        return out
    e = float(bars9.loc[i0, "Close"]); risk = 0.5 * rng
    return trade_row(out, bars9, i0, side, e, e - side * risk, e + side * B_TARGET * risk)


# backtest context for the weekly review: 10th / 90th percentile week and 3-loss streaks a year, 1 MNQ, last 12 months.
# A, A7: to Dec 10, 2026 with the $300 cap (src/round8.py). D, B-half: Dec 24, 2025 to Dec 24, 2026, actual dollars (round 15 trades).
WEEK_CONTEXT = {"A": dict(lo=-247, hi=440, streaks=4), "A7": dict(lo=-458, hi=574, streaks=7),
                "D": dict(lo=-385, hi=664, streaks=8), "B-half": dict(lo=-122, hi=219, streaks=0)}


def weekly(day):
    """Friday review: this week's paper trades per strategy, compared with what the backtest called a normal week."""
    led = json.load(open(LEDGER)) if LEDGER.exists() else []
    mon = (day - pd.Timedelta(days=day.dayofweek)).date()
    parts = []
    for key in STRATS:
        rows = sorted([x for x in led if x["strategy"] == key], key=lambda x: x["date"])
        if not rows:
            continue
        wk = [x for x in rows if mon <= pd.Timestamp(x["date"]).date() <= day.date()]
        tr = [x for x in wk if x["decision"] == "TRADE"]
        pnl = sum(x["pnl"] for x in tr); wins = sum(x["pnl"] > 0 for x in tr)
        streak = 0
        for x in reversed([x for x in rows if x["decision"] == "TRADE"]):
            if x["pnl"] < 0:
                streak += 1
            else:
                break
        c = WEEK_CONTEXT[key]
        normal = c["lo"] <= pnl <= c["hi"]
        txt = (f"{key}: {len(tr)} trade{'s' if len(tr) != 1 else ''} ({wins} won), {'+' if pnl >= 0 else '-'}${abs(pnl):,.0f} this week, "
               f"total {'+' if (rows[-1]['total'] if rows else 0) >= 0 else '-'}${abs(rows[-1]['total'] if rows else 0):,.0f}"
               + ("" if normal else f" (outside the backtest's usual week of -${-c['lo']} to +${c['hi']})"))
        if streak >= 3:
            txt += (f"; {streak} losses in a row: the backtest had about {c['streaks']} streaks like this a year, "
                    "so check the trades match the rules, then keep going" if c["streaks"] else
                    f"; {streak} losses in a row: the backtest had no streak like this in its last 12 months, so check the trades match the rules")
        parts.append(txt)
    return f"Week of {pd.Timestamp(mon):%b %-d} review (paper, 1 MNQ). " + ". ".join(parts) + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date"); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--week", action="store_true", help="print the weekly review from the saved ledger (no download)")
    a = ap.parse_args()
    if a.week:
        print(weekly(pd.Timestamp(a.date) if a.date else pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()))
        return
    d1, d5 = yahoo("1m", "7d"), yahoo("5m", "60d")
    # default: today's date in New York, so a holiday is reported as such instead of re-scoring the last session
    day = pd.Timestamp(a.date, tz="America/New_York") if a.date else pd.Timestamp.now(tz="America/New_York").normalize()
    bars = rth(d1)
    bars = bars[bars.index.normalize() == day]
    if day.dayofweek >= 5 or not len(bars):
        print(f"{day.date()}: no NQ session data (weekend or holiday). Nothing logged.")
        return
    half = str(day.date()) in EARLY_CLOSE
    last = bars.index.max()
    if not half and last.hour * 60 + last.minute < 15 * 60 + 55:
        print(f"{day.date()}: the session is not finished in the data yet (last bar {last:%H:%M}). Run again after 16:10 ET.")
        return
    trend, wild, ratio, atr = day_context(d5, day)
    vix_prev, fed = vix_before(day), str(day.date()) in FOMC
    bars9 = rth(d1, 540); bars9 = bars9[bars9.index.normalize() == day]
    rows = []
    for key in [k for k in STRATS if START[k] <= str(day.date())]:
        if half:
            r = {**blank(), "why": "Half day (NQ closes at 1:15 PM ET); the backtest skips half days."}
        elif key == "D":
            r = simulate_d(bars, wild, ratio, atr)
        elif key == "B-half":
            r = simulate_b(bars9, trend, wild, ratio, vix_prev, fed)
        else:
            r = simulate(bars, trend, wild, ratio, key == "A7")
        rows.append({"key": f"{day.date()}|{key}", "date": str(day.date()), "strategy": key, "trend": "up" if trend > 0 else "down", **r})
    led = json.load(open(LEDGER)) if LEDGER.exists() else []
    led = [x for x in led if x["date"] != str(day.date())] + rows
    led.sort(key=lambda x: (x["date"], STRATS.index(x["strategy"])))
    tot = {k: 0.0 for k in STRATS}
    for x in led:
        tot[x["strategy"]] = round(tot[x["strategy"]] + x["pnl"], 2)
        x["total"] = tot[x["strategy"]]
    def say(r):
        if r["decision"] == "TRADE":
            return f"{r['side'].lower()} at {r['entry']:,.2f} ({r['entry_time']}), out at {r['exit']:,.2f} ({r['result']}, {r['exit_time']}): {'+' if r['pnl'] >= 0 else '-'}${abs(r['pnl']):,.0f}"
        return f"no trade ({(r['why'] or r['decision'].lower()).rstrip('.')})"
    money = lambda v: f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"
    line = (f"{day:%a %b %-d} paper result, 1 MNQ. " + " ".join(f"{r['strategy']}: {say(r)}." for r in rows)
            + " Running totals: " + ", ".join(f"{k} {money(tot[k])}" for k in STRATS if START[k] <= str(day.date())) + " (D and B-half started Dec 28).")
    if not a.dry:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        led.sort(key=lambda x: (x["date"], -STRATS.index(x["strategy"])), reverse=True)  # newest day first, then A, A7, D, B-half
        json.dump(led, open(LEDGER, "w"), indent=1)
    print(line)


if __name__ == "__main__":
    main()
