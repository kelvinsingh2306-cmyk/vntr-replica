"""Paper scorekeeping for strategy A and A7 (advice only, never places orders).

Run after the 16:00 ET close on a weekday. For that day it works out what each version would have
done on 1 MNQ, with the same rules as the backtest and the daily signal:

  A   9:30-9:45 range; skip the day after a wild day (yesterday's range > 1.3x its 20-day average),
      skip if the 9:30-9:45 candle went against the 20-day trend, skip if the range is over 150 points.
      Entry: first 5-minute close outside the range from 9:50 to 11:00, trend side only (a close on
      the other side first = no trade). Stop one range away, target two ranges, else out at 16:00.
  A7  the same, but when the range is over 150 points it still trades, with the stop cut to 150
      points ($300 on 1 MNQ) and the target still two ranges (round 7).

Fills: entry at the 5-minute close; stop or target when a 1-minute bar touches it (stop first if
both in one minute); costs $2.50 per MNQ round trip. Data: Yahoo NQ=F 1-minute (last 7 days) for
the day and 5-minute (60 days) for the trend and wild-day checks.

Appends to results/dashboard/paper_ledger.json (re-running a day replaces that day) and prints a
one-line summary.   Usage: python3 src/paper_ledger.py [--date YYYY-MM-DD] [--dry]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "results" / "dashboard" / "paper_ledger.json"
MNQ, COST, CAP, WILD = 2.0, 2.50, 150.0, 1.3
EARLY_CLOSE = {"2026-11-27", "2026-12-24", "2027-11-26"}  # 1:15 PM ET closes: never traded (backtest keeps full sessions only)


def yahoo(interval, period):
    import yfinance as yf
    df = yf.download("NQ=F", interval=interval, period=period, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df.index = df.index.tz_convert("America/New_York")
    return df


def rth(df):
    t = df.index.hour * 60 + df.index.minute
    return df[(t >= 570) & (t < 960) & (df.index.dayofweek < 5)]


def day_context(d5, day):
    """20-day trend and wild-day flag known before `day` opens (same as signal2 / the backtest)."""
    r = rth(d5)
    prev = r[(r.index.normalize() < day) & ~r.index.normalize().strftime("%Y-%m-%d").isin(list(EARLY_CLOSE))]
    g = prev.groupby(prev.index.normalize())
    closes, ranges = g["Close"].last(), g["High"].max() - g["Low"].min()
    trend = 1 if closes.iloc[-1] > closes.iloc[-20:].mean() else -1
    ratio = float(ranges.iloc[-1] / ranges.iloc[-20:].mean())
    return trend, ratio > WILD, ratio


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


# backtest context for the weekly review (1 MNQ, $300 cap, last 12 months to Dec 10, 2026; src/round8.py)
WEEK_CONTEXT = {"A": dict(lo=-247, hi=440, streaks=4), "A7": dict(lo=-458, hi=574, streaks=7)}


def weekly(day):
    """Friday review: this week's paper trades per strategy, compared with what the backtest called a normal week."""
    led = json.load(open(LEDGER)) if LEDGER.exists() else []
    mon = (day - pd.Timedelta(days=day.dayofweek)).date()
    parts = []
    for key in ("A", "A7"):
        rows = sorted([x for x in led if x["strategy"] == key], key=lambda x: x["date"])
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
                    "so check the trades match the rules, then keep going")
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
    trend, wild, ratio = day_context(d5, day)
    rows = []
    for key, cut in (("A", False), ("A7", True)):
        if half:
            r = dict(decision="SKIP", why="Half day (NQ closes at 1:15 PM ET); the backtest skips half days.", side="", entry_time="", entry=None,
                     stop=None, target=None, exit_time="", exit=None, result="", pnl=0.0, range_pts=None)
        else:
            r = simulate(bars, trend, wild, ratio, cut)
        rows.append({"key": f"{day.date()}|{key}", "date": str(day.date()), "strategy": key, "trend": "up" if trend > 0 else "down", **r})
    led = json.load(open(LEDGER)) if LEDGER.exists() else []
    led = [x for x in led if x["date"] != str(day.date())] + rows
    led.sort(key=lambda x: (x["date"], x["strategy"]))
    tot = {"A": 0.0, "A7": 0.0}
    for x in led:
        tot[x["strategy"]] = round(tot[x["strategy"]] + x["pnl"], 2)
        x["total"] = tot[x["strategy"]]
    def say(r):
        if r["decision"] == "TRADE":
            return f"{r['side'].lower()} at {r['entry']:,.2f} ({r['entry_time']}), out at {r['exit']:,.2f} ({r['result']}, {r['exit_time']}): {'+' if r['pnl'] >= 0 else '-'}${abs(r['pnl']):,.0f}"
        return f"no trade ({(r['why'] or r['decision'].lower()).rstrip('.')})"
    a_, a7 = rows
    line = (f"{day:%a %b %-d} paper result, 1 MNQ. A: {say(a_)}. A7: {say(a7)}. "
            f"Running totals: A {'+' if tot['A'] >= 0 else '-'}${abs(tot['A']):,.0f}, A7 {'+' if tot['A7'] >= 0 else '-'}${abs(tot['A7']):,.0f}.")
    if not a.dry:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        led.sort(key=lambda x: (x["date"], x["strategy"] == "A"), reverse=True)  # newest day first, A above A7
        json.dump(led, open(LEDGER, "w"), indent=1)
    print(line)


if __name__ == "__main__":
    main()
