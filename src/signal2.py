"""Daily paper-trading signal for the NQ strategies (advice only, never places orders).

  A  ORB 9:30: 15-minute range 9:30-9:45 ET; a 5-minute close outside it (9:50-11:00), only in
     the direction of the 20-day trend; stop one range-width from the entry; target 2x that;
     otherwise exit 16:00. Skip the day after a wild day (yesterday's range > 1.3x its 20-day
     average). Round 5: also skip unless the 9:30-9:45 candle itself moved with the trend
     (green for longs, red for shorts), and skip if the range is wider than 150 points
     (stop more than $300 away on 1 MNQ: too big for Lucid 25K's $1,000 max loss).
  B-half  ORB 9:00-11:00 (paper since Dec 28, 2026; round 15): an hourly close (12:00-15:00) outside the
     9:00-11:00 range, only with the 20-day trend and only if yesterday's VIX closed at 15+; stop half
     the range away; target HALF of B's old 1:1 target (a quarter of the range); otherwise exit 16:00.
     Skip Fed days and the day after a wild day.
  D  ORB 9:30-10:15 (paper since Dec 28, 2026; round 12, picked on 2010-18 only): first 5-minute close
     outside the 45-minute range from 10:15 to 11:00, either direction, but only the way the 9:30-10:15
     move went (a close the other way first = no trade); stop half the range away, cut to 0.39 x the
     20-day average range (about $300 on 1 MNQ now); target one full range from the entry; otherwise
     exit 16:00. Skip the day after a wild day.
  C  Noise-area momentum: at each :00 and :30 from 10:00 to 15:30, long if price is above the
     upper band (short below the lower band), only with the 20-day trend; exit when price is
     back inside max(band, VWAP); flat 16:00. Skip the day after a wild day.

Data: Yahoo Finance NQ=F 5-minute bars (about 10 minutes delayed) and ^VIX daily.
Writes results/dashboard/signal.json ({rows, meta}). Run any time after 9:50 ET. The newest Yahoo bar is
still forming, so A and A7 only look at finished 5-minute bars.
"""
import json
import sys

A_MAX_RANGE = 150.0  # points; 150 x $2 = $300 risk on 1 MNQ (round 5 cap for Lucid 25K)
CAP_ATR = 0.39       # D's stop cap as a share of the 20-day average range (round 7 / round 12)
B_TARGET = 0.5       # B-half: the target is this share of B's 1:1 distance (round 15)
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_v2 import FOMC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "dashboard"
OUT.mkdir(parents=True, exist_ok=True)
MNQ = 2.0
WILD = 1.3
# CME equity-futures early closes (1:15 PM ET). The backtests keep full sessions only, so these days
# are never traded and are left out of the trend / wild-day history too.
EARLY_CLOSE = {"2026-11-27", "2026-12-24", "2027-11-26"}


def load():
    import yfinance as yf
    df = yf.download("NQ=F", interval="5m", period="60d", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.index = df.index.tz_convert("America/New_York")
    vix = yf.download("^VIX", period="1mo", interval="1d", progress=False, auto_adjust=False)
    if isinstance(vix.columns, pd.MultiIndex):
        vix.columns = vix.columns.get_level_values(0)
    return df, vix["Close"].dropna()


def fmt(x):
    return f"{x:,.2f}"


def d_row(t, now, wild, ranges, atr, filters, today):
    """D (round 12): 9:30-10:15 range; first finished 5-minute close outside it from 10:15 to 11:00; trade it only if it
    goes the way the 9:30-10:15 move went; stop half the range (cut to CAP_ATR x the 20-day average range); target one range."""
    d = {"key": "D", "strategy": "D: ORB 9:30-10:15 (paper)", "date": str(today.date()), "filters": filters}
    done = t[t.index < now] if now.hour * 60 + now.minute < 960 else t
    m = done.index.hour * 60 + done.index.minute
    first = done[(m >= 570) & (m < 615)]
    if wild:
        return {**d, "status": "SKIP", "levels": "", "reason": f"Yesterday was a wild day (its range was {float(ranges.iloc[-1]) / atr:.1f}x normal). D skips the day after a wild day."}
    if len(first) < 9:
        so_far = f"Range so far {fmt(float(first['High'].max()))} / {fmt(float(first['Low'].min()))}" if len(first) else ""
        return {**d, "status": "WAIT", "levels": so_far, "reason": "The 9:30-10:15 range finishes at 10:15 ET. D can go either way: it trades the way the 9:30-10:15 move goes."}
    hi, lo = float(first["High"].max()), float(first["Low"].min()); rng = hi - lo
    raw = 0.5 * rng; cap = CAP_ATR * atr; risk = min(raw, cap)
    drive = float(first["Close"].iloc[-1]) - float(first["Open"].iloc[0]); way = 1 if drive > 0 else (-1 if drive < 0 else 0)
    ent = hi if way > 0 else lo
    levels = (f"Range {fmt(hi)} / {fmt(lo)} ({rng:,.2f} pts) | 9:30-10:15 move {'UP: longs only' if way > 0 else 'DOWN: shorts only' if way < 0 else 'flat'}"
              f" | Stop = entry {'-' if way > 0 else '+'} {risk:,.2f} pts" + (" (cut to the cap)" if risk < raw else "")
              + f" | Target = entry {'+' if way > 0 else '-'} {rng:,.2f} pts | Risk ${risk * MNQ:,.0f} per MNQ")
    after = done[(m >= 615) & (m < 660)]
    out = after[(after["Close"] > hi) | (after["Close"] < lo)]
    if way == 0 or risk < 1:
        return {**d, "status": "SKIP", "levels": levels, "reason": "The 9:30-10:15 move was flat, so D has no direction today."}
    if len(out):
        px = float(out["Close"].iloc[0]); s = 1 if px > hi else -1; ts = out.index[0] + pd.Timedelta(minutes=5)
        if s != way:
            return {**d, "status": "NO TRADE", "levels": levels, "range_high": round(hi, 2), "range_low": round(lo, 2),
                    "reason": f"The first 5-minute close outside the range ({fmt(px)} at {ts:%H:%M}) went against the 9:30-10:15 move, so no trade today."}
        return {**d, "status": "TRIGGERED", "levels": levels, "range_high": round(hi, 2), "range_low": round(lo, 2),
                "reason": f"5-minute close {fmt(px)} beyond the range at {ts:%H:%M} ET: {'long' if s > 0 else 'short'}. Stop {fmt(px - s * risk)}, target {fmt(px + s * rng)}, or exit at 16:00."}
    if now.hour * 60 + now.minute >= 660:
        return {**d, "status": "NO TRADE", "levels": levels, "range_high": round(hi, 2), "range_low": round(lo, 2), "reason": "No 5-minute close outside the range before 11:00."}
    return {**d, "status": "TAKE", "levels": levels, "range_high": round(hi, 2), "range_low": round(lo, 2),
            "reason": f"Enter on a 5-minute close {'above' if way > 0 else 'below'} {fmt(ent)} before 11:00 ET (a close past the other side first = no trade)."}


def main():
    df, vix = load()
    now = df.index.max()
    today = now.normalize()
    tod = df.index.hour * 60 + df.index.minute
    rth = df[(tod >= 570) & (tod < 960) & (df.index.dayofweek < 5)]
    days = sorted(set(rth.index.normalize()))
    prev_days = [d for d in days if d < today and str(d.date()) not in EARLY_CLOSE]
    g = rth[rth.index.normalize().isin(prev_days)].groupby(rth[rth.index.normalize().isin(prev_days)].index.normalize())
    closes, ranges = g["Close"].last(), g["High"].max() - g["Low"].min()
    atr = float(ranges.iloc[-20:].mean())
    prev_close = float(closes.iloc[-1])
    sma20 = float(closes.iloc[-20:].mean())
    trend = 1 if prev_close > sma20 else -1
    side_word = "LONG only" if trend > 0 else "SHORT only"
    wild = float(ranges.iloc[-1]) / atr > WILD
    vix_prev = float(vix[vix.index.normalize() < today.tz_localize(None)].iloc[-1]) if len(vix) else float("nan")
    fed = str(today.date()) in FOMC
    t = rth[rth.index.normalize() == today]
    t_all = df[df.index.normalize() == today]
    filters = (f"20-day trend {'UP' if trend > 0 else 'DOWN'} ({side_word}); yesterday's VIX {vix_prev:.1f}; "
               f"{'Fed day; ' if fed else ''}{'yesterday was a wild day (range ' + format(float(ranges.iloc[-1]) / atr, '.1f') + 'x normal): A, A7, D, B-half and C skip today' if wild else 'yesterday normal'}")
    rows = []
    ny_now = pd.Timestamp.now(tz="America/New_York")
    closed = ny_now.dayofweek < 5 and ny_now.normalize() > today and ny_now.hour * 60 + ny_now.minute >= 590
    half = str(today.date()) in EARLY_CLOSE
    if closed or half:
        why = (f"No NQ bars for today ({ny_now:%a %b %-d}) in the data: a market holiday, or the data feed is late."
               if closed else "Half day: NQ closes at 1:15 PM ET today. The backtests skip half days, so no paper trade.")
        day = str(ny_now.date()) if closed else str(today.date())
        rows = [{"key": k, "strategy": n, "date": day, "filters": filters, "status": "NO SESSION" if closed else "SKIP", "levels": "", "reason": why}
                for k, n in (("A", "A: ORB 9:30 (15-min range)"), ("A7", "A7: ORB 9:30, round 7 (paper)"),
                             ("D", "D: ORB 9:30-10:15 (paper)"), ("B-half", "B-half: ORB 9:00-11:00, half target (paper)"),
                             ("C", "C: Noise-area momentum"))]
        meta = [{"label": "Note", "value": f"Generated {ny_now:%Y-%m-%d %H:%M} ET. Paper trading only."}]
        (OUT / "signal.json").write_text(json.dumps({"rows": rows, "meta": meta}, default=str))
        print(("NO SESSION: " if closed else "HALF DAY: ") + why)
        return

    # ---- A: ORB 9:30 (as now: skip big ranges) and A7 (round 7: on big ranges cut the stop to the limit)
    def a_row(key, name, cut):
        a = {"key": key, "strategy": name, "date": str(today.date()), "filters": filters}

        # Yahoo's last bar is still forming (its close can still move), so A only uses finished bars
        done = t[t.index < now] if now.hour * 60 + now.minute < 960 else t
        first = done[(done.index.hour * 60 + done.index.minute) < 585]  # 9:30-9:44 bars
        if wild:
            a.update(status="SKIP", levels="", reason=f"Yesterday was a wild day (its range was {float(ranges.iloc[-1]) / atr:.1f}x normal). A skips the day after a wild day.")
        elif len(first) < 3:
            a.update(status="WAIT", levels="", reason="The 9:30-9:45 range is not finished yet.")
        else:
            hi, lo = float(first["High"].max()), float(first["Low"].min()); rng = hi - lo
            ent = hi if trend > 0 else lo
            drive = float(first["Close"].iloc[-1]) - float(first["Open"].iloc[0])
            after = done[((done.index.hour * 60 + done.index.minute) >= 585) & ((done.index.hour * 60 + done.index.minute) < 660)]
            trig = after[(after["Close"] > hi)] if trend > 0 else after[(after["Close"] < lo)]
            wrong = after[(after["Close"] < lo)] if trend > 0 else after[(after["Close"] > hi)]
            stop_pts = min(rng, A_MAX_RANGE) if cut else rng
            if rng > A_MAX_RANGE and not cut:
                status, reason = "SKIP", (f"The 9:30-9:45 range is {rng:,.2f} points, wider than {A_MAX_RANGE:.0f}. The stop would be ${rng * MNQ:,.0f} away on 1 MNQ, "
                                          "too big for the 25K account's $1,000 max loss, so A sits out.")
            elif drive * trend <= 0:
                status, reason = "SKIP", (f"The 9:30-9:45 candle was {'red' if drive < 0 else 'flat' if drive == 0 else 'green'}, against the trend "
                                          f"({'longs' if trend > 0 else 'shorts'} only today), so A sits out.")
            elif len(wrong) and (not len(trig) or wrong.index[0] < trig.index[0]):
                status, reason = "SKIP", "Price broke out against the trend first, so no trade today (the backtest takes only the first breakout)."
            elif len(trig):
                ts = trig.index[0] + pd.Timedelta(minutes=5)
                px = float(trig["Close"].iloc[0])
                status, reason = "TRIGGERED", (f"5-minute close {fmt(px)} beyond the range at {ts:%H:%M} ET. From that entry: stop {fmt(px - trend * stop_pts)}, "
                                               f"target {fmt(px + trend * 2 * rng)}, or exit at 16:00.")
            elif now.hour * 60 + now.minute >= 660:
                status, reason = "NO TRADE", "No breakout in the trend direction before 11:00."
            else:
                status, reason = "TAKE", f"Enter on a 5-minute close {'above' if trend > 0 else 'below'} {fmt(ent)} before 11:00 ET."
            a.update(status=status, reason=reason, range_high=round(hi, 2), range_low=round(lo, 2),
                     levels=f"Range {fmt(hi)} / {fmt(lo)} ({rng:,.2f} pts) | Entry: 5-min close {'above' if trend > 0 else 'below'} {fmt(ent)} | Stop = entry {'-' if trend > 0 else '+'} {stop_pts:,.2f} pts"
                     + (" (cut to the $300 limit)" if stop_pts < rng else "") + f" | Target = entry {'+' if trend > 0 else '-'} {2 * rng:,.2f} pts | Risk ${stop_pts * MNQ:,.0f} per MNQ"
                     + (" (wider than Lucid's $600 daily limit: that limit will act as the stop)" if stop_pts * MNQ > 600 else ""))

        return a
    rows.append(a_row("A", "A: ORB 9:30 (15-min range)", False))
    rows.append(a_row("A7", "A7: ORB 9:30, round 7 (paper)", True))

    # ---- D: 45-minute range 9:30-10:15, either side, only the way the 9:30-10:15 move went
    rows.append(d_row(t, now, wild, ranges, atr, filters, today))

    # ---- B-half: ORB 9:00-11:00 with half of B's 1:1 target (round 15)
    b = {"key": "B-half", "strategy": "B-half: ORB 9:00-11:00, half target (paper)", "date": str(today.date()), "filters": filters}
    rngbars = t_all[((t_all.index.hour * 60 + t_all.index.minute) >= 540) & ((t_all.index.hour * 60 + t_all.index.minute) < 660)]
    if fed or (vix_prev == vix_prev and vix_prev < 15) or wild:
        b.update(status="SKIP", levels="", reason="Fed day." if fed else (f"Yesterday's VIX was {vix_prev:.1f}, below 15." if vix_prev < 15 else
                 f"Yesterday was a wild day (its range was {float(ranges.iloc[-1]) / atr:.1f}x normal). B-half skips the day after a wild day."))
    elif now.hour * 60 + now.minute < 660:
        so_far = f"Range so far {fmt(float(rngbars['High'].max()))} / {fmt(float(rngbars['Low'].min()))}" if len(rngbars) else ""
        b.update(status="WAIT", levels=so_far, reason=f"The 9:00-11:00 range finishes at 11:00 ET. Today: {side_word}.")
    else:
        hi, lo = float(rngbars["High"].max()), float(rngbars["Low"].min()); rng = hi - lo
        risk = 0.5 * rng; tgt = B_TARGET * risk
        ent = hi if trend > 0 else lo
        b.update(status="TAKE", range_high=round(hi, 2), range_low=round(lo, 2),
                 reason=f"Enter only on an HOURLY close (12:00, 13:00, 14:00 or 15:00 ET) {'above' if trend > 0 else 'below'} {fmt(ent)}. Stop = entry {'-' if trend > 0 else '+'} {risk:,.2f} pts, target = entry {'+' if trend > 0 else '-'} {tgt:,.2f} pts, else out at 16:00.",
                 levels=f"Range {fmt(hi)} / {fmt(lo)} | Stop distance {risk:,.2f} pts (${risk * MNQ:,.0f} per MNQ) | Target {tgt:,.2f} pts (${tgt * MNQ:,.0f}), half of B's old 1:1 target"
                 + (" (wider than Lucid's $600 daily limit: that limit will act as the stop)" if risk * MNQ > 600 else ""))
    rows.append(b)

    # ---- C: noise-area momentum bands for each check time
    c = {"key": "C", "strategy": "C: Noise-area momentum", "date": str(today.date()), "filters": filters}
    opens = rth.groupby(rth.index.normalize())["Open"].first()
    checks = [f"{h}:{m:02d}" for h in range(10, 16) for m in (0, 30)]
    if wild:
        c.update(status="SKIP", levels="", reason="Yesterday was a wild day. C skips the day after a wild day.")
    elif len(t) == 0:
        c.update(status="WAIT", levels="", reason="Waiting for the 9:30 open.")
    else:
        o = float(t["Open"].iloc[0])
        up_ref, lo_ref = max(o, prev_close), min(o, prev_close)
        parts = []
        for ck in checks:
            hh, mm = map(int, ck.split(":"))
            # bar that closes at hh:mm is the 5-min bar starting 5 minutes earlier
            bt = (pd.Timestamp(f"2000-01-01 {hh:02d}:{mm:02d}") - pd.Timedelta(minutes=5)).time()
            mv = []
            for d in prev_days[-14:]:
                x = rth[(rth.index.normalize() == d) & (rth.index.time == bt)]
                if len(x):
                    mv.append(abs(float(x["Close"].iloc[0]) / float(opens.loc[d]) - 1))
            sig = 1.5 * float(np.mean(mv)) if mv else np.nan
            ub, lb = up_ref * (1 + sig), lo_ref * (1 - sig)
            parts.append(f"{ck} {'above ' + fmt(ub) if trend > 0 else 'below ' + fmt(lb)}")
        c.update(status="WATCH", reason=f"{side_word}. At each check time, enter if the 5-min close is beyond that time's band; exit at a check when price is back inside the band or on the wrong side of VWAP; flat by 16:00.",
                 levels=" | ".join(parts))
    rows.append(c)

    meta = [{"label": "signal2.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
            {"label": "Data", "value": "Yahoo Finance NQ=F 5-minute bars (about 10 minutes delayed) and ^VIX daily close"},
            {"label": "Note", "value": f"Generated {pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d %H:%M} ET from data up to {now:%H:%M} ET. Paper trading only: 1 MNQ per strategy."}]
    (OUT / "signal.json").write_text(json.dumps({"rows": rows, "meta": meta}, default=str))
    for r in rows:
        print(f"[{r['strategy']}] {r['status']}: {r['reason']}\n    {r.get('levels', '')}")
    print("Filters:", filters)


if __name__ == "__main__":
    main()
