"""Paper signal and ledger for W, the weak-close bounce (round 17), on 1 MES. Advice only, never places orders.

Rule   : a session runs 18:00 to 16:00 New York. If the last full session closed in the bottom 30% of its high-low range and the S&P 500 is above
         its 200-day average, buy 1 MES at the 18:00 reopen and sell at 09:00 the next morning. No stop, no target. $5 a point, $4 costs per round trip.
Skips  : nights that lead into a holiday or a half day (the backtest keeps full sessions only).
Data   : Yahoo hourly bars (the same bar size as the backtest) of the actual front contract (ESH27.CME and so on), so that one session never mixes two
         contracts. ES=F switches contract in the middle of a session on roll days and shows a false jump of about 60 points. It is only used for
         sessions whose contract Yahoo no longer lists, and there the Monday and Tuesday of expiry week are left out. Also ^GSPC daily closes for the average.
Run once after 16:15 on a weekday: it scores the night that ended this morning and says what to do tonight.
Usage  : python3 weak_close.py [--dry] [--history 2025-07-01 2026-12-31]
Own ledger file (results/dashboard/paper_w.json), so the A/A7/D/B-half ledger is never touched."""
import argparse
import json
from pathlib import Path

import pandas as pd

LEDGER = Path(__file__).resolve().parent.parent / "results" / "dashboard" / "paper_w.json"
START = "2027-01-04"            # first session that can hold a paper trade
MULT, COST, LEVEL = 5.0, 4.0, .30
ROOT, INDEX = "ES", "^GSPC"      # plan_paper.py switches these to NQ and ^NDX
# sessions that are closed or end early (CME equity index futures): never traded, never used as a signal
SHORT = {"2025-07-03", "2025-07-04", "2025-09-01", "2025-11-27", "2025-11-28", "2025-12-24", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-11-27", "2026-12-24", "2026-12-25",
         "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06", "2027-11-25", "2027-11-26", "2027-12-24"}


def yahoo(sym, interval, period):
    import yfinance as yf
    d = yf.download(sym, interval=interval, period=period, progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    return d[["Open", "High", "Low", "Close"]].dropna()


def front(day):
    """(contract ticker, roll risk) for the session ending on `day`: the next contract from the Wednesday of expiry week, as in the backtest data."""
    for y in (day.year, day.year + 1):
        for m, c in ((3, "H"), (6, "M"), (9, "U"), (12, "Z")):
            third = pd.Timestamp(y, m, 1); third += pd.Timedelta(days=(4 - third.dayofweek) % 7 + 14)
            if day < third - pd.Timedelta(days=2):
                return f"{ROOT}{c}{y % 100:02d}.CME", day >= third - pd.Timedelta(days=4)


def hourly(period):
    """Hourly bars with each session taken from one contract; `mix` marks sessions that ES=F may have stitched together."""
    days = lambda d: (d.index.tz_convert("America/New_York") + pd.Timedelta(hours=6)).tz_localize(None).normalize()
    c = yahoo(f"{ROOT}=F", "1h", period); k = {d: front(d) for d in days(c).unique()}; now = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize(); out = []
    need = {v[0] for d, v in k.items() if d >= now - pd.Timedelta(days=75)}
    for tic in sorted({v[0] for v in k.values()}):
        x = yahoo(tic, "1h", "60d") if tic in need else c.iloc[:0]; mine = [d for d, v in k.items() if v[0] == tic]
        if len(x):
            dx = days(x); got = set(dx); out.append(x[dx.isin(mine)].assign(mix=False)); mine = [d for d in mine if d not in got]
        dc = days(c); z = c[dc.isin(mine)]; out.append(z.assign(mix=[k[d][1] for d in days(z)]))
    return pd.concat(out).sort_index()


def sessions(period="60d"):
    """One row per session (named by the day it ends): open at 18:00, price at 09:00, high, low, close at 16:00."""
    d = hourly(period); t = d.index.tz_convert("America/New_York"); d = d[(t.hour < 16) | (t.hour >= 18)]; t = d.index.tz_convert("America/New_York"); day = (t + pd.Timedelta(hours=6)).tz_localize(None).normalize(); now = pd.Timestamp.now(tz="America/New_York")
    d = d.assign(h=(t.hour - 18) % 24, day=day); d = d[d.day.dt.dayofweek < 5]; g = d.groupby("day"); s = pd.DataFrame({"open": g.Open.first(), "high": g.High.max(), "low": g.Low.min(), "close": g.Close.last(), "first": g.h.min(), "last": g.h.max(), "bars": g.size(), "mix": g.mix.max().astype(bool)})
    s["nine"] = d[d.h <= 14].groupby("day").Close.last(); s["nine_h"] = d[d.h <= 14].groupby("day").h.max(); s["low_nine"] = d[d.h <= 14].groupby("day").Low.min()
    s["full"] = (s["first"] == 0) & (s["last"] == 21) & (s.bars >= 19) & ~s["mix"] & ~s.index.strftime("%Y-%m-%d").isin(list(SHORT)); today = now.tz_localize(None).normalize()
    if now.hour * 60 + now.minute < 970 and today in s.index:
        s.loc[today, "full"] = False                       # still trading, or the last bar may still move
    s["pos"] = (s.close - s.low) / (s.high - s.low); return s


def trend():
    c = yahoo(INDEX, "1d", "5y")["Close"]; c.index = pd.DatetimeIndex(c.index).tz_localize(None).normalize(); return pd.DataFrame({"close": c, "avg": c.rolling(200).mean()}).dropna()


def next_day(d):
    d += pd.Timedelta(days=1)
    while d.dayofweek >= 5:
        d += pd.Timedelta(days=1)
    return d


def signal(s, tr, day):
    """Decision for the session that ends on `day`, from the last full session before it: (go, why, signal session)."""
    p = s[(s.index < day) & s.full]
    if not len(p):
        return None, "no finished session in the data", None
    q, x = p.index[-1], p.iloc[-1]; t = tr[tr.index <= q]
    if not len(t) or t.index[-1] != q:
        return None, f"no S&P 500 close for {q:%a %b %-d} in the data yet", q
    t = t.iloc[-1]; up = t.close > t.avg; where = f"closed {x['pos']:.0%} of the way up its range"
    if f"{day:%Y-%m-%d}" in SHORT:
        return False, f"{day:%a %b %-d} is a holiday or half day", q
    if x["pos"] >= LEVEL:
        return False, f"{q:%a %b %-d} {where}, not in the bottom 30%", q
    return (True, f"{q:%a %b %-d} {where}, and the S&P is above its 200-day average", q) if up else (False, f"{q:%a %b %-d} {where}, but the S&P is below its 200-day average", q)


def score(s, tr, day):
    """Ledger row for the session ending on `day`, or None while the data is missing."""
    go, why, q = signal(s, tr, day)
    if go is None or (go and (day not in s.index or s.loc[day, "first"] != 0 or s.loc[day, "nine_h"] != 14)):
        return None
    r = {"key": f"{day.date()}|W", "date": str(day.date()), "strategy": "W", "decision": "TRADE" if go else "NO TRADE", "why": why, "entry": None, "exit": None, "pnl": 0.0}
    if go:
        e, x = float(s.loc[day, "open"]), float(s.loc[day, "nine"]); r.update(entry=round(e, 2), exit=round(x, 2), pnl=round((x - e) * MULT - COST, 2))
    return r


def money(v):
    return f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--history", nargs=2); a = ap.parse_args(); tr = trend(); s = sessions("2y" if a.history else "60d")
    if a.history:
        rows = [score(s, tr, d) for d in s[a.history[0]:a.history[1]].index if s.loc[d, "full"]]; t = pd.DataFrame([r for r in rows if r]); print(t[t.decision == "TRADE"].to_csv(index=False)); return
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize(); led = json.load(open(LEDGER)) if LEDGER.exists() else []; have = {r["date"] for r in led}; new, late = [], []
    for d in pd.bdate_range(START, today):                # also catches up on any missed run
        if str(d.date()) not in have and f"{d:%Y-%m-%d}" not in SHORT:
            r = score(s, tr, d); (new if r else late).append(r or d)
    led = sorted(led + new, key=lambda r: r["date"]); tot = 0.0
    for r in led:
        tot = round(tot + r["pnl"], 2); r["total"] = tot
    if not a.dry and new:
        LEDGER.parent.mkdir(parents=True, exist_ok=True); json.dump(led, open(LEDGER, "w"), indent=1)
    for r in new:
        print(f"Night into {pd.Timestamp(r['date']):%a %b %-d}: " + (f"bought {r['entry']:,.2f} at 18:00, sold {r['exit']:,.2f} at 09:00, {money(r['pnl'])}." if r["decision"] == "TRADE" else f"no trade ({r['why']})."))
    for d in late:
        print(f"Night into {d:%a %b %-d}: not scored, the data is missing. It will be retried on the next run.")
    n = [r for r in led if r["decision"] == "TRADE"]; print(f"Running total since Jan 4: {money(tot)} on {len(n)} trades, {sum(r['pnl'] > 0 for r in n)} won.")
    day = next_day(today); base = s[s.full]; fresh = len(base) and (base.index[-1] == today or f"{today:%Y-%m-%d}" in SHORT or today.dayofweek >= 5)
    go, why, _ = signal(s, tr, day); when = "Sunday" if day.dayofweek == 0 else "tonight"
    print(f"Next ({when} 18:00 into {day:%a %b %-d}): " + ("UNKNOWN, today's session is not finished in the data." if not fresh else f"UNKNOWN, {why}." if go is None else f"{'BUY 1 MES at 18:00 New York, sell at 09:00' if go else 'NO TRADE'} ({why})."))


if __name__ == "__main__":
    main()
