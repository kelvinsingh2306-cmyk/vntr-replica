"""Paper account for the round 19 plan: the morning breakout (D) and the weak-close bounce on MNQ (W) on a pretend Lucid Flex 50K. Paper only, never places orders.

W    : as weak_close.py, but on MNQ, with the Nasdaq 100 above its own 200-day average and a stop of half the average range of the last 20 full sessions.
D    : taken from the 4:20 PM paper ledger (paper_ledger.json), which scores it on 1 MNQ.
Size : a trade risks 10% of the loss room left in the evaluation, 5% once funded, in whole micros. One micro is the minimum, if its full stop fits in 95% of the room.
       Funded accounts hold at most 20 micros (Lucid's limit at under $1,000 profit).
Account: target $3,000, loss limit $2,000 below the highest daily close, locking at +$100; best day at most 40% of the profit to pass. Funded: a payout needs 5 days of
       $150 or more, pays half the profit (at most $2,000, at least $500), trader keeps 90%, then the floor sits at +$100; five payouts end the account.
       Trading stops for the day once the day's goal is reached. Fee $88.90. An account with no trade for 15 sessions (usually because one micro no longer fits) is given up. A failed or finished account is followed by a new pretend evaluation.
Run after 16:20 on weekdays: python3 plan_paper.py [--dry]. Writes results/dashboard/paper_plan.json. Every run replays the account from the saved trades."""
import argparse, json
from pathlib import Path
import pandas as pd
import weak_close as W
DASH = W.LEDGER.parent; LEDGER, DLED = DASH / "paper_plan.json", DASH / "paper_ledger.json"
START = "2027-01-04"; FEE, M, T, LOCK, CONS, KMAX = 88.9, 2000., 3000., 100., .4, 20; MULT, COST = 2.0, 2.5


def size(share, room, risk):
    n = int(min(share * room, .95 * room) // risk); return min(max(n, 1 if risk < .95 * room else 0), KMAX)


def account(days):
    """days: [{date, trades: [{s, pnl, risk}]}] per micro. Returns the log and the current state. Same order of checks as round19_plan.life."""
    def new(): return dict(phase="evaluation", bal=0., peak=0., best=0., good=0, cyc=0., pays=0, low=-1e9, idle=0)
    a = new(); cash = -FEE; log = []; hist = dict(evaluations=1, passed=0, failed=0, payouts=0, paid=0.)
    for d in days:
        ev = a["phase"] == "evaluation"; floor = max(min(a["peak"] - M, LOCK), a["low"]); room = a["bal"] - floor; goal = max(T, a["best"] / CONS) if ev else 1e9; g = max(min(goal - a["bal"], CONS * T), 1.) if ev else 1e9
        if ev: g = min(max(goal - a["bal"], 1.), CONS * T)
        p = 0.; out = []; broke = False; notes = []
        for t in d["trades"]:
            n = size(.10 if ev else .05, room + p, t["risk"]) if room + p > 0 and p < g and not broke else 0
            if not n: out.append({**t, "n": 0, "usd": 0.}); continue
            x = t["pnl"] * n
            if p + x >= g: x = g - p
            p += x; broke = p <= -room; out.append({**t, "n": n, "usd": round(x, 2)})
        a["bal"] += p; traded = any(t["n"] for t in out)
        if traded:
            a["peak"] = max(a["peak"], a["bal"]); a["best"] = max(a["best"], p); a["cyc"] += p; a["good"] += p >= 150
        a['idle'] = 0 if traded else a['idle'] + 1
        if a['idle'] >= 15:
            notes.append('GIVEN UP: 15 sessions without a trade that fits. A new pretend evaluation starts next session.'); hist['failed'] += 1; hist['evaluations'] += 1; cash -= FEE; a = new()
        elif broke or (not ev and traded and a["bal"] <= max(min(a["peak"] - M, LOCK), a["low"])):
            notes.append("FAILED: the loss limit was hit. A new pretend evaluation starts next session."); hist["failed"] += 1; hist["evaluations"] += 1; cash -= FEE; a = new()
        elif ev and traded and a["bal"] >= goal - .01 and a["best"] <= CONS * a["bal"] + .01:
            notes.append("PASSED the evaluation. The pretend funded account starts at zero."); hist["passed"] += 1; a = new(); a["phase"] = "funded"
        elif not ev and a["good"] >= 5 and a["cyc"] > 0 and (q := min(2000., .5 * a["bal"])) >= 500:
            notes.append(f"PAYOUT: ${q:,.0f}, of which ${q * .9:,.0f} is the trader's."); cash += q * .9; hist["payouts"] += 1; hist["paid"] += q * .9; a["bal"] -= q; a["pays"] += 1; a["good"] = 0; a["cyc"] = 0.; a["low"] = LOCK
            if a["pays"] >= 5 or a["bal"] <= LOCK: notes.append("The account is finished. A new pretend evaluation starts next session."); hist["evaluations"] += 1; cash -= FEE; a = new()
        log.append({"date": d["date"], "trades": out, "day": round(p, 2), "phase": a["phase"], "balance": round(a["bal"], 2), "floor": round(max(min(a["peak"] - M, LOCK), a["low"]), 2), "cash": round(cash, 2), "notes": notes})
    return log, a, dict(hist, cash=round(cash, 2))


def nasdaq(period="60d"):
    W.ROOT, W.INDEX = "NQ", "^NDX"; s = W.sessions(period); r = (s.high - s.low).where(s.full); s["atr"] = r.shift(1).rolling(20, min_periods=12).mean(); return s, W.trend()


def stop_for(s, day):
    r = s[(s.index < day) & s.full]; r = (r.high - r.low).tail(20); return .5 * r.mean() if len(r) >= 12 else None


def bounce(s, tr, day):
    """(trade or None, reason) for the night into `day`; raises LookupError while the data is missing."""
    go, why, _ = W.signal(s, tr, day); st = stop_for(s, day)
    if go is None or (go and (st is None or day not in s.index or s.loc[day, "first"] != 0 or s.loc[day, "nine_h"] != 14)): raise LookupError(why)
    if not go: return None, why
    x = s.loc[day]; hit = x.low_nine <= x.open - st; px = x.open - st if hit else x.nine
    return {"s": "W", "pnl": round((px - x.open) * MULT - COST, 2), "risk": round(st * MULT + COST, 2), "entry": round(float(x.open), 2), "exit": round(float(px), 2), "how": "stop" if hit else "09:00"}, why


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); o = ap.parse_args(); s, tr = nasdaq(); today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    old = json.load(open(LEDGER))["days"] if LEDGER.exists() else []; have = {d["date"]: d for d in old}; D = {r["date"]: r for r in json.load(open(DLED)) if r["strategy"] == "D"}; m = W.money; wait = None
    for day in pd.bdate_range(START, today):              # in order; stops at the first day that cannot be scored yet
        k = str(day.date())
        if k in have: continue
        short = k in W.SHORT; d = D.get(k)
        if short and not d: continue
        try: w, why = (None, "holiday or half day") if short else bounce(s, tr, day)
        except LookupError as e: wait = f"{day:%a %b %-d}: the bounce cannot be scored yet ({e})."; break
        if not d or d["decision"] == "NO DATA": wait = f"{day:%a %b %-d}: the breakout is not in the 4:20 PM ledger yet."; break
        t = ([w] if w else []) + ([{"s": "D", "pnl": d["pnl"], "risk": round(abs(d["entry"] - d["stop"]) * MULT + COST, 2), "entry": d["entry"], "exit": d["exit"], "how": d["result"]}] if d["decision"] == "TRADE" else [])
        have[k] = {"date": k, "trades": t, "w_why": why, "d_why": d["why"]}; old.append(have[k])
    old.sort(key=lambda d: d["date"]); log, a, h = account(old)
    if not o.dry and old: json.dump({"days": old, "log": log, "totals": h}, open(LEDGER, "w"), indent=1)
    if log:
        x, y = log[-1], old[-1]; name = {"W": "Bounce", "D": "Breakout"}; done = {t["s"]: t for t in x["trades"]}; print(f"Session {pd.Timestamp(x['date']):%a %b %-d}:")
        for c in "WD": print(f"  {name[c]}: " + (f"{done[c]['n']} MNQ, in {done[c]['entry']:,.2f}, out {done[c]['exit']:,.2f} ({done[c]['how']}), {m(done[c]['usd'])}" if c in done and done[c]["n"] else "skipped, the stop does not fit the loss room or the day's goal was reached" if c in done else f"no trade ({y['w_why' if c == 'W' else 'd_why']})"))
        print(f"  Day {m(x['day'])}."); [print("  " + n) for n in x["notes"]]
    b, fl = a["bal"], max(min(a["peak"] - M, LOCK), a["low"]); print(f"Pretend Lucid Flex 50K ({a['phase']}): profit {m(b)}" + (f" of the {m(max(T, a['best'] / CONS))} target" if a["phase"] == "evaluation" else f", {a['good']} of 5 payout days") + f", loss room left ${b - fl:,.0f}.")
    u = [t for d in log for t in d["trades"] if t["n"]]; print(f"Since Jan 4: {len(u)} trades, {sum(t['usd'] > 0 for t in u)} won, {m(sum(t['usd'] for t in u))} in the account; {h['evaluations']} evaluation(s) started, {h['passed']} passed, {h['failed']} failed, {h['payouts']} payouts. Cash after fees: {m(h['cash'])}.")
    if wait: print("WAITING " + wait)
    day = W.next_day(today); base = s[s.full]; fresh = len(base) and (base.index[-1] == today or str(today.date()) in W.SHORT or today.dayofweek >= 5); go, why, _ = W.signal(s, tr, day); st = stop_for(s, day); when = "Sunday" if day.dayofweek == 0 else "tonight"
    if not fresh or go is None or not st: print(f"Next bounce: UNKNOWN ({why if fresh else 'today is not finished in the data'}).")
    elif go:
        r = st * MULT + COST; n = size(.10 if a["phase"] == "evaluation" else .05, b - fl, r); print(f"Next bounce ({when} 18:00 into {day:%a %b %-d}): " + (f"BUY {n} MNQ at 18:00 New York, stop {st:,.0f} points below the entry (${r * n:,.0f} risk), sell at 09:00 ({why})." if n else f"SKIP, one micro's ${r:,.0f} stop does not fit the loss room."))
    else: print(f"Next bounce ({when} 18:00 into {day:%a %b %-d}): NO TRADE ({why}).")


if __name__ == "__main__":
    main()
