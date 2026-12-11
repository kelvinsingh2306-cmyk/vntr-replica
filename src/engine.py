"""Bar-by-bar intraday backtester for a two-leg (NQ + gold) micro futures book.

Key differences from the TikTok "VNTR" backtest:
  * The daily stop is enforced INSIDE the day, bar by bar, using each bar's worst
    price, not by flooring the day's closing P&L afterwards.
  * Commissions and slippage are charged on every fill.
  * When a stop and a target fall inside the same bar, the stop is assumed hit first.
"""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

# Contract specs (micros)
SPECS = {
    "NQ": {"mult": 2.0, "tick": 0.25},   # MNQ: $2 per index point
    "GC": {"mult": 10.0, "tick": 0.10},  # MGC: $10 per $1 move
}
COMMISSION_RT = 1.50   # $ round trip per micro contract (Topstep-style all-in, approx.)
SLIP_TICKS = 1         # ticks of slippage per side on market/stop fills

# Session windows in ET: (first hour, last hour) inclusive. The NQ window 9-15 means
# 9:00 to 16:00 ET. Works for any bar size (1-minute bars, 5-minute bars, 1-hour bars).
WINDOWS = {"NQ": (9, 15), "GC": (8, 12)}


@dataclass
class LegResult:
    close_pnl: np.ndarray      # $ P&L (realized + open) at each bar close, per day path
    worst_pnl: np.ndarray      # $ worst P&L reached inside each bar
    trades: int


def _session_bars(df, sym):
    lo, hi = WINDOWS[sym]
    tod = df.index.hour * 60 + df.index.minute
    d = df[(tod >= lo * 60) & (tod < (hi + 1) * 60) & (df.index.dayofweek < 5)].copy()
    d["date"] = d.index.date
    return d


def bar_minutes(df):
    """Bar size in minutes (median spacing of timestamps)."""
    return max(1, int(round(pd.Series(df.index[:2000]).diff().median().total_seconds() / 60)))


# ---------------------------------------------------------------- strategies
# Each strategy walks the day's bars and returns per-bar close/worst P&L in POINTS
# for 1 contract, before costs, plus the number of round trips.

def strat_orb(bars, p):
    """Opening range breakout, confirmed on the close.

    Range = first `or_bars` HOURS of the session (or_bars x bars-per-hour bars).
    `entry`: "hour" only lets a trade start on a bar that closes on the hour (the hourly
    rule, even on minute data); "bar" lets any bar's close trigger it (fastest entry). Enter at the CLOSE of the first bar that closes beyond the
    range (no intrabar guessing about entry). Stop = `stop_frac` x range from entry, target =
    `tp_r` x stop distance. If stop and target fall in the same bar, the stop is taken.
    One trade per day; anything open is closed at the session's last close."""
    o, h, l, c = (bars[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    n = len(c)
    k = p.get("_k", p.get("or_bars", 1) * p.get("_bph", 1))
    entry_ok = p.get("_entry_ok")
    if entry_ok is None or p.get("entry", "hour") == "bar":
        entry_ok = np.ones(n, dtype=bool)
    close_pts = np.zeros(n); worst_pts = np.zeros(n)
    if k < 1 or n <= k + 1:
        return close_pts, worst_pts, 0
    rh, rl = h[:k].max(), l[:k].min()
    rng = rh - rl
    if rng <= 0:
        return close_pts, worst_pts, 0
    risk = rng * p.get("stop_frac", 1.0)
    side = p.get("side", "both")
    pos = 0; entry = stop = tgt = 0.0; realized = 0.0; trades = 0; done = False
    for i in range(k, n):
        if pos != 0:
            worst = (l[i] - entry) if pos > 0 else (entry - h[i])
            hit_stop = (l[i] <= stop) if pos > 0 else (h[i] >= stop)
            hit_tgt = (h[i] >= tgt) if pos > 0 else (l[i] <= tgt)
            if hit_stop:
                px = min(stop, o[i]) if pos > 0 else max(stop, o[i])  # gaps fill at the open
                realized += (px - entry) * pos; pos = 0; done = True
                worst_pts[i] = close_pts[i] = realized; continue
            if hit_tgt:
                worst_pts[i] = realized + min(0.0, worst)
                px = max(tgt, o[i]) if pos > 0 else min(tgt, o[i])
                realized += (px - entry) * pos; pos = 0; done = True
                close_pts[i] = realized; continue
            worst_pts[i] = realized + worst
            close_pts[i] = realized + (c[i] - entry) * pos
            continue
        worst_pts[i] = close_pts[i] = realized
        if done or i == n - 1 or not entry_ok[i]:
            continue
        if c[i] > rh and side in ("both", "long"):
            pos, entry = 1, c[i]; stop, tgt = entry - risk, entry + p["tp_r"] * risk; trades += 1
        elif c[i] < rl and side in ("both", "short"):
            pos, entry = -1, c[i]; stop, tgt = entry + risk, entry - p["tp_r"] * risk; trades += 1
    return close_pts, worst_pts, trades


def strat_vwap(bars, p):
    """VWAP trend: after the first bar, go with price vs session VWAP when the distance
    exceeds `band` x first-bar range; exit when price closes back through VWAP or at a
    hard stop of `stop_r` x first-bar range. Up to `max_trades` round trips."""
    o, h, l, c, v = (bars[k].to_numpy() for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c)
    close_pts = np.zeros(n); worst_pts = np.zeros(n)
    if n < 3:
        return close_pts, worst_pts, 0
    tp = (h + l + c) / 3
    vol = np.where(v > 0, v, 1)
    vwap = np.cumsum(tp * vol) / np.cumsum(vol)
    b = p.get("_bph", 1)
    unit = max(h[:b].max() - l[:b].min(), 1e-9)
    pos = 0; entry = stop = 0.0; realized = 0.0; trades = 0
    for i in range(b, n):
        if pos != 0:
            worst = (l[i] - entry) if pos > 0 else (entry - h[i])
            if (pos > 0 and l[i] <= stop) or (pos < 0 and h[i] >= stop):
                px = min(stop, o[i]) if pos > 0 else max(stop, o[i])
                realized += (px - entry) * pos; pos = 0
                worst_pts[i] = close_pts[i] = realized; continue
            worst_pts[i] = realized + worst
            if (pos > 0 and c[i] < vwap[i]) or (pos < 0 and c[i] > vwap[i]):
                realized += (c[i] - entry) * pos; pos = 0
                close_pts[i] = realized; continue
            close_pts[i] = realized + (c[i] - entry) * pos
            continue
        worst_pts[i] = close_pts[i] = realized
        if trades >= p.get("max_trades", 2) or i == n - 1:
            continue
        d = (c[i] - vwap[i]) / unit
        if d > p["band"]:
            pos, entry, stop = 1, c[i], c[i] - p["stop_r"] * unit; trades += 1
        elif d < -p["band"]:
            pos, entry, stop = -1, c[i], c[i] + p["stop_r"] * unit; trades += 1
    return close_pts, worst_pts, trades


STRATS = {"orb": strat_orb, "vwap": strat_vwap}


# ---------------------------------------------------------------- per-leg daily paths

def leg_paths(df, sym, strat, params, qty):
    """Return {date: (bar_end_minute_of_day, close_$, worst_$, trades)} for one leg, after costs."""
    spec = SPECS[sym]
    cost_per_rt = COMMISSION_RT + 2 * SLIP_TICKS * spec["tick"] * spec["mult"]
    bm = bar_minutes(df)
    bph = max(1, 60 // bm)
    out = {}
    for day, bars in _session_bars(df, sym).groupby("date"):
        end_min = (bars.index.hour * 60 + bars.index.minute).to_numpy() + bm
        or_end = (WINDOWS[sym][0] + params.get("or_bars", 1)) * 60
        p = {**params, "_bph": bph, "_k": int((end_min <= or_end).sum()), "_entry_ok": (end_min % 60) == 0}
        cp, wp, tr = STRATS[strat](bars, p)
        cost = tr * cost_per_rt * qty
        # charge costs at the bar of entry onward (approximate: from first non-zero bar)
        nz = np.flatnonzero((cp != 0) | (wp != 0))
        cost_path = np.zeros(len(cp))
        if tr and len(nz):
            cost_path[nz[0]:] = cost
        mult = spec["mult"] * qty
        out[day] = (end_min, cp * mult - cost_path, wp * mult - cost_path, tr)
    return out


def combine_days(legs, daily_stop=None):
    """Combine leg paths into one daily P&L series.

    daily_stop: positive $ amount. Enforced bar by bar on combined WORST P&L; when hit,
    the book is flattened at -daily_stop minus one extra tick of slippage per contract.
    Returns DataFrame indexed by date with pnl, stopped, trades, and the TikTok-style
    post-hoc clip for comparison."""
    days = sorted(set().union(*[set(l["paths"]) for l in legs]))
    rows = []
    for d in days:
        hours = sorted(set().union(*[set(l["paths"][d][0].tolist()) for l in legs if d in l["paths"]]))
        close = np.zeros(len(hours)); worst = np.zeros(len(hours)); trades = 0; extra_slip = 0.0
        for leg in legs:
            if d not in leg["paths"]:
                continue
            hrs, cp, wp, tr = leg["paths"][d]
            trades += tr
            spec = SPECS[leg["sym"]]
            extra_slip += spec["tick"] * spec["mult"] * leg["qty"]
            last_c = 0.0
            idx = {hh: j for j, hh in enumerate(hrs)}
            for j, hh in enumerate(hours):
                if hh in idx:
                    last_c = cp[idx[hh]]
                    close[j] += cp[idx[hh]]; worst[j] += wp[idx[hh]]
                else:  # leg finished for the day (or not started): carry its last value
                    close[j] += last_c; worst[j] += last_c
        final = close[-1]
        stopped = False
        pnl = final
        if daily_stop is not None:
            hit = np.flatnonzero(worst <= -daily_stop)
            if len(hit):
                stopped = True
                pnl = -daily_stop - extra_slip
        rows.append({"date": pd.Timestamp(d), "pnl": pnl, "no_stop": final, "stopped": stopped,
                     "trades": trades,
                     "tiktok_clip": max(final, -daily_stop) if daily_stop else final})
    return pd.DataFrame(rows).set_index("date")


def run_book(data, book, daily_stop=1500):
    legs = []
    for leg in book:
        paths = leg_paths(data[leg["sym"]], leg["sym"], leg["strat"], leg["params"], leg["qty"])
        legs.append({**leg, "paths": paths})
    return combine_days(legs, daily_stop)


# ---------------------------------------------------------------- stats

def stats(pnl: pd.Series):
    pnl = pnl.astype(float)
    eq = pnl.cumsum()
    dd = eq - eq.cummax()
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    sd = pnl.std()
    return {
        "days": int(len(pnl)),
        "net": float(pnl.sum()),
        "avg_day": float(pnl.mean()),
        "std_day": float(sd),
        "sharpe": float(np.sqrt(252) * pnl.mean() / sd) if sd > 0 else 0.0,
        "win_rate": float((pnl > 0).mean()),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "profit_factor": float(wins.sum() / -losses.sum()) if len(losses) and losses.sum() < 0 else float("inf"),
        "max_dd": float(dd.min()),
    }
