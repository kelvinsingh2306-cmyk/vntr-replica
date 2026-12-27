"""Research round 2: the NQ opening range breakout on 8 years of 1-minute data (2019-2026).

What it does
  1. Rebuilds the current dashboard rule (2-hour range from 9:00 ET, entry on an hourly
     close outside it, stop 0.5x range, 1R target, 2 MNQ) and scores it year by year.
     2019 - Nov 2024 was never used to pick that rule, so it is a true blind test.
  2. Tests improvement ideas one at a time: regime filters (VIX, overnight gap, range
     size, trend, Fed days, weekday, breakout volume), exits (bigger targets, breakeven,
     trailing, partial profit), and risk-based sizing.
  3. Discipline: every idea is judged ONLY on 2019-2022 ("discovery"). An idea is kept
     only if it helps there in a pre-declared way. The keepers are then combined and
     scored once on 2023-2026 ("test"), which no choice looked at.

Writes results/research_v2.json and results/research_v2_daily.csv.
"""
import itertools
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, RES = ROOT / "data", ROOT / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import stats  # noqa: E402

MULT = 2.0                  # MNQ $ per point
COST_RT = 1.50 + 2 * 0.25 * MULT   # commission + 1 tick slippage each side, per contract
QTY = 2
DISC_END = pd.Timestamp("2022-12-31")   # discovery: 2019-2022; test: 2023 onward
NMIN = 420                  # 9:00-16:00 ET in minutes

# FOMC statement days (2 pm ET announcements), incl. the 2020 emergency moves on trading days.
FOMC = """2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
2027-01-27 2027-03-17 2027-04-28 2027-06-09 2027-07-28 2027-09-15 2027-10-27 2027-11-17""".split()  # 2027: federalreserve.gov calendar, read 2026-12-27


# ------------------------------------------------------------------ data -> day matrix

def build_days():
    df = pd.read_parquet(DATA / "NQ_1m_full.parquet")
    df.index = df.index.tz_convert("America/New_York")
    df = df[df.index.dayofweek < 5]
    tod = df.index.hour * 60 + df.index.minute - 9 * 60
    s = df[(tod >= 0) & (tod < NMIN)].copy()
    s["m"] = (s.index.hour * 60 + s.index.minute - 540).astype(int)
    s["d"] = s.index.normalize().tz_localize(None)
    days = np.array(sorted(s["d"].unique()))
    di = {d: i for i, d in enumerate(days)}
    O, H, L, C, V = (np.full((len(days), NMIN), np.nan) for _ in range(5))
    r = s["d"].map(di).to_numpy(); m = s["m"].to_numpy()
    for arr, col in ((O, "Open"), (H, "High"), (L, "Low"), (C, "Close"), (V, "Volume")):
        arr[r, m] = s[col].to_numpy()
    # keep full sessions only (drop half days / holidays with < 6 hours of bars)
    full = (~np.isnan(C)).sum(1) >= 360
    O, H, L, C, V, days = O[full], H[full], L[full], C[full], V[full], days[full]
    # fill gaps: carry the last close, a missing minute is a flat bar
    C = pd.DataFrame(C).ffill(axis=1).bfill(axis=1).to_numpy()
    for arr in (O, H, L):
        np.copyto(arr, C, where=np.isnan(arr))
    V = np.nan_to_num(V)
    # overnight session (18:00 prev day -> 9:00) for gap features
    return days, O, H, L, C, V, df


def features(days, O, H, L, C, V, df):
    f = pd.DataFrame(index=pd.DatetimeIndex(days))
    rth_open = O[:, 30]                       # 9:30 bar open
    close = C[:, -1]                          # 15:59 bar close (16:00)
    prev_close = np.r_[np.nan, close[:-1]]
    rng_day = H[:, 30:].max(1) - L[:, 30:].min(1)
    atr = pd.Series(rng_day).shift(1).rolling(20).mean().to_numpy()
    f["atr"] = atr
    f["gap_atr"] = (rth_open - prev_close) / atr
    sma20 = pd.Series(close).shift(1).rolling(20).mean().to_numpy()
    f["trend"] = np.sign(prev_close - sma20)  # +1 up trend, -1 down trend (known before today)
    sma50 = pd.Series(close).shift(1).rolling(50).mean().to_numpy()
    f["trend50"] = np.sign(prev_close - sma50)
    vix = pd.read_csv(DATA / "VIX_1d.csv", index_col=0, parse_dates=True)["Close"]
    vix_prev = vix.shift(1).reindex(f.index, method="ffill")   # yesterday's VIX close
    f["vix"] = vix_prev.to_numpy()
    f["dow"] = f.index.dayofweek
    f["fomc"] = f.index.isin(pd.to_datetime(FOMC))
    f["prev_ret_atr"] = (prev_close - np.r_[np.nan, prev_close[:-1]]) / atr
    return f


# ------------------------------------------------------------------ simulator

@numba.njit(cache=True)
def sim(O, H, L, C, V, or_start, or_end, last_entry, stop_frac, tp_r, be_at, trail_r, partial_r, side_mode,
        vol_ratio_min, vol_avg):
    """One trade per day max. Returns per-day arrays: pnl in points per contract (avg over the
    two halves when partial_r > 0), side, entry minute, risk points, breakout-bar volume ratio.

    or_start/or_end: minutes after 9:00 ET for the range. Entries only on hourly closes after
    the range (bar index i with (i+1) % 60 == 0), up to last_entry minute.
    tp_r: target in R (0 = no target, hold to 16:00). be_at: move stop to entry once price
    has gone be_at R in favour (0 = off). trail_r: trail the stop trail_r R behind the best
    price (0 = off). partial_r: take half off at partial_r R; the rest runs with stop at
    entry and the tp_r target (or to the close if tp_r = 0).
    side_mode: 0 both, 1 long only, -1 short only."""
    nd, nm = C.shape
    pnl = np.zeros(nd); side_out = np.zeros(nd); ent_m = np.full(nd, -1); risk_out = np.zeros(nd)
    vr_out = np.zeros(nd); mae_out = np.zeros(nd)
    for d in range(nd):
        rh = H[d, or_start:or_end].max(); rl = L[d, or_start:or_end].min(); rng = rh - rl
        if rng <= 0:
            continue
        risk = rng * stop_frac
        pos = 0; entry = 0.0; ei = -1
        for i in range(or_end, nm - 1):
            if (i + 1) % 60 != 0 or i + 1 > last_entry:
                continue
            # volume of the hour that closed
            hv = V[d, i - 59:i + 1].sum()
            vr = hv / vol_avg[d, (i + 1) // 60 - 1] if vol_avg[d, (i + 1) // 60 - 1] > 0 else 1.0
            if C[d, i] > rh and side_mode >= 0:
                if vr >= vol_ratio_min:
                    pos = 1; entry = C[d, i]; ei = i; vr_out[d] = vr
                break
            if C[d, i] < rl and side_mode <= 0:
                if vr >= vol_ratio_min:
                    pos = -1; entry = C[d, i]; ei = i; vr_out[d] = vr
                break
        if pos == 0:
            continue
        side_out[d] = pos; ent_m[d] = ei; risk_out[d] = risk
        stop = entry - pos * risk
        tgt = entry + pos * tp_r * risk if tp_r > 0 else np.nan
        part = entry + pos * partial_r * risk if partial_r > 0 else np.nan
        best = entry
        open_frac = 1.0; realized = 0.0; half_done = False
        for i in range(ei + 1, nm):
            o, h, l, c = O[d, i], H[d, i], L[d, i], C[d, i]
            adv = (entry - l) if pos > 0 else (h - entry)
            if open_frac > 0:
                mae_out[d] = max(mae_out[d], open_frac * adv - realized)
            # stop first (conservative)
            if (pos > 0 and l <= stop) or (pos < 0 and h >= stop):
                px = min(stop, o) if pos > 0 else max(stop, o)
                realized += open_frac * (px - entry) * pos; open_frac = 0.0; break
            if partial_r > 0 and not half_done and ((pos > 0 and h >= part) or (pos < 0 and l <= part)):
                px = max(part, o) if pos > 0 else min(part, o)
                realized += 0.5 * (px - entry) * pos; open_frac = 0.5; half_done = True
                stop = entry  # runner's stop moves to breakeven
            if tp_r > 0 and ((pos > 0 and h >= tgt) or (pos < 0 and l <= tgt)):
                px = max(tgt, o) if pos > 0 else min(tgt, o)
                realized += open_frac * (px - entry) * pos; open_frac = 0.0; break
            # update stops on the close of this bar (applies from the next bar)
            if pos > 0:
                best = max(best, h)
            else:
                best = min(best, l)
            fav = (best - entry) * pos
            if be_at > 0 and fav >= be_at * risk:
                if pos > 0:
                    stop = max(stop, entry)
                else:
                    stop = min(stop, entry)
            if trail_r > 0:
                ts = best - pos * trail_r * risk
                if pos > 0:
                    stop = max(stop, ts)
                else:
                    stop = min(stop, ts)
        if open_frac > 0:
            realized += open_frac * (C[d, nm - 1] - entry) * pos
        pnl[d] = realized
    return pnl, side_out, ent_m, risk_out, vr_out, mae_out


def hour_vol_avg(V):
    hv = V.reshape(V.shape[0], 7, 60).sum(2)            # volume per clock hour 9..15
    return pd.DataFrame(hv).shift(1).rolling(20, min_periods=5).mean().fillna(0).to_numpy()


BASE = dict(or_start=0, or_end=120, last_entry=360, stop_frac=0.5, tp_r=1.0, be_at=0.0, trail_r=0.0,
            partial_r=0.0, side_mode=0, vol_ratio_min=0.0)


def run(M, p, qty=None, risk_dollars=None, daily_stop=1500.0):
    """Daily $ P&L series after costs. qty fixed, or size so one stop costs ~risk_dollars."""
    O, H, L, C, V, va, idx = M
    q = {**BASE, **p}
    pts, side, em, risk, vr, mae = sim(O, H, L, C, V, q["or_start"], q["or_end"], q["last_entry"], q["stop_frac"],
                                  q["tp_r"], q["be_at"], q["trail_r"], q["partial_r"], q["side_mode"],
                                  q["vol_ratio_min"], va)
    traded = side != 0
    if risk_dollars:
        n = np.floor(risk_dollars / np.maximum(risk * MULT, 1e-9)).clip(0, 50)
    else:
        n = np.full(len(pts), qty or QTY, dtype=float)
    n = np.where(traded, n, 0)
    pnl = pts * MULT * n - COST_RT * n
    # $1,500 daily stop enforced inside the day: if the worst open loss reached it, the day
    # is flattened at -1,500 minus a tick per contract (even if the trade later recovered).
    hit = traded & (mae * MULT * n + COST_RT * n >= daily_stop)
    pnl = np.where(hit, -daily_stop - 0.25 * MULT * n, pnl)
    return pd.DataFrame({"pnl": pnl, "stopped": hit, "side": side, "entry_min": em, "risk_pts": risk, "qty": n, "vol_ratio": vr},
                        index=idx)


def split_stats(d):
    disc, test = d[d.index <= DISC_END], d[d.index > DISC_END]
    out = {}
    for name, x in (("discovery", disc), ("test", test), ("all", d)):
        s = stats(x["pnl"]); s["trades"] = int((x["side"] != 0).sum())
        tr = x[x["side"] != 0]["pnl"]
        s["per_trade"] = float(tr.mean()) if len(tr) else 0.0
        out[name] = s
    return out


def by_year(d):
    return {int(y): {"net": round(float(g["pnl"].sum())), "trades": int((g["side"] != 0).sum()),
                     "pf": round(stats(g["pnl"])["profit_factor"], 2)} for y, g in d.groupby(d.index.year)}


def fmt(s):
    return f"net {s['net']:>8,.0f}  PF {s['profit_factor']:.2f}  trades {s['trades']:>4}  $/trade {s['per_trade']:>6.1f}  maxDD {s['max_dd']:>7,.0f}"


def main():
    days, O, H, L, C, V, df = build_days()
    F = features(days, O, H, L, C, V, df)
    idx = pd.DatetimeIndex(days)
    va = hour_vol_avg(V)
    M = (O, H, L, C, V, va, idx)
    out = {"data": [str(idx.min().date()), str(idx.max().date())], "days": len(idx),
           "discovery": f"{idx.min().date()} to {DISC_END.date()}", "test": f"{(DISC_END + pd.Timedelta(days=1)).date()} to {idx.max().date()}"}

    # 1. baseline, year by year
    base = run(M, {})
    out["baseline"] = {"split": split_stats(base), "years": by_year(base)}
    print("BASELINE", fmt(out["baseline"]["split"]["all"]))
    for y, v in out["baseline"]["years"].items():
        print("  ", y, v)

    # 2. filters, judged on discovery only. A filter = a mask of days we are allowed to trade.
    tr = base[base["side"] != 0].join(F)
    disc_tr = tr[tr.index <= DISC_END]

    def bucket_table(col, bins, labels):
        t = tr.assign(b=pd.cut(tr[col], bins, labels=labels))
        rows = []
        for b, g in t.groupby("b", observed=True):
            gd, gt = g[g.index <= DISC_END], g[g.index > DISC_END]
            rows.append({"bucket": str(b), "disc_trades": len(gd), "disc_per_trade": round(gd["pnl"].mean(), 1) if len(gd) else None,
                         "test_trades": len(gt), "test_per_trade": round(gt["pnl"].mean(), 1) if len(gt) else None})
        return rows

    tr["or_atr"] = tr["risk_pts"] / 0.5 / tr["atr"]
    F["or_atr"] = np.nan
    tables = {
        "vix": bucket_table("vix", [0, 15, 20, 25, 30, 100], ["<15", "15-20", "20-25", "25-30", "30+"]),
        "gap_atr": bucket_table("gap_atr", [-9, -0.5, -0.15, 0.15, 0.5, 9], ["big down", "down", "flat", "up", "big up"]),
        "or_atr": bucket_table("or_atr", [0, 0.3, 0.45, 0.6, 0.8, 9], ["<0.3", "0.3-0.45", "0.45-0.6", "0.6-0.8", "0.8+"]),
        "entry_hour": bucket_table("entry_min", [0, 180, 240, 300, 360], ["12:00", "13:00", "14:00", "15:00"]),
        "dow": bucket_table("dow", [-1, 0, 1, 2, 3, 4], ["Mon", "Tue", "Wed", "Thu", "Fri"]),
        "vol_ratio": bucket_table("vol_ratio", [0, 0.8, 1.0, 1.25, 1.6, 99], ["<0.8", "0.8-1", "1-1.25", "1.25-1.6", "1.6+"]),
    }
    tr["aligned"] = tr["side"] * tr["trend"]
    tr["aligned50"] = tr["side"] * tr["trend50"]
    tables["with_trend"] = bucket_table("aligned", [-2, 0, 2], ["against 20-day trend", "with 20-day trend"])
    tables["with_trend50"] = bucket_table("aligned50", [-2, 0, 2], ["against 50-day trend", "with 50-day trend"])
    tables["side"] = bucket_table("side", [-2, 0, 2], ["short", "long"])
    tables["fomc"] = bucket_table("fomc", [-1, 0.5, 2], ["normal day", "Fed day"])
    out["filter_tables"] = tables
    for k, rows in tables.items():
        print(k)
        for r in rows:
            print("   ", r)

    # candidate filters as day masks (a day not allowed = no trade that day)
    or_atr_day = pd.Series((H[:, 0:120].max(1) - L[:, 0:120].min(1)), index=idx) / F["atr"]
    filt = {
        "VIX <= 25": F["vix"] <= 25,
        "VIX >= 15": F["vix"] >= 15,
        "skip big gaps (|gap| > 0.5 ATR)": F["gap_atr"].abs() <= 0.5,
        "range not huge (< 0.8 ATR)": or_atr_day < 0.8,
        "range not tiny (> 0.3 ATR)": or_atr_day > 0.3,
        "skip Fed days": ~F["fomc"],
        "skip Mondays": F["dow"] != 0,
    }
    side_filters = {"with 20-day trend only": F["trend"], "with 50-day trend only": F["trend50"]}
    rows = []
    disc_base = split_stats(base)["discovery"]
    for name, mask in filt.items():
        d = base.copy(); bad = ~mask.reindex(idx).fillna(False).to_numpy()
        d.loc[bad, ["pnl", "side"]] = 0
        s = split_stats(d)
        rows.append({"idea": name, **{f"{k}_{m}": s[k][m] for k in ("discovery", "test") for m in ("net", "profit_factor", "trades", "per_trade", "max_dd")}})
    for name, tdir in side_filters.items():
        d = base.copy(); bad = (d["side"].to_numpy() * tdir.reindex(idx).fillna(0).to_numpy()) <= 0
        d.loc[bad, ["pnl", "side"]] = 0
        s = split_stats(d)
        rows.append({"idea": name, **{f"{k}_{m}": s[k][m] for k in ("discovery", "test") for m in ("net", "profit_factor", "trades", "per_trade", "max_dd")}})
    for vr in (1.0, 1.25):
        d = run(M, {"vol_ratio_min": vr}); s = split_stats(d)
        rows.append({"idea": f"breakout hour volume >= {vr}x normal", **{f"{k}_{m}": s[k][m] for k in ("discovery", "test") for m in ("net", "profit_factor", "trades", "per_trade", "max_dd")}})

    # 3. exits and entry timing (strategy variants)
    variants = {
        "target 1.5R": {"tp_r": 1.5}, "target 2R": {"tp_r": 2.0}, "target 3R": {"tp_r": 3.0},
        "no target, hold to 4pm": {"tp_r": 0.0},
        "breakeven after 1R, 2R target": {"tp_r": 2.0, "be_at": 1.0},
        "half off at 1R, rest to 2R": {"partial_r": 1.0, "tp_r": 2.0},
        "half off at 1R, rest to 4pm": {"partial_r": 1.0, "tp_r": 0.0},
        "trail 1R behind, no target": {"trail_r": 1.0, "tp_r": 0.0},
        "trail 1.5R behind, no target": {"trail_r": 1.5, "tp_r": 0.0},
        "stop = full range": {"stop_frac": 1.0},
        "range from 9:30 (cash open)": {"or_start": 30},
        "1-hour range (9:00-10:00)": {"or_end": 60},
        "no new entries after 1pm": {"last_entry": 240},
        "long only": {"side_mode": 1},
    }
    for name, p in variants.items():
        s = split_stats(run(M, p))
        rows.append({"idea": name, **{f"{k}_{m}": s[k][m] for k in ("discovery", "test") for m in ("net", "profit_factor", "trades", "per_trade", "max_dd")}})
    ideas = pd.DataFrame(rows)
    # pre-declared keep rule: on DISCOVERY, $/trade up >= 15% vs baseline AND net not lower than 80% of baseline,
    # OR (exits) net up >= 15% with max drawdown no worse.
    bpt, bnet, bdd = disc_base["per_trade"], disc_base["net"], disc_base["max_dd"]
    ideas["keep"] = (((ideas["discovery_per_trade"] >= 1.15 * bpt) & (ideas["discovery_net"] >= 0.8 * bnet)) |
                     ((ideas["discovery_net"] >= 1.15 * bnet) & (ideas["discovery_max_dd"] >= bdd)))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print("baseline discovery", fmt(disc_base))
    print(ideas[["idea", "discovery_net", "discovery_profit_factor", "discovery_per_trade", "discovery_max_dd", "test_net", "test_profit_factor", "keep"]].round(2).to_string())
    out["ideas"] = ideas.round(3).to_dict("records")
    ideas.to_csv(RES / "research_v2_ideas.csv", index=False)
    (RES / "research_v2.json").write_text(json.dumps(out, indent=1, default=str))
    return M, F, base, ideas, out


if __name__ == "__main__":
    main()
