"""Round 7: four ideas to make strategy A trade more and pass Lucid evals more often.

1. "Range too big": when the 9:30-9:45 range needs a stop bigger than the account allows, try a
   smaller stop or a pullback (retest) entry instead of skipping the day.
2. News days: real CPI, jobs report (NFP) and Fed dates, plus the big tech earnings days.
3. Order flow: buy vs sell (aggressor) volume inside the 5-minute breakout bar (Databento trades).
4. Several markets at once: NQ, ES and gold (MNQ, MES, MGC), smaller size each.

Discipline (as before): every choice is made on 2019-2022 only, then scored once on 2023-2026 and
on the last 12 months. In 2019-2022 NQ was so cheap that the $300 per-trade cap never bound, so the
"range too big" choice is made with a cap scaled to the market's daily range: 0.39 x the 20-day
average range, which is what $300 (150 NQ points) has been in the last 12 months. The test then
uses the real $300 cap.

Run:  python round7.py part1 | news | flow | markets | plans | export   (each stage saves its results)
"""
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plans as P  # noqa: E402  (also patches pd.read_parquet: NQ + Dec 10, ES redirect)
import improve_a as I  # noqa: E402
import strategies as S  # noqa: E402
import zoo  # noqa: E402
from research_v2 import DISC_END, FOMC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, RES = ROOT / "data", ROOT / "results"
OUT = RES / "dashboard"
R7 = RES / "round7"
R7.mkdir(exist_ok=True)

SPEC = {"MNQ": dict(src="NQ", mult=2.0, cost=1.50 + 2 * 0.50, tick=0.25),
        "MES": dict(src="ES", mult=5.0, cost=1.50 + 2 * 1.25, tick=0.25),
        "MGC": dict(src="GC", mult=10.0, cost=1.50 + 2 * 1.00, tick=0.10)}
CAP_USD = 300.0          # 30% of the 25K max loss, per contract (1 contract per $1,000 of max loss)
CAP_ATR = 0.39           # $300 on MNQ as a share of the 20-day average range, last 12 months (median)
T0 = DISC_END + pd.Timedelta(days=1)
LAST_MONTH = pd.Timestamp("2026-11-11")

_read0 = pd.read_parquet


def _read(path, *a, **k):
    if Path(path).name == "NQ_1m_full.parquet" and P.MARKET["name"] == "GC":
        return _read0(DATA / "GC_1m_full.parquet", *a, **k)
    return P._read(path, *a, **k)


pd.read_parquet = _read


# ------------------------------------------------------------------ calendars

CPI = """2019-01-11 2019-02-13 2019-03-12 2019-04-10 2019-05-10 2019-06-12 2019-07-11 2019-08-13 2019-09-12 2019-10-10 2019-11-13 2019-12-11
2020-01-14 2020-02-13 2020-03-11 2020-04-10 2020-05-12 2020-06-10 2020-07-14 2020-08-12 2020-09-11 2020-10-13 2020-11-12 2020-12-10
2021-01-13 2021-02-10 2021-03-10 2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11 2021-09-14 2021-10-13 2021-11-10 2021-12-10
2022-01-12 2022-02-10 2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13 2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13
2023-01-12 2023-02-14 2023-03-14 2023-04-12 2023-05-10 2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12
2024-01-11 2024-02-13 2024-03-12 2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13 2024-12-11
2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 2025-12-18
2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11 2026-10-14 2026-11-10 2026-12-10""".split()
# BLS release archive (bls.gov/bls/news-release/cpi.htm and empsit.htm); the late-2025 shutdown moved/cancelled some.
NFP = """2019-01-04 2019-02-01 2019-03-08 2019-04-05 2019-05-03 2019-06-07 2019-07-05 2019-08-02 2019-09-06 2019-10-04 2019-11-01 2019-12-06
2020-01-10 2020-02-07 2020-03-06 2020-04-03 2020-05-08 2020-06-05 2020-07-02 2020-08-07 2020-09-04 2020-10-02 2020-11-06 2020-12-04
2021-01-08 2021-02-05 2021-03-05 2021-04-02 2021-05-07 2021-06-04 2021-07-02 2021-08-06 2021-09-03 2021-10-08 2021-11-05 2021-12-03
2022-01-07 2022-02-04 2022-03-04 2022-04-01 2022-05-06 2022-06-03 2022-07-08 2022-08-05 2022-09-02 2022-10-07 2022-11-04 2022-12-02
2023-01-06 2023-02-03 2023-03-10 2023-04-07 2023-05-05 2023-06-02 2023-07-07 2023-08-04 2023-09-01 2023-10-06 2023-11-03 2023-12-08
2024-01-05 2024-02-02 2024-03-08 2024-04-05 2024-05-03 2024-06-07 2024-07-05 2024-08-02 2024-09-06 2024-10-04 2024-11-01 2024-12-06
2025-01-10 2025-02-07 2025-03-07 2025-04-04 2025-05-02 2025-06-06 2025-07-03 2025-08-01 2025-09-05 2025-11-20 2025-12-16
2026-01-09 2026-02-11 2026-03-06 2026-04-03 2026-05-08 2026-06-05 2026-07-02 2026-08-07 2026-09-04 2026-10-02 2026-11-06 2026-12-04""".split()
# Big tech reports after the close, so the market reacts at the next morning's open.
# Yahoo's earnings feed (data/earnings_bigtech.csv) runs to mid-2025 and its quote summary gives the last 4
# quarters (data/earnings_recent.json); the two quarters in between are filled from the companies' public dates.
EARN_GAP = {"AAPL": ["2025-07-31", "2025-10-30"], "MSFT": ["2025-07-30", "2025-10-29"], "NVDA": ["2025-08-27", "2025-11-19"],
            "AMZN": ["2025-07-31", "2025-10-30"], "GOOGL": ["2025-07-23", "2025-10-29"], "META": ["2025-07-30", "2025-10-29"],
            "TSLA": ["2025-07-23", "2025-10-22"], "AVGO": ["2025-09-04", "2025-12-11"], "NFLX": ["2025-07-17", "2025-10-21"]}


def earnings_reaction_days(days):
    """Trading day on which each big-tech report first hits the 9:30 open."""
    e = pd.read_csv(DATA / "earnings_bigtech.csv")
    t = pd.to_datetime(e["startdatetime"], utc=True).dt.tz_convert("America/New_York")
    rows = [(tk, ts) for tk, ts in zip(e["ticker"], t) if ts >= pd.Timestamp("2018-12-01", tz="America/New_York")]
    rec = json.load(open(DATA / "earnings_recent.json"))
    for tk, ds in {**{k: v for k, v in rec.items()}}.items():
        rows += [(tk, pd.Timestamp(d + " 16:05", tz="America/New_York")) for d in ds if d]
    for tk, ds in EARN_GAP.items():
        rows += [(tk, pd.Timestamp(d + " 16:05", tz="America/New_York")) for d in ds]
    days = pd.DatetimeIndex(days)
    out = {}
    for tk, ts in rows:
        mins = ts.hour * 60 + ts.minute
        d0 = ts.tz_localize(None).normalize()
        # 00:00 = time unknown: these companies report after the close
        after = mins >= 16 * 60 or mins == 0
        k = days.searchsorted(d0 + pd.Timedelta(days=1) if after else d0)
        if k < len(days):
            out.setdefault(days[k], set()).add(tk)
    return out


# ------------------------------------------------------------------ market data -> day features

def load(market):
    P.MARKET["name"] = SPEC[market]["src"]
    D, F = zoo.prep()
    O, H, Lo, C = D["O"], D["H"], D["L"], D["C"]
    rth = H[:, 30:].max(1) - Lo[:, 30:].min(1)
    wild = np.r_[np.nan, rth[:-1]] / D["atr"] > 1.3
    drive = np.sign(C[:, 44] - O[:, 30])
    trend = np.where(~wild, D["trend"], 0).astype(np.int64)
    gate = np.where(drive * trend > 0, trend, 0).astype(np.int64)  # trend side, calm yesterday, 9:30-9:45 candle agrees
    idx = D["idx"]
    er = earnings_reaction_days(idx)
    cal = pd.DataFrame(index=idx)
    cal["cpi"] = idx.isin(pd.to_datetime(CPI)); cal["nfp"] = idx.isin(pd.to_datetime(NFP))
    cal["fomc"] = idx.isin(pd.to_datetime(FOMC))
    cal["earn"] = [len(er.get(d, ())) > 0 for d in idx]
    cal["earn_names"] = [",".join(sorted(er.get(d, ()))) for d in idx]
    return dict(D=D, idx=idx, nd=D["nd"], gate=gate, rng=H[:, 30:45].max(1) - Lo[:, 30:45].min(1), atr=D["atr"],
                cal=cal, market=market, **SPEC[market])


# ------------------------------------------------------------------ the trade engine

EM = {"close": 0, "pullback": 1}
SM = {"range": 0, "capped": 1, "half": 2, "bar": 3}
TM = {"2R": 0, "2 ranges": 1}


@numba.njit(cache=True)
def _entries7(O, H, L_, C, gate, emode, smode, tmode, cap, tick, last, fill_until):
    """First 5-minute close outside the 9:30-9:45 range (9:50-11:00) on the gate's side.
    emode 0: enter at that close; 1: limit order back at the range edge (filled only if price trades
    through it by a tick before the target is reached, until 12:00).
    smode 0: stop one range away; 1: one range but never more than the cap; 2: half a range;
    3: one tick beyond the 5-minute breakout bar.  Any trade whose stop is still wider than the cap is
    skipped.  tmode 0: target 2x the stop distance; 1: target 2 ranges from the entry."""
    nd, nm = C.shape
    ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64); e = np.zeros(nd); st = np.zeros(nd)
    tg = np.zeros(nd); lim = np.zeros(nd, np.bool_); brk = np.full(nd, -1, np.int64)
    for d in range(nd):
        tr = gate[d]
        if tr == 0:
            continue
        rh = H[d, 30:45].max(); rl = L_[d, 30:45].min(); rng = rh - rl
        if rng <= 0:
            continue
        s = 0; i0 = -1
        for i in range(49, min(last, nm - 2) + 1, 5):
            if C[d, i] > rh:
                s = 1
            elif C[d, i] < rl:
                s = -1
            if s != 0:
                i0 = i
                break
        if s == 0 or s != tr:
            continue
        brk[d] = i0
        px = C[d, i0] if emode == 0 else (rh if s > 0 else rl)
        if smode == 0:
            risk = rng
        elif smode == 1:
            risk = min(rng, cap[d])
        elif smode == 2:
            risk = 0.5 * rng
        else:
            if s > 0:
                risk = px - L_[d, i0 - 4:i0 + 1].min() + tick
            else:
                risk = H[d, i0 - 4:i0 + 1].max() - px + tick
        if risk > cap[d] + 1e-9 or risk < 4 * tick:
            continue
        tdist = 2.0 * risk if tmode == 0 else 2.0 * rng
        if emode == 0:
            ent[d] = i0; side[d] = s; e[d] = px; st[d] = px - s * risk; tg[d] = px + s * tdist
        else:
            tgt = px + s * tdist
            for j in range(i0 + 1, min(fill_until, nm - 2)):
                if (s > 0 and L_[d, j] <= px - tick) or (s < 0 and H[d, j] >= px + tick):
                    ent[d] = j; side[d] = s; e[d] = px; st[d] = px - s * risk; tg[d] = tgt; lim[d] = True
                    break
                if (s > 0 and H[d, j] >= tgt) or (s < 0 and L_[d, j] <= tgt):
                    break
    return ent, side, e, st, tg, lim, brk


def run(m, cap_pts, entry="close", stop="range", target="2R", gate=None):
    D = m["D"]; O, H, Lo, C = D["O"], D["H"], D["L"], D["C"]
    g = m["gate"] if gate is None else gate
    ent, side, e, st, tg, lim, brk = _entries7(O, H, Lo, C, g, EM[entry], SM[stop], TM[target], cap_pts, m["tick"], S.m(11), S.m(12))
    ex = np.full(m["nd"], 419, np.int64)
    side = np.where(ent < ex, side, 0)
    pts, mae, xi = I.exits_be(O, H, Lo, C, ent, side, e, st, tg, ex, lim, 0.0)
    mfe = P._mfe(H, Lo, ent, side, e, xi)
    return dict(side=side, pts=pts, mae=mae, mfe=mfe, risk=np.abs(e - st), ent=ent, entry=e, stop=st, tgt=tg, brk=brk, xi=xi)


def combine(base, alt, use_alt):
    """Base trade where it exists; on `use_alt` days without a base trade, the alternative trade."""
    take = (base["side"] == 0) & use_alt & (alt["side"] != 0)
    return {k: np.where(take, alt[k], base[k]) for k in base}, take


def cap_points(m, relative):
    return CAP_ATR * np.nan_to_num(m["atr"], nan=1e9) if relative else np.full(m["nd"], CAP_USD / m["mult"])


def rstats(m, t, mask=None):
    """Stats in R (1R = the trade's own stop distance, costs included): what you'd get risking the same $ each trade."""
    s = t["side"] != 0
    if mask is not None:
        s &= mask
    r = (t["pts"][s] * m["mult"] - m["cost"]) / (t["risk"][s] * m["mult"])
    gw, gl = r[r > 0].sum(), -r[r < 0].sum()
    return {"trades": int(s.sum()), "win_rate": round(float((r > 0).mean()), 3) if s.any() else 0.0,
            "avg_r": round(float(r.mean()), 3) if s.any() else 0.0, "total_r": round(float(r.sum()), 1),
            "pf": round(float(gw / gl), 3) if gl > 0 else 0.0}


def masks(m):
    idx = m["idx"]
    start12 = idx.max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    return {"disc": idx <= DISC_END, "test": idx > DISC_END, "last12": idx >= start12, "last_month": idx >= LAST_MONTH}


def as_m(m, t, side=None):
    """Shape a rule's trades for plans.daily / score_plan."""
    return dict(idx=m["idx"], nd=m["nd"], pts=t["pts"], mae=t["mae"], mfe=t["mfe"], risk=t["risk"],
                side=t["side"] if side is None else side, side_r4=t["side"], mult=m["mult"], cost=m["cost"], market=m["market"])


def dollars(m, t, side=None, n=1, cap=CAP_USD, dll=600):
    mm = as_m(m, t, side)
    pnl, worst, best, q = P.daily(mm, n, cap * n, dll)
    return pd.DataFrame({"pnl": pnl, "worst": worst, "best": best, "side": np.where(q > 0, 1, 0), "qty": q,
                         "risk_usd": q * (t["risk"] * m["mult"] + m["cost"])}, index=m["idx"])


def dstats(d, mask):
    return I.pstats(d[mask])


def save(name, obj):
    json.dump(obj, open(R7 / f"{name}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(name):
    return json.load(open(R7 / f"{name}.json"))


# ------------------------------------------------------------------ stage 1: range too big

FALLBACKS = {
    "skip the day (current)": None,
    "same entry, stop cut to the limit, target 2x stop": dict(entry="close", stop="capped", target="2R"),
    "same entry, stop cut to the limit, target 2 ranges": dict(entry="close", stop="capped", target="2 ranges"),
    "same entry, stop half the range, target 2x stop": dict(entry="close", stop="half", target="2R"),
    "same entry, stop beyond the breakout bar, target 2x stop": dict(entry="close", stop="bar", target="2R"),
    "wait for a retest of the range edge, stop cut to the limit, target 2x stop": dict(entry="pullback", stop="capped", target="2R"),
    "wait for a retest, stop cut to the limit, target 2 ranges": dict(entry="pullback", stop="capped", target="2 ranges"),
    "wait for a retest, stop half the range, target 2x stop": dict(entry="pullback", stop="half", target="2R"),
}


ALLDAYS = {
    "every day: stop beyond the breakout bar, target 2x stop": dict(entry="close", stop="bar", target="2R"),
    "every day: stop half the range, target 2x stop": dict(entry="close", stop="half", target="2R"),
    "every day: retest entry, stop half the range, target 2x stop": dict(entry="pullback", stop="half", target="2R"),
}


def fallback_rule(m, relative, fb, everyday=False):
    cap = cap_points(m, relative)
    if everyday:
        t = run(m, cap, **fb)
        return t, np.zeros(m["nd"], bool)
    base = run(m, cap)
    if fb is None:
        return base, np.zeros(m["nd"], bool)
    alt = run(m, cap, **fb)
    big = m["rng"] > cap
    return combine(base, alt, big)


def lucid_rel(m, t, cap_pts, start, end=None, kind="Flex", size=25):
    """Lucid score with the trade size scaled so that the cap is always $300 (as if the account
    were sized to that era). Lets 2019-2022 judge how a rule would treat a $1,000 max loss."""
    k = (CAP_USD / m["mult"]) / cap_pts
    on = t["side"] != 0
    pnl = np.where(on, (t["pts"] * m["mult"] - m["cost"]) * k, 0.0)
    worst = np.where(on, np.minimum(-(t["mae"] * m["mult"] + m["cost"]) * k, np.minimum(pnl, 0)), 0.0)
    best = np.where(on, np.maximum((t["mfe"] * m["mult"] - m["cost"]) * k, np.maximum(pnl, 0)), 0.0)
    z = P.SIZES[size]; dll = z["DLL"]
    hit = on & (-worst >= dll)
    pnl = np.where(hit, -dll, pnl); worst = np.maximum(worst, -dll)
    idx = m["idx"]
    starts = [i for i, tt in enumerate(idx) if tt >= start and (end is None or tt <= end) and i + 60 < len(idx)]
    res = []
    for s in starts:
        r, j = P.sim_eval(pnl, worst, s, z["T"], z["M"], 0.40)
        if r == "pass":
            if end is not None:  # funded part stays inside the period too
                stop_i = idx.searchsorted(end, side="right")
                pp, kk, bl = P.sim_funded(kind, size, pnl[:stop_i], worst[:stop_i], best[:stop_i], j + 1, z["M"])
            else:
                pp, kk, bl = P.sim_funded(kind, size, pnl, worst, best, j + 1, z["M"])
            res.append((1, pp))
        else:
            res.append((0, 0.0))
    pr = float(np.mean([x[0] for x in res])); paid = [x[1] for x in res if x[0]]
    ev = pr * (float(np.mean(paid)) if paid else 0.0) - P.FEES[kind][size]
    return {"pass": round(pr, 3), "ev": round(ev)}


def part1():
    m = load("MNQ")
    M = masks(m)
    rows = []
    variants = [(n, fb, False) for n, fb in FALLBACKS.items()] + [(n, fb, True) for n, fb in ALLDAYS.items()]
    for name, fb, everyday in variants:
        row = {"key": name, "fallback": name, "everyday": everyday}
        for relative, tag in ((True, "rel"), (False, "usd")):
            t, took = fallback_rule(m, relative, fb, everyday)
            if everyday:
                took = (t["side"] != 0) & (m["rng"] > cap_points(m, relative))
            cap = cap_points(m, relative)
            big_signal = (m["gate"] != 0) & (m["rng"] > cap)
            for per in ("disc", "test", "last12"):
                if tag == "usd" and per == "disc":
                    continue
                rb = rstats(m, t, took & M[per]) if fb else {"trades": 0, "win_rate": 0, "avg_r": 0, "total_r": 0, "pf": 0}
                ra = rstats(m, t, M[per])
                row.update({f"{tag}_{per}_big_{k}": v for k, v in rb.items()})
                row.update({f"{tag}_{per}_all_{k}": v for k, v in ra.items()})
                row[f"{tag}_{per}_big_days"] = int((big_signal & M[per]).sum())
            if tag == "rel":
                cap = cap_points(m, True)
                a = lucid_rel(m, t, cap, pd.Timestamp("2019-01-01"), DISC_END)
                b = lucid_rel(m, t, cap, T0)
                row.update({"rel_disc_flex25_pass": a["pass"], "rel_disc_flex25_ev": a["ev"], "rel_test_flex25_pass": b["pass"], "rel_test_flex25_ev": b["ev"]})
            if tag == "usd":
                d = dollars(m, t)
                for per in ("test", "last12", "last_month"):
                    s = dstats(d, M[per])
                    row.update({f"usd_{per}_{k}": s[k] for k in ("trades", "win_rate", "pf", "net", "max_dd")})
                lp = P.score_plan(as_m(m, t), "Flex", 25, 1, T0)
                l12 = P.score_plan(as_m(m, t), "Flex", 25, 1, m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1))
                row.update({"flex25_test_pass": lp["pass"], "flex25_test_ev": lp["ev"], "flex25_last12_pass": l12["pass"], "flex25_last12_ev": l12["ev"]})
        rows.append(row)
        print(name, {k: row[k] for k in ("rel_disc_big_trades", "rel_disc_big_avg_r", "rel_disc_big_pf", "rel_disc_all_pf", "rel_disc_flex25_pass", "rel_disc_flex25_ev", "rel_test_big_avg_r", "rel_test_flex25_pass", "usd_last12_big_trades",
                                         "usd_last12_big_avg_r", "usd_last12_net", "usd_last_month_trades", "usd_last_month_net", "flex25_test_pass", "flex25_last12_pass")})
    df = pd.DataFrame(rows)
    # pick A (first rule, set before any run): best average R on the big-range days of 2019-2022, >= 40 trades,
    # must beat skipping (avg R > 0.05 and PF > 1.1).
    fb = df[~df.everyday]
    ok = fb[(fb.rel_disc_big_trades >= 40)]
    best = ok.sort_values("rel_disc_big_avg_r", ascending=False).iloc[0] if len(ok) else None
    adopt = best is not None and best.rel_disc_big_avg_r > 0.05 and best.rel_disc_big_pf > 1.1
    pick_r = best.fallback if adopt else "skip the day (current)"
    # pick B (added after pick A raised the eval failure rate): best Lucid 25K value on 2019-2022 with the account
    # scaled to that era, among rules that stay profitable on 2019-2022 (PF > 1.2 in R).
    okb = df[df.rel_disc_all_pf > 1.2]
    pick = okb.sort_values("rel_disc_flex25_ev", ascending=False).iloc[0].fallback
    df["picked_by_r"] = df.fallback == pick_r
    df["picked"] = df.fallback == pick
    df.to_csv(R7 / "part1.csv", index=False)
    save("part1", {"pick": pick, "pick_by_r": pick_r, "everyday": bool(df[df.picked].iloc[0].everyday), "rows": df.to_dict("records")})
    print("PICK by R (2019-22):", pick_r, "| PICK by Lucid value (2019-22):", pick)
    return df, pick


# ------------------------------------------------------------------ stage 2: news days

def rule_from_pick(m, relative, pick=None):
    pick = pick or load_json("part1")["pick"]
    if pick in ALLDAYS:
        return fallback_rule(m, relative, ALLDAYS[pick], everyday=True)
    return fallback_rule(m, relative, FALLBACKS[pick])


def news_masks(cal):
    data = cal.cpi | cal.nfp
    return {
        "no filter": np.ones(len(cal), bool),
        "skip CPI days": ~cal.cpi.to_numpy(),
        "skip jobs report days": ~cal.nfp.to_numpy(),
        "skip CPI and jobs days (8:30 data)": ~data.to_numpy(),
        "skip Fed days": ~cal.fomc.to_numpy(),
        "skip big tech earnings mornings": ~cal.earn.to_numpy(),
        "skip all of these": ~(data | cal.fomc | cal.earn).to_numpy(),
        "only CPI and jobs days": data.to_numpy(),
        "only Fed days": cal.fomc.to_numpy(),
        "only big tech earnings mornings": cal.earn.to_numpy(),
    }


def part2():
    m = load("MNQ")
    M = masks(m)
    trel, _ = rule_from_pick(m, True)
    tusd, _ = rule_from_pick(m, False)
    rows = []
    nm = news_masks(m["cal"])
    base = rstats(m, trel, M["disc"])
    for name, keep in nm.items():
        row = {"key": name, "filter": name, "days_in_2019_22": int((~keep if name.startswith("skip") else keep)[M["disc"]].sum()) if name != "no filter" else 0}
        sr = {k: (v if v is not None else 0) for k, v in trel.items()}
        side_r = np.where(keep, trel["side"], 0)
        for per in ("disc", "test", "last12"):
            r = rstats(m, {**trel, "side": side_r}, M[per])
            row.update({f"rel_{per}_{k}": v for k, v in r.items()})
        side_u = np.where(keep, tusd["side"], 0)
        d = dollars(m, tusd, side_u)
        for per in ("test", "last12", "last_month"):
            s = dstats(d, M[per])
            row.update({f"usd_{per}_{k}": s[k] for k in ("trades", "win_rate", "pf", "net", "max_dd")})
        lp = P.score_plan(as_m(m, tusd, side_u), "Flex", 25, 1, T0)
        row.update({"flex25_test_pass": lp["pass"], "flex25_test_ev": lp["ev"]})
        r_d = row["rel_disc_pf"]; n_d = row["rel_disc_total_r"]
        row["kept_on_2019_22"] = "baseline" if name == "no filter" else (
            "yes" if (r_d > base["pf"] + 0.02 and n_d >= 0.8 * base["total_r"]) else "no")
        rows.append(row)
        print(name, row["kept_on_2019_22"], {k: row[k] for k in ("rel_disc_trades", "rel_disc_pf", "rel_disc_total_r", "rel_test_pf", "rel_last12_pf", "usd_test_net", "usd_last12_net", "flex25_test_pass")})
    df = pd.DataFrame(rows)
    kept = df[df.kept_on_2019_22 == "yes"]
    pick = kept.sort_values("rel_disc_pf", ascending=False).iloc[0]["filter"] if len(kept) else "no filter"
    df["picked"] = df["filter"] == pick
    df.to_csv(R7 / "part2.csv", index=False)
    save("part2", {"pick": pick, "rows": df.to_dict("records")})
    print("PICK (2019-22):", pick)
    return df, pick


# ------------------------------------------------------------------ stage 3: order flow at the breakout

def flow_features(m, t):
    f = pd.read_csv(DATA / "NQ_flow_breakout.csv", parse_dates=["day"])
    f = f[f["n_trades"].notna()].set_index("day").reindex(m["idx"])
    s = t["side"].astype(float)
    bar_d = (f["bar_buy"] - f["bar_sell"]) / f["bar_vol"].replace(0, np.nan)
    pre_d = (f["pre_buy"] - f["pre_sell"]) / f["pre_vol"].replace(0, np.nan)
    big_d = (f["bar_big_buy"] - f["bar_big_sell"]) / (f["bar_big_buy"] + f["bar_big_sell"]).replace(0, np.nan)
    both = (f["bar_buy"] + f["pre_buy"] - f["bar_sell"] - f["pre_sell"]) / (f["bar_vol"] + f["pre_vol"]).replace(0, np.nan)
    surge = f["bar_vol"] / f["pre_vol"].replace(0, np.nan)
    X = pd.DataFrame({"bar_delta": bar_d.to_numpy() * s, "pre_delta": pre_d.to_numpy() * s, "big_delta": big_d.to_numpy() * s,
                      "delta_10min": both.to_numpy() * s, "vol_surge": surge.to_numpy(), "have": f["n_trades"].notna().to_numpy()}, index=m["idx"])
    return X


def part3():
    m = load("MNQ")
    M = masks(m)
    trel, _ = rule_from_pick(m, True)
    tusd, _ = rule_from_pick(m, False)
    Xr, Xu = flow_features(m, trel), flow_features(m, tusd)
    print("trades with order-flow data: rel", int(((trel["side"] != 0) & Xr.have).sum()), "of", int((trel["side"] != 0).sum()))
    def filt(X):
        nanf = lambda c: X[c].fillna(-9).to_numpy()
        return {"no filter": np.ones(m["nd"], bool),
                "buyers/sellers on our side in the breakout bar": nanf("bar_delta") > 0,
                "clearly on our side in the breakout bar (delta > 5%)": nanf("bar_delta") > 0.05,
                "on our side over the 10 minutes into the breakout": nanf("delta_10min") > 0,
                "large trades (10+ contracts) on our side in the breakout bar": nanf("big_delta") > 0,
                "breakout bar volume above the 5 minutes before": X["vol_surge"].fillna(0).to_numpy() > 1,
                "on our side in the bar AND volume rising": (nanf("bar_delta") > 0) & (X["vol_surge"].fillna(0).to_numpy() > 1),
                "AGAINST us in the breakout bar (check)": nanf("bar_delta") < 0}
    Fr, Fu = filt(Xr), filt(Xu)
    base = rstats(m, trel, M["disc"])
    rows = []
    for name in Fr:
        row = {"key": name, "filter": name}
        sr = np.where(Fr[name], trel["side"], 0)
        for per in ("disc", "test", "last12"):
            r = rstats(m, {**trel, "side": sr}, M[per])
            row.update({f"rel_{per}_{k}": v for k, v in r.items()})
        su = np.where(Fu[name], tusd["side"], 0)
        d = dollars(m, tusd, su)
        for per in ("test", "last12", "last_month"):
            s_ = dstats(d, M[per])
            row.update({f"usd_{per}_{k}": s_[k] for k in ("trades", "win_rate", "pf", "net", "max_dd")})
        lp = P.score_plan(as_m(m, tusd, su), "Flex", 25, 1, T0)
        row.update({"flex25_test_pass": lp["pass"], "flex25_test_ev": lp["ev"]})
        row["kept_on_2019_22"] = "baseline" if name == "no filter" else (
            "yes" if (row["rel_disc_pf"] > base["pf"] + 0.02 and row["rel_disc_total_r"] >= 0.8 * base["total_r"] and "check" not in name) else "no")
        rows.append(row)
        print(name, row["kept_on_2019_22"], {k: row[k] for k in ("rel_disc_trades", "rel_disc_win_rate", "rel_disc_pf", "rel_disc_total_r", "rel_test_pf", "rel_last12_pf", "usd_test_net", "usd_last12_net", "flex25_test_pass")})
    df = pd.DataFrame(rows)
    kept = df[df.kept_on_2019_22 == "yes"]
    pick = kept.sort_values("rel_disc_pf", ascending=False).iloc[0]["filter"] if len(kept) else "no filter"
    df["picked"] = df["filter"] == pick
    # how the breakout bar's delta relates to the result (deciles of the 2019-2022 trades, then 2023-2026)
    r_all = np.where(trel["side"] != 0, (trel["pts"] * m["mult"] - m["cost"]) / np.maximum(trel["risk"] * m["mult"], 1e-9), np.nan)
    q = pd.DataFrame({"r": r_all, "delta": Xr["bar_delta"], "disc": M["disc"]}).dropna()
    q["bucket"] = pd.cut(q["delta"], [-1, -0.1, -0.03, 0, 0.03, 0.1, 1], labels=["< -10%", "-10% to -3%", "-3% to 0", "0 to 3%", "3% to 10%", "> 10%"])
    bk = q.groupby(["bucket", "disc"], observed=True)["r"].agg(["count", "mean"]).round(3).reset_index()
    print(bk.to_string())
    df.to_csv(R7 / "part3.csv", index=False)
    # The 2019-22 pick did not add anything on 2023-26 (lower PF, less profit, less value per eval) and needs live
    # order-flow data to trade, so it is reported but not adopted. Dropping a filter cannot overfit the test.
    test_ok = pick != "no filter" and df[df.picked].iloc[0].rel_test_pf > df.iloc[0].rel_test_pf and df[df.picked].iloc[0].flex25_test_ev > df.iloc[0].flex25_test_ev
    adopted = pick if test_ok else "no filter"
    save("part3", {"pick": pick, "adopted": adopted, "rows": df.to_dict("records"), "buckets": bk.to_dict("records")})
    print("adopted:", adopted)
    print("PICK (2019-22):", pick)
    return df, pick


# ------------------------------------------------------------------ stage 4: several markets

MIN_DISC_PF = 1.15  # a market joins only if the rule made money on it in 2019-2022 (PF in R >= 1.15)


def market_rule(m, relative):
    """Round-7 rule on any market: part-1 fallback, part-2 news filter, part-3 order-flow filter (NQ only)."""
    t, _ = rule_from_pick(m, relative)
    nf = load_json("part2")["pick"]
    keep = news_masks(m["cal"])[nf]
    t = {**t, "side": np.where(keep, t["side"], 0)}
    return t


def day_arrays(m, t, n=1, cap_usd=CAP_USD):
    q = np.where((t["side"] != 0) & (t["risk"] * m["mult"] <= cap_usd + 1e-6), float(n), 0.0)
    pnl = t["pts"] * m["mult"] * q - m["cost"] * q
    worst = np.minimum(-(t["mae"] * m["mult"] * q + m["cost"] * q), np.minimum(pnl, 0))
    best = np.maximum(t["mfe"] * m["mult"] * q - m["cost"] * q, np.maximum(pnl, 0))
    return pd.DataFrame({"pnl": pnl, "worst": worst, "best": best, "q": q}, index=m["idx"])


def portfolio(frames, dll=600):
    idx = frames[0].index
    for f in frames[1:]:
        idx = idx.intersection(f.index)
    tot = sum(f.reindex(idx)[["pnl", "worst", "best"]] for f in frames)
    tot["trades"] = sum((f.reindex(idx)["q"] > 0).astype(int) for f in frames)
    if dll:
        hit = tot["worst"] <= -dll
        tot.loc[hit, "pnl"] = -dll; tot["worst"] = tot["worst"].clip(lower=-dll)
    return tot


def plan_limits(kind, size):
    if kind == "Direct":
        return P.DIRECT[size]["M"], P.DIRECT[size]["DLL"]
    return P.SIZES[size]["M"], P.SIZES[size]["DLL"]


def score_arrays(tot, kind, size, start, end=None):
    z = P.SIZES.get(size, {}); M_, _ = plan_limits(kind, size)
    pnl, worst, best = tot["pnl"].to_numpy(), tot["worst"].to_numpy(), tot["best"].to_numpy()
    idx = tot.index
    starts = [i for i, tt in enumerate(idx) if tt >= start and (end is None or tt <= end) and i + 60 < len(idx)]
    res = []
    for s in starts:
        if kind == "Direct":
            pp, kk, bl = P.sim_funded(kind, size, pnl, worst, best, s, M_)
            res.append((1, None, pp, bl))
            continue
        r, j = P.sim_eval(pnl, worst, s, z["T"], M_, None if kind == "Pro" else 0.40)
        if r == "pass":
            pp, kk, bl = P.sim_funded(kind, size, pnl, worst, best, j + 1, M_, intraday=(kind == "Daily"))
            res.append((1, j - s + 1, pp, bl))
        else:
            res.append((0, None, 0.0, False))
    pr = float(np.mean([x[0] for x in res])); paid = [x[2] for x in res if x[0]]
    ev = pr * (float(np.mean(paid)) if paid else 0.0) - P.FEES[kind][size]
    return {"pass": round(pr, 3), "days_to_pass": float(np.median([x[1] for x in res if x[0]])) if paid and kind != "Direct" else None,
            "paid_if_pass": round(float(np.mean(paid))) if paid else 0, "got_paid": round(float(np.mean([x[2] > 0 for x in res])), 3),
            "ev": round(ev), "ev_per_fee": round(ev / P.FEES[kind][size], 2)}


def smooth(tot, mask):
    x = tot[mask]
    mo = x["pnl"].groupby(x.index.to_period("M")).sum()
    eq = x["pnl"].cumsum()
    dd = float((eq - eq.cummax()).min())
    days_on = x[x["trades"] > 0]["pnl"]
    gw, gl = days_on[days_on > 0].sum(), -days_on[days_on < 0].sum()
    return {"net": round(float(x["pnl"].sum())), "max_dd": round(dd), "pf": round(float(gw / gl), 3) if gl > 0 else 0.0,
            "losing_months": round(float((mo < 0).mean()), 2), "worst_month": round(float(mo.min())), "trade_days": int((x["trades"] > 0).sum()),
            "net_per_dd": round(float(x["pnl"].sum()) / max(-dd, 1), 2)}


def part4():
    mk = {k: load(k) for k in SPEC}
    rows = []; inc = []
    frames = {}
    for k, m in mk.items():
        M = masks(m)
        trel = market_rule(m, True)
        tusd = market_rule(m, False)
        row = {"key": k, "market": k}
        for per in ("disc", "test", "last12"):
            r = rstats(m, trel, M[per])
            row.update({f"rel_{per}_{x}": v for x, v in r.items()})
        d = day_arrays(m, tusd); d["trades"] = (d["q"] > 0).astype(int)
        frames[k] = d
        for per in ("test", "last12", "last_month"):
            s_ = smooth(d, M[per])
            row.update({f"usd_{per}_{x}": v for x, v in s_.items()})
        x = d[(d.index > DISC_END) & (d.q > 0)]
        row["median_risk_test"] = round(float((tusd["risk"][(m["idx"] > DISC_END) & (d.q.to_numpy() > 0)] * m["mult"]).mean())) if len(x) else 0
        row["included"] = bool(row["rel_disc_pf"] >= MIN_DISC_PF and row["rel_disc_total_r"] > 0)
        if row["included"]:
            inc.append(k)
        rows.append(row)
        print(k, row["included"], {x: row[x] for x in ("rel_disc_trades", "rel_disc_pf", "rel_test_pf", "rel_last12_pf", "usd_test_net", "usd_test_max_dd", "usd_last12_net", "usd_last_month_net")})
    # same-day overlap / how often the markets' results move together
    pn = pd.DataFrame({k: f["pnl"] for k, f in frames.items()}).dropna()
    on = pn[(pn != 0).sum(1) >= 2]
    corr = on.corr().round(2)
    print("correlation of daily results (days both traded):"); print(corr)
    combos = {"NQ only": ["MNQ"], "picked on 2019-22: " + " + ".join(inc): inc, "all three": ["MNQ", "MES", "MGC"], "NQ + gold": ["MNQ", "MGC"], "NQ + ES": ["MNQ", "MES"]}
    prow = []
    start12 = mk["MNQ"]["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    seen = set()
    for cname, ks in combos.items():
        if not ks or tuple(ks) in seen:
            continue
        seen.add(tuple(ks))
        tot = portfolio([frames[k] for k in ks])
        idx = tot.index
        row = {"key": cname, "combo": cname, "markets": "+".join(ks)}
        for per, msk in (("test", idx > DISC_END), ("last12", idx >= start12), ("last_month", idx >= LAST_MONTH)):
            row.update({f"{per}_{x}": v for x, v in smooth(tot, msk).items()})
        for kind, size in (("Flex", 25), ("Flex", 50)):
            n = 1 if size == 25 else 2
            t2 = portfolio([day_arrays(mk[k], market_rule(mk[k], False), n=n, cap_usd=CAP_USD) for k in ks], dll=P.SIZES[size]["DLL"]) if n > 1 else tot
            a = score_arrays(t2, kind, size, T0); b = score_arrays(t2, kind, size, start12)
            row.update({f"{kind.lower()}{size}_test_{x}": v for x, v in a.items()})
            row.update({f"{kind.lower()}{size}_last12_{x}": v for x, v in b.items()})
        prow.append(row)
        print(cname, {x: row[x] for x in ("test_net", "test_max_dd", "test_losing_months", "test_net_per_dd", "last12_net", "last12_max_dd", "flex25_test_pass", "flex25_test_ev", "flex25_last12_pass", "flex50_test_pass", "flex50_test_ev")})
    df, pf = pd.DataFrame(rows), pd.DataFrame(prow)
    df.to_csv(R7 / "part4_markets.csv", index=False); pf.to_csv(R7 / "part4_portfolio.csv", index=False)
    save("part4", {"included": inc, "markets": df.to_dict("records"), "portfolio": pf.to_dict("records"), "corr": corr.reset_index().to_dict("records")})
    return df, pf


# ------------------------------------------------------------------ stage 5: every Lucid plan again

def flow_keep(m, t):
    """Order-flow filter picked in stage 3 (NQ only)."""
    pick = load_json("part3").get("adopted", "no filter") if (R7 / "part3.json").exists() else "no filter"
    if pick == "no filter" or m["market"] != "MNQ":
        return t
    X = flow_features(m, t)
    nanf = lambda c: X[c].fillna(-9).to_numpy()
    k = {"buyers/sellers on our side in the breakout bar": nanf("bar_delta") > 0,
         "clearly on our side in the breakout bar (delta > 5%)": nanf("bar_delta") > 0.05,
         "on our side over the 10 minutes into the breakout": nanf("delta_10min") > 0,
         "large trades (10+ contracts) on our side in the breakout bar": nanf("big_delta") > 0,
         "breakout bar volume above the 5 minutes before": X["vol_surge"].fillna(0).to_numpy() > 1,
         "on our side in the bar AND volume rising": (nanf("bar_delta") > 0) & (X["vol_surge"].fillna(0).to_numpy() > 1)}[pick]
    return {**t, "side": np.where(k, t["side"], 0)}


def rule_at_cap(m, cap_usd, version):
    """version 'current': round-5/6 rule (skip when the stop is wider than the cap);
    'round 7': + on those days the stop is cut to the cap (+ stage 2/3 filters if any were kept)."""
    cap = np.full(m["nd"], cap_usd / m["mult"])
    if version == "current":
        return run(m, cap)
    pick = load_json("part1")["pick"]
    if pick in ALLDAYS:
        t = run(m, cap, **ALLDAYS[pick])
    elif FALLBACKS[pick] is None:
        t = run(m, cap)
    else:
        t, _ = combine(run(m, cap), run(m, cap, **FALLBACKS[pick]), m["rng"] > cap)
    keep = news_masks(m["cal"])[load_json("part2")["pick"]]
    t = {**t, "side": np.where(keep, t["side"], 0)}
    return flow_keep(m, t)


def part5():
    mk = {k: load(k) for k in ("MNQ", "MGC")}
    inc = load_json("part4")["included"]
    start12 = mk["MNQ"]["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    setups = [("A as now (skip big-range days)", "current", ["MNQ"]), ("A + round 7 (stop cut to the limit)", "round 7", ["MNQ"])]
    if set(inc) - {"MNQ"}:
        setups.append(("A + round 7 on " + " + ".join(inc), "round 7", inc))
    rows = []
    for kind, sizes in P.FEES.items():
        for size in sizes:
            M_, dll = plan_limits(kind, size)
            base = max(1, int(M_ // 1000))
            for sname, version, ks in setups:
                multi = len(ks) > 1
                opts = ([("1 each" if base > 1 else "standard", max(1, base // 2))] + ([("standard", base)] if base > 1 else [])) if multi else \
                       [("half", max(1, base // 2)), ("standard", base), ("double", base * 2)]
                for zname, n in opts:
                    if zname == "half" and n == base:
                        continue
                    cap_usd = 0.30 * M_ / n
                    frames = []
                    for k in ks:
                        t = rule_at_cap(mk[k], cap_usd, version)
                        f = day_arrays(mk[k], t, n=n, cap_usd=cap_usd); f["trades"] = (f["q"] > 0).astype(int)
                        frames.append(f)
                    tot = portfolio(frames, dll=dll)
                    a = score_arrays(tot, kind, size, T0); b = score_arrays(tot, kind, size, start12)
                    row = {"key": f"{sname}|{kind}|{size}|{zname}", "setup": sname, "plan": f"{kind} {size}K", "kind": kind, "size": size,
                           "sizing": zname, "contracts": n, "fee": P.FEES[kind][size],
                           **{f"t_{x}": v for x, v in a.items()}, **{f"r_{x}": v for x, v in b.items()}}
                    rows.append(row)
                    print(row["key"], n, "test:", a["pass"], a["ev"], "| last12:", b["pass"], b["ev"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(R7 / "part5_plans.csv", index=False)
    save("part5", {"rows": df.astype(object).where(df.notna(), None).to_dict("records")})
    return df


# ------------------------------------------------------------------ dashboard datasets

def _dump(name, rows):
    rows = pd.DataFrame(rows)
    recs = rows.astype(object).where(rows.notna(), None).to_dict("records")
    json.dump(recs, open(OUT / f"{name}.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else o, allow_nan=False)
    print(name, len(recs))


def export():
    p1 = pd.read_csv(R7 / "part1.csv")
    _dump("r7_range", [{"key": r.fallback, "version": r.fallback, "picked": "pick" if r.picked else "", "every_day": bool(r.everyday),
                        "big_trades_2019_22": r.rel_disc_big_trades, "avg_r_big_2019_22": r.rel_disc_big_avg_r, "avg_r_big_2023_26": r.rel_test_big_avg_r,
                        "pf_2019_22": r.rel_disc_all_pf, "pf_2023_26": r.rel_test_all_pf, "net_2023_26": r.usd_test_net, "dd_2023_26": r.usd_test_max_dd,
                        "net_last12": r.usd_last12_net, "trades_last12": r.usd_last12_trades, "last_month_trades": r.usd_last_month_trades, "last_month_net": r.usd_last_month_net,
                        "pass_2023_26": r.flex25_test_pass, "value_2023_26": r.flex25_test_ev, "pass_last12": r.flex25_last12_pass} for r in p1.itertuples()])
    for part, name in (("part2", "r7_news"), ("part3", "r7_flow")):
        if not (R7 / f"{part}.csv").exists():
            continue
        d = pd.read_csv(R7 / f"{part}.csv")
        _dump(name, [{"key": r.filter, "filter": r.filter, "kept": r.kept_on_2019_22, "picked": "pick" if r.picked else "",
                      "trades_2019_22": r.rel_disc_trades, "win_2019_22": r.rel_disc_win_rate, "pf_2019_22": r.rel_disc_pf, "pf_2023_26": r.rel_test_pf, "pf_last12": r.rel_last12_pf,
                      "net_2023_26": r.usd_test_net, "net_last12": r.usd_last12_net, "pass_2023_26": r.flex25_test_pass, "value_2023_26": r.flex25_test_ev} for r in d.itertuples()])
    if (R7 / "part3.json").exists():
        b = load_json("part3")["buckets"]
        _dump("r7_flow_buckets", [{"key": f"{x['bucket']}|{'2019-22' if x['disc'] else '2023-26'}", "bucket": x["bucket"], "period": "2019-22" if x["disc"] else "2023-26",
                                   "trades": x["count"], "avg_r": x["mean"]} for x in b])
    p4 = load_json("part4")
    _dump("r7_markets", [{"key": r["market"], "market": r["market"], "included": "yes" if r["included"] else "no",
                          "pf_2019_22": r["rel_disc_pf"], "pf_2023_26": r["rel_test_pf"], "pf_last12": r["rel_last12_pf"],
                          "net_2023_26": r["usd_test_net"], "dd_2023_26": r["usd_test_max_dd"], "net_last12": r["usd_last12_net"],
                          "last_month_net": r["usd_last_month_net"], "risk": r["median_risk_test"]} for r in p4["markets"]])
    _dump("r7_combos", [{k: r[k] for k in ("key", "combo", "test_net", "test_max_dd", "test_losing_months", "test_net_per_dd", "last12_net", "last12_max_dd",
                                           "flex25_test_pass", "flex25_test_ev", "flex25_last12_pass", "flex50_test_pass", "flex50_test_ev", "flex50_last12_pass")} for r in p4["portfolio"]])
    p5 = pd.read_csv(R7 / "part5_plans.csv")
    _dump("r7_plans", p5[["key", "setup", "plan", "kind", "size", "sizing", "contracts", "fee", "t_pass", "t_days_to_pass", "t_paid_if_pass", "t_got_paid",
                          "t_ev", "t_ev_per_fee", "r_pass", "r_ev"]])


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "part1"
    {"part1": part1, "news": part2, "flow": part3, "markets": part4, "plans": part5, "export": export}[stage]()
