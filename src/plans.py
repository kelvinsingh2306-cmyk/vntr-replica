"""Round 6: strategy A on MNQ vs MES, and every Lucid plan (Flex, Pro, Daily, Direct; 25K-150K).

Same rules as round 5 (20-day trend, wild-day skip, 9:30-9:45 candle with the trend, first 5-minute
close outside the 9:30-9:45 range 9:50-11:00, stop 1 range, target 2 ranges, out at 16:00), plus a
per-trade risk cap of 30% of the plan's max loss. MES uses ES prices (same price, $5/point).
Sizing: 1 contract per $1,000 of max loss (the round-5 25K choice), with half and double as checks.
Each plan is simulated from every trading-day start: evaluation (if any), then up to 250 trading
days funded, with that plan's payout rules. Writes results/plans*.csv/json and dashboard datasets."""
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results" / "dashboard"
_read_parquet = pd.read_parquet
MARKET = {"name": "NQ"}


def _read(path, *a, **k):
    p = Path(path)
    if p.name == "NQ_1m_full.parquet":
        if MARKET["name"] == "ES":
            p = DATA / "ES_1m_full.parquet"
            return _read_parquet(p, *a, **k)
        df = _read_parquet(p, *a, **k)
        x = DATA / "NQ_1m_dec10.csv"
        if x.exists():
            e = pd.read_csv(x, index_col=0); e.index = pd.to_datetime(e.index, utc=True)
            df = pd.concat([df, e[~e.index.isin(df.index)][df.columns]]).sort_index()
        return df
    return _read_parquet(path, *a, **k)


pd.read_parquet = _read
import improve_a as I  # noqa: E402
import strategies as S  # noqa: E402
import zoo  # noqa: E402
from research_v2 import DISC_END  # noqa: E402

SPEC = {"MNQ": dict(src="NQ", mult=2.0, cost=1.50 + 2 * 0.50), "MES": dict(src="ES", mult=5.0, cost=1.50 + 2 * 1.25)}


@numba.njit(cache=True)
def _mfe(H, L_, ent, side, e, xi):
    nd = H.shape[0]; out = np.zeros(nd)
    for d in range(nd):
        s = side[d]
        if s == 0 or xi[d] <= ent[d]:
            continue
        best = 0.0
        for i in range(ent[d] + 1, xi[d] + 1):
            f = (H[d, i] - e[d]) if s > 0 else (e[d] - L_[d, i])
            if f > best:
                best = f
        out[d] = best
    return out


def load(market):
    MARKET["name"] = SPEC[market]["src"]
    D, F = zoo.prep()
    O, H, Lo, C = D["O"], D["H"], D["L"], D["C"]
    rth = H[:, 30:].max(1) - Lo[:, 30:].min(1)
    ratio = np.r_[np.nan, rth[:-1]] / D["atr"]
    wild = ratio > 1.3
    trend = np.where(~wild, D["trend"], 0).astype(np.int64)
    ent, side, e, st, tg, lim = I._entries(O, H, Lo, C, 30, 45, 5, S.m(11), 0, 1.0, 2.0, trend, S.m(12))
    ex = np.full(D["nd"], 419, np.int64); side = np.where(ent < ex, side, 0)
    pts, mae, xi = I.exits_be(O, H, Lo, C, ent, side, e, st, tg, ex, lim, 0.0)
    mfe = _mfe(H, Lo, ent, side, e, xi)
    drive = np.sign(C[:, 44] - O[:, 30])
    return dict(idx=D["idx"], nd=D["nd"], pts=pts, mae=mae, mfe=mfe, risk=np.abs(e - st), side_r4=side,
                side=np.where(drive * side > 0, side, 0), rng=H[:, 30:45].max(1) - Lo[:, 30:45].min(1), market=market, **SPEC[market])


def daily(m, n, cap_usd, dll, side=None):
    """Daily pnl / worst / best in $ for n contracts; skip when n x risk > cap_usd; soft daily loss limit."""
    s = m["side"] if side is None else side
    q = np.where((s != 0) & (n * m["risk"] * m["mult"] <= cap_usd), float(n), 0.0)
    pnl = m["pts"] * m["mult"] * q - m["cost"] * q
    worst = np.minimum(-(m["mae"] * m["mult"] * q + m["cost"] * q), np.minimum(pnl, 0))
    best = np.maximum(m["mfe"] * m["mult"] * q - m["cost"] * q, np.maximum(pnl, 0))
    if dll:
        hit = (q > 0) & (-worst >= dll)
        pnl = np.where(hit, -dll - 0.25 * m["mult"] * q, pnl)
        worst = np.maximum(worst, -dll - 0.25 * m["mult"] * q)
    return pnl, worst, best, q


# ------------------------------------------------------------------ Lucid plans (Dec 2026 prices with coupon)
SIZES = {25: dict(T=1250, M=1000, DLL=600), 50: dict(T=3000, M=2000, DLL=1200), 100: dict(T=6000, M=3000, DLL=1800), 150: dict(T=9000, M=4500, DLL=2700)}
FEES = {"Flex": {25: 53.20, 50: 88.90, 100: 150.50, 150: 226.10}, "Pro": {25: 81.20, 50: 126.00, 100: 190.40, 150: 255.50},
        "Daily": {25: 60.20, 50: 85.40, 100: 140.00, 150: 200.20}, "Direct": {25: 230.30, 50: 360.50, 100: 490.00}}
FLEX_MIN_DAY = {25: 100, 50: 150, 100: 200, 150: 250}; FLEX_CAP = {25: 1000, 50: 2000, 100: 2500, 150: 3000}
PRO_MIN_DAY = {25: 150, 50: 200, 100: 250, 150: 300}
PRO_CAPS = {25: [1000, 1000, 1500, 1500, 1500, 1500], 50: [1500, 1500, 2500, 2500, 3500, 3500], 100: [2000, 2000, 3000, 3000, 4000, 4000], 150: [3000, 3000, 4000, 4000, 5000, 5000]}
DIRECT = {25: dict(M=1000, DLL=0, g1=1500, g2=1250, caps=[1000] * 5), 50: dict(M=2000, DLL=1200, g1=3000, g2=2500, caps=[2000, 2000, 2000, 2500, 2500]),
          100: dict(M=3500, DLL=2100, g1=6000, g2=3500, caps=[2500, 2500, 2500, 3000, 3000])}
HORIZON = 250


def sim_eval(pnl, worst, s, T, M, cons):
    bal = peak = best = 0.0
    for j in range(s, min(len(pnl), s + HORIZON)):
        floor = 100.0 if peak >= M + 100 else peak - M
        if bal + worst[j] <= floor:
            return "fail", j
        bal += pnl[j]
        if bal <= floor:
            return "fail", j
        peak = max(peak, bal); best = max(best, pnl[j])
        if bal >= T and (cons is None or best <= cons * bal):
            return "pass", j
    return "open", None


def sim_funded(kind, size, pnl, worst, best, s, M, intraday=False):
    """Returns (paid to trader, number of payouts, blew_up)."""
    bal = peak = 0.0; paid = 0.0; npay = 0; locked = False
    days = 0; good = 0; cyc = 0.0; cyc_best = 0.0; gross = 0.0
    for j in range(s, min(len(pnl), s + HORIZON)):
        floor = 100.0 if locked else peak - M
        if bal + worst[j] <= floor:
            return paid, npay, True
        start = bal
        bal += pnl[j]
        if intraday and not locked:
            floor = max(floor, start + best[j] - M)
        if bal <= floor:
            return paid, npay, True
        peak = max(peak, bal) if not intraday else max(peak, bal, start + best[j])
        if peak >= M + 100:
            locked = True
        days += 1; cyc += pnl[j]; cyc_best = max(cyc_best, pnl[j])
        req = 0.0
        if kind == "Flex":
            good += pnl[j] >= FLEX_MIN_DAY[size]
            if good >= 5 and cyc > 0:
                req = min(FLEX_CAP[size], 0.5 * bal)
        elif kind == "Pro":
            good += pnl[j] >= PRO_MIN_DAY[size]
            if good >= 5 and days >= 10 and cyc > 0 and cyc_best <= 0.35 * cyc and npay < 6:
                req = min(PRO_CAPS[size][npay], bal - (M + 100))
        elif kind == "Daily":
            if cyc > 0:
                req = bal - (M + 100)
        elif kind == "Direct":
            g = DIRECT[size]["g1"] if npay == 0 else DIRECT[size]["g2"]
            if days >= 5 and cyc >= g and cyc_best <= 0.20 * cyc:
                req = min(DIRECT[size]["caps"][npay], cyc)
        if req >= 500:
            split = (1.0 if gross + req <= 10000 else 0.9) if kind == "Pro" else 0.9
            paid += req * split; gross += req; npay += 1; bal -= req
            days = 0; good = 0; cyc = 0.0; cyc_best = 0.0
            if (kind in ("Flex", "Direct") and npay >= 5) or (kind == "Pro" and npay >= 6):
                break
    return paid, npay, False


def score_plan(m, kind, size, n, start, end=None):
    z = SIZES[size]
    M = DIRECT[size]["M"] if kind == "Direct" else z["M"]
    dll = DIRECT[size]["DLL"] if kind == "Direct" else z["DLL"]
    pnl, worst, best, q = daily(m, n, 0.30 * M, dll)
    idx = m["idx"]
    starts = [i for i, t in enumerate(idx) if t >= start and (end is None or t <= end) and i + 60 < len(idx)]
    res = []
    for s in starts:
        if kind == "Direct":
            p, k, blown = sim_funded(kind, size, pnl, worst, best, s, M)
            res.append(("pass", 0, p, k, blown))
            continue
        r, j = sim_eval(pnl, worst, s, z["T"], M, None if kind == "Pro" else 0.40)
        if r == "pass":
            p, k, blown = sim_funded(kind, size, pnl, worst, best, j + 1, M, intraday=(kind == "Daily"))
            res.append((r, j - s + 1, p, k, blown))
        else:
            res.append((r, None, 0.0, 0, False))
    n_ = len(res); fee = FEES[kind][size]
    passed = [x for x in res if x[0] == "pass"]
    p_pass = len(passed) / n_
    avg_paid = float(np.mean([x[2] for x in passed])) if passed else 0.0
    ev = p_pass * avg_paid - fee
    return {"pass": round(p_pass, 3), "fail": round(sum(x[0] == "fail" for x in res) / n_, 3),
            "days_to_pass": float(np.median([x[1] for x in passed])) if passed and kind != "Direct" else None,
            "paid_if_pass": round(avg_paid), "got_paid": round(sum(x[2] > 0 for x in res) / n_, 3),
            "blown_before_payout": round(sum(x[4] and x[2] == 0 for x in passed) / max(len(passed), 1), 3),
            "ev": round(ev), "ev_per_fee": round(ev / fee, 2), "fee": fee,
            "trades_per_month": round(float((q[(idx >= start)] > 0).sum()) / max(1, (idx >= start).sum() / 21), 1)}


def periods(m, n=1, cap=300):
    pnl, worst, best, q = daily(m, n, cap, 600)
    d = pd.DataFrame({"pnl": pnl, "worst": worst, "side": np.where(q > 0, 1, 0), "qty": q, "risk_usd": q * m["risk"] * m["mult"]}, index=m["idx"])
    start12 = m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    return I.periods(d, start12), d


def main():
    T0 = DISC_END + pd.Timedelta(days=1)
    markets = {k: load(k) for k in ("MNQ", "MES")}
    # ---- market comparison at 1 contract, 25K cap ($300)
    mrows = []
    for k, m in markets.items():
        start12 = m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
        for vname, side, cap in (("round 4 rule", m["side_r4"], 1e9), ("+ candle", m["side"], 1e9), ("+ candle + $300 cap", m["side"], 300)):
            pnl, worst, best, q = daily(m, 1, cap, 600, side=side)
            d = pd.DataFrame({"pnl": pnl, "worst": worst, "side": np.where(q > 0, 1, 0), "qty": q, "risk_usd": q * (m["risk"] * m["mult"] + m["cost"])}, index=m["idx"])
            p = I.periods(d, start12)
            x = d[(d.index >= start12) & (d.side != 0)]
            mrows.append({"key": f"{k}|{vname}", "market": k, "version": vname,
                          **{f"{per}_{f}": p[per][f] for per in ("disc", "test", "last12") for f in ("pf", "win_rate", "trades", "net", "max_dd")},
                          "median_risk_last12": round(float(x.risk_usd.median())) if len(x) else 0})
        lm = m["idx"] >= pd.Timestamp("2026-11-11")
        pnl, worst, best, q = daily(m, 1, 300, 600)
        print(k, "last month (Nov 11-Dec 10): trades", int((q[lm] > 0).sum()), "net", round(pnl[lm].sum()),
              "| median risk/contract by year", pd.Series(m["risk"][m["side"] != 0] * m["mult"], index=m["idx"][m["side"] != 0]).groupby(m["idx"][m["side"] != 0].year).median().round().to_dict())
    MR = pd.DataFrame(mrows); pd.set_option("display.width", 250)
    print(MR[["market", "version", "disc_pf", "test_pf", "last12_pf", "test_win_rate", "last12_trades", "last12_net", "last12_max_dd", "median_risk_last12"]].to_string())

    # ---- every plan x market x size
    rows = []
    for k, m in markets.items():
        start12 = m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
        for kind, sizes in FEES.items():
            for size in sizes:
                M = DIRECT[size]["M"] if kind == "Direct" else SIZES[size]["M"]
                base = max(1, int(M // 1000))
                for mult_name, n in (("half", max(1, base // 2)), ("standard", base), ("double", base * 2)):
                    if mult_name == "half" and n == base:
                        continue
                    a = score_plan(m, kind, size, n, T0)
                    b = score_plan(m, kind, size, n, start12)
                    rows.append({"key": f"{k}|{kind}|{size}|{mult_name}", "market": k, "plan": f"{kind} {size}K", "kind": kind, "size": size,
                                 "sizing": mult_name, "contracts": n, "fee": FEES[kind][size],
                                 **{f"t_{f}": v for f, v in a.items() if f != "fee"}, **{f"r_{f}": v for f, v in b.items() if f != "fee"}})
                    print(rows[-1]["key"], n, "test:", a["pass"], a["ev"], a["ev_per_fee"], "| last12:", b["pass"], b["ev"], b["ev_per_fee"])
    P = pd.DataFrame(rows)
    P.to_csv(ROOT / "results" / "plans.csv", index=False); MR.to_csv(ROOT / "results" / "plans_markets.csv", index=False)
    clean = lambda df: df.astype(object).where(df.notna(), None).to_dict("records")  # NaN is not valid JSON: write null
    json.dump(clean(P), open(OUT / "plans.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else o, allow_nan=False)
    json.dump(clean(MR), open(OUT / "plans_markets.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else o, allow_nan=False)
    return P, MR


if __name__ == "__main__":
    main()
