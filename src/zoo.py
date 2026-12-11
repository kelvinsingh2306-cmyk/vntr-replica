"""Round 3: run the strategy zoo, pick settings on 2019-2022 only, blind-test on 2023-2026,
look separately at the recent market (2025-2026), and score each candidate on Lucid
Trading's 25K Flex rules. Writes results/zoo_*.json/csv."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_v2 import build_days, features, DISC_END  # noqa: E402
from engine import stats  # noqa: E402
import strategies as S  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
MULT, COST = 2.0, 1.50 + 2 * 0.25 * 2.0
RECENT = pd.Timestamp("2025-01-01")

LUCID = {"fee": 53.20, "target": 1250, "mll": 1000, "dll": 600, "consistency": 0.40,
         "max_micros": 20, "payout_day": 100, "payout_days": 5, "payout_min": 500, "payout_max": 1000,
         "payout_share": 0.5, "split": 0.9, "lock_at": 1100, "lock_floor": 100, "max_payouts": 5}


def prep():
    days, O, H, L, C, V, df = build_days()
    F = features(days, O, H, L, C, V, df)
    idx = pd.DatetimeIndex(days)
    # overnight session high/low: 18:00 the evening before to 9:29 ET
    t = df.index.hour * 60 + df.index.minute
    on = df[(t >= 18 * 60) | (t < 9 * 60 + 30)]
    key = (on.index + pd.Timedelta(hours=6)).normalize().tz_localize(None)
    g = on.groupby(key).agg(hi=("High", "max"), lo=("Low", "min"))
    onhl = g.reindex(idx)
    rth_hi = H[:, 30:].max(1); rth_lo = L[:, 30:].min(1)
    o5, h5, l5, c5 = S.to5(O, H, L, C)
    close = C[:, -1]
    trend = np.sign(pd.Series(close).shift(1) - pd.Series(close).shift(1).rolling(20).mean()).fillna(0).to_numpy().astype(np.int64)
    D = dict(nd=len(idx), idx=idx, O=O, H=H, L=L, C=C, V=V, o5=o5, h5=h5, l5=l5, c5=c5,
             on_hi=onhl["hi"].to_numpy(), on_lo=onhl["lo"].to_numpy(),
             pd_hi=np.r_[np.nan, rth_hi[:-1]], pd_lo=np.r_[np.nan, rth_lo[:-1]],
             or15_hi=H[:, 30:45].max(1), or15_lo=L[:, 30:45].min(1),
             prev_close=np.r_[np.nan, close[:-1]], atr=F["atr"].to_numpy(), trend=trend, vix=F["vix"].to_numpy())
    return D, F


def daily(D, t, risk_budget=None, qty=2, vix_min=0):
    if isinstance(t, tuple):  # multi-trade strategies return (points, mae, round trips, risk proxy)
        pts, mae, ntr, rk = t
        side = (ntr > 0).astype(np.int64)
        t = {"entry": np.zeros(D["nd"]), "stop": rk, "side": side}
        ntrades = ntr
    else:
        pts, mae, xi = S.exits(D["O"], D["H"], D["L"], D["C"], t["ent_i"], t["side"], t["entry"], t["stop"], t["tgt"], t["exit_i"], t["limit_fill"])
        ntrades = (t["side"] != 0).astype(np.int64)
    side = t["side"].copy()
    if vix_min:
        side = np.where(D["vix"] >= vix_min, side, 0)
    risk = np.abs(t["entry"] - t["stop"])
    if risk_budget:
        q = np.floor(risk_budget / np.maximum(risk * MULT + COST, 1e-9)).clip(0, LUCID["max_micros"])
    else:
        q = np.full(D["nd"], float(qty))
    q = np.where(side != 0, q, 0)
    pnl = pts * MULT * q - COST * q * np.maximum(ntrades, 1)
    worst = -(mae * MULT * q + COST * q)
    hit = (q > 0) & (-worst >= LUCID["dll"])
    pnl = np.where(hit, -LUCID["dll"] - 0.25 * MULT * q, pnl)
    worst = np.maximum(worst, -LUCID["dll"] - 0.25 * MULT * q)
    worst = np.minimum(worst, np.minimum(pnl, 0))
    return pd.DataFrame({"pnl": pnl, "worst": np.where(q > 0, worst, 0), "side": np.where(q > 0, side, 0), "qty": q,
                         "risk_pts": np.where(q > 0, risk, 0)}, index=D["idx"])


def period_stats(d):
    out = {}
    for name, x in (("discovery", d[d.index <= DISC_END]), ("test", d[d.index > DISC_END]),
                    ("recent", d[d.index >= RECENT]), ("all", d)):
        s = stats(x["pnl"]); tr = x[x["side"] != 0]
        s["trades"] = int(len(tr)); s["per_trade"] = float(tr["pnl"].mean()) if len(tr) else 0.0
        s["win_trades"] = float((tr["pnl"] > 0).mean()) if len(tr) else 0.0
        out[name] = s
    return out


# ------------------------------------------------------------------ Lucid 25K Flex simulation

def lucid_eval(pnl, worst, start, horizon=250):
    """Walk an evaluation forward from day `start`. Returns (result, days, end_index)."""
    L_ = LUCID
    bal = 0.0; peak = 0.0; best_day = 0.0
    for j in range(start, min(len(pnl), start + horizon)):
        floor = peak - L_["mll"]
        if bal + worst[j] <= floor:
            return "fail", j - start + 1, j
        bal += pnl[j]
        if bal <= floor:
            return "fail", j - start + 1, j
        peak = max(peak, bal)
        best_day = max(best_day, pnl[j])
        if bal >= L_["target"] and best_day <= L_["consistency"] * bal:
            return "pass", j - start + 1, j
    return "open", j - start + 1, None


def lucid_funded(pnl, worst, start, horizon=250):
    """Funded phase from day `start`. Returns total $ paid to the trader (after split)."""
    L_ = LUCID
    bal = 0.0; peak = 0.0; locked = False; paid = 0.0; npay = 0
    qual = 0; since = 0.0
    for j in range(start, min(len(pnl), start + horizon)):
        floor = L_["lock_floor"] if locked else peak - L_["mll"]
        if bal + worst[j] <= floor:
            return paid, npay, "blown"
        bal += pnl[j]; since += pnl[j]
        if bal <= floor:
            return paid, npay, "blown"
        peak = max(peak, bal)
        if bal >= L_["lock_at"]:
            locked = True
        if pnl[j] >= L_["payout_day"]:
            qual += 1
        if qual >= L_["payout_days"] and since > 0:
            req = min(L_["payout_max"], L_["payout_share"] * bal)
            if req >= L_["payout_min"]:
                paid += req * L_["split"]; npay += 1; bal -= req; locked = True
                qual = 0; since = 0.0
                if npay >= L_["max_payouts"]:
                    return paid, npay, "max_payouts"
    return paid, npay, "open"


def lucid_score(d, start_from=None):
    pnl = d["pnl"].to_numpy(); worst = d["worst"].to_numpy()
    starts = [i for i, t in enumerate(d.index) if (start_from is None or t >= start_from) and i + 60 < len(d)]
    res = []; days_pass = []; payouts = []
    for s in starts:
        r, n, end = lucid_eval(pnl, worst, s)
        res.append(r)
        if r == "pass":
            days_pass.append(n)
            p, k, _ = lucid_funded(pnl, worst, end + 1)
            payouts.append(p)
    n = len(res)
    p_pass = res.count("pass") / n; p_fail = res.count("fail") / n
    avg_pay = float(np.mean(payouts)) if payouts else 0.0
    ev = p_pass * avg_pay - LUCID["fee"]
    return {"evals": n, "pass": round(p_pass, 3), "fail": round(p_fail, 3), "open": round(1 - p_pass - p_fail, 3),
            "median_days_to_pass": float(np.median(days_pass)) if days_pass else None,
            "avg_payout_if_pass": round(avg_pay), "ev_per_eval": round(ev)}


# ------------------------------------------------------------------ grids

def grids(D):
    G = {}
    G["ORB 9:00-11:00 (current)"] = [((s, tp, tr), lambda s=s, tp=tp, tr=tr: S.gen_orb(D, 0, 120, 60, 360, s, tp, tr))
                                     for s, tp, tr in itertools.product([0.5, 1.0], [1.0, 1.5, 2.0], [False, True])]
    G["ORB from 9:30 open"] = [((n, st, tp, tr), lambda n=n, st=st, tp=tp, tr=tr: S.gen_orb(D, 30, n, 1 if n < 15 else 5, S.m(11), st, tp, tr))
                               for n, st, tp, tr in itertools.product([5, 15, 30], [0.5, 1.0], [1.0, 2.0], [False, True])]
    G["ICT Silver Bullet (FVG 10-11am after sweep)"] = [((ref, tp, g, tr), lambda ref=ref, tp=tp, g=g, tr=tr: S.gen_silver(D, ref, 1, tp, g, (10, 11), tr))
                                                       for ref, tp, g, tr in itertools.product(["overnight", "prior_day", "or15"], [1.0, 2.0, 3.0], [1.0, 3.0], [False, True])]
    G["ICT liquidity sweep reversal"] = [((ref, tp, mid, tr), lambda ref=ref, tp=tp, mid=mid, tr=tr: S.gen_sweep(D, ref, (9.5, 11), tp, 0.05, tr, mid))
                                         for ref, tp, mid, tr in itertools.product(["overnight", "prior_day"], [1.0, 2.0], [False, True], [False, True])]
    G["ICT FVG in 9:30-11 killzone"] = [((tp, g, tr), lambda tp=tp, g=g, tr=tr: S.gen_silver(D, "overnight", 0, tp, g, (9.5, 11), tr))
                                        for tp, g, tr in itertools.product([1.0, 2.0, 3.0], [1.0, 3.0, 6.0], [False, True])]
    G["VWAP reversion"] = [((k, sk, tr), lambda k=k, sk=sk, tr=tr: S.gen_vwap(D, S.m(10, 30), S.m(15), k, sk, tr))
                           for k, sk, tr in itertools.product([1.5, 2.0, 2.5, 3.0], [0.5, 1.0, 1.5], [False, True])]
    G["5-min ORB (Zarattini paper)"] = [((tp, tr), lambda tp=tp, tr=tr: S.gen_orb5_paper(D, tp, tr))
                                        for tp, tr in itertools.product([2.0, 5.0, 10.0], [False, True])]
    G["Intraday momentum (Gao et al.)"] = [((mv, sa, tr), lambda mv=mv, sa=sa, tr=tr: S.gen_intraday_mom(D, mv, sa, tr))
                                           for mv, sa, tr in itertools.product([0.0, 0.1, 0.25], [0.25, 0.5], [False, True])]
    G["Noise-area momentum (Zarattini et al.)"] = [((vm, st, tr), lambda vm=vm, st=st, tr=tr: S.run_noise(D, vm, st, tr))
                                                   for vm, st, tr in itertools.product([1.0, 1.5, 2.0], [30, 60], [False, True])]
    G["Gap fade"] = [((lo, hi, sf, ex, tr), lambda lo=lo, hi=hi, sf=sf, ex=ex, tr=tr: S.gen_gap(D, lo, hi, sf, ex, tr))
                     for lo, hi, sf, ex, tr in itertools.product([0.1, 0.25], [0.6, 1.0], [0.5, 1.0], [S.m(11), S.m(15, 55)], [False, True])]
    return G


def main():
    D, F = prep()
    G = grids(D)
    rows = []; best = {}; dailies = {}
    for fam, cfgs in G.items():
        cand = []
        for params, fn in cfgs:
            t = fn()
            d = daily(D, t, qty=2)
            ps = period_stats(d)
            cand.append((params, d, ps))
            rows.append({"family": fam, "params": str(params), **{f"{k}_{f}": round(ps[k][f], 3) for k in ("discovery", "test", "recent")
                                                                 for f in ("net", "profit_factor", "trades", "per_trade", "max_dd")}})
        # pick on DISCOVERY only: best profit factor with >= 150 trades
        ok = [c for c in cand if c[2]["discovery"]["trades"] >= 150] or cand
        pick = max(ok, key=lambda c: c[2]["discovery"]["profit_factor"])
        fam_test = [c[2]["test"]["profit_factor"] for c in cand if c[2]["test"]["trades"] >= 50]
        fam_rec = [c[2]["recent"]["profit_factor"] for c in cand if c[2]["recent"]["trades"] >= 25]
        best[fam] = {"params": str(pick[0]), **{k: {f: round(v, 3) for f, v in pick[2][k].items()} for k in ("discovery", "test", "recent", "all")},
                     "family_median_test_pf": round(float(np.median(fam_test)), 3) if fam_test else None,
                     "family_share_test_pf_gt_1": round(float(np.mean(np.array(fam_test) > 1)), 3) if fam_test else None,
                     "family_median_recent_pf": round(float(np.median(fam_rec)), 3) if fam_rec else None,
                     "configs": len(cand), "_fn": [fn for p, fn in cfgs if p == pick[0]][0]}
        b = best[fam]
        print(f"{fam:45s} pick {b['params']:32s} DISC PF {b['discovery']['profit_factor']:.2f} ({b['discovery']['trades']}) | "
              f"TEST PF {b['test']['profit_factor']:.2f} net {b['test']['net']:>7,.0f} ({b['test']['trades']}) | RECENT PF {b['recent']['profit_factor']:.2f} | "
              f"family median test PF {b['family_median_test_pf']}, share>1 {b['family_share_test_pf_gt_1']}")
    pd.DataFrame(rows).to_csv(RES / "zoo_grid.csv", index=False)

    # Lucid 25K Flex: size each pick by $ risk per trade, evaluations started on every test-period day
    luc = []
    for fam, b in best.items():
        t = b["_fn"]()
        for rb in (100, 150, 250, 350, 500):
            for vmin in (0, 15):
                d = daily(D, t, risk_budget=rb, vix_min=vmin)
                sc = lucid_score(d, start_from=DISC_END)
                ps = period_stats(d)
                luc.append({"family": fam, "risk_per_trade": rb, "vix_min": vmin, **sc, "test_net": round(ps["test"]["net"]),
                            "test_max_dd": round(ps["test"]["max_dd"]), "avg_micros": round(float(d.loc[d.side != 0, "qty"].mean()), 1)})
                dailies[(fam, rb, vmin)] = d
    lu = pd.DataFrame(luc)
    pd.set_option("display.width", 250)
    print(lu.sort_values("ev_per_eval", ascending=False).head(25).to_string())
    lu.to_csv(RES / "zoo_lucid.csv", index=False)
    for b in best.values():
        b.pop("_fn")
    (RES / "zoo_best.json").write_text(json.dumps(best, indent=1, default=str))
    return D, best, lu, dailies


if __name__ == "__main__":
    main()
