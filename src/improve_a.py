"""Round 5: try to make strategy A (9:30 opening range breakout) win more often and earn more,
without fooling ourselves. Every variant is chosen on 2019-2022 only and then scored once on
2023-2026 and on the last 12 months. Then position size for Lucid 25K is chosen the same way.

Stage 1  trade structure: entry type x stop x target x time exit x breakeven
Stage 2  extra filters, one at a time, on top of the stage-1 pick
Stage 3  sizing for Lucid 25K (fixed micros vs risk-based), chosen on 2019-2022
Writes results/improve_a*.csv/json and dashboard datasets."""
import itertools
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategies as S  # noqa: E402
import zoo  # noqa: E402
from research_v2 import DISC_END  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
OUT = RES / "dashboard"
MULT, COST, L = zoo.MULT, zoo.COST, zoo.LUCID
TICK = 0.25


# ------------------------------------------------------------------ entries

@numba.njit(cache=True)
def _entries(O, H, L_, C, or_s, or_e, step, last, mode, stop_mode, tp_r, trend, fill_until):
    """mode 0 = enter at the close of the first 5-min (or `step`-min) bar beyond the range (current A);
    mode 1 = after that close, wait for a pullback to the range edge (limit order, filled only if price
    trades through by a tick before the target); mode 2 = stop order resting one tick beyond the range
    edge from 9:45 (first touch). Only the 20-day-trend side; a first close against the trend skips the
    day (modes 0, 1). stop_mode > 0: stop = stop_mode x range from the entry; 0: the far edge."""
    nd, nm = C.shape
    ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64); e = np.zeros(nd); st = np.zeros(nd)
    tg = np.zeros(nd); lim = np.zeros(nd, np.bool_)
    for d in range(nd):
        rh = H[d, or_s:or_e].max(); rl = L_[d, or_s:or_e].min(); rng = rh - rl
        tr = trend[d]
        if rng <= 0 or tr == 0:
            continue
        if mode == 2:
            lvl = rh + TICK if tr > 0 else rl - TICK
            for j in range(or_e, min(last, nm - 2) + 1):
                if (tr > 0 and H[d, j] >= lvl) or (tr < 0 and L_[d, j] <= lvl):
                    px = max(lvl, O[d, j]) if tr > 0 else min(lvl, O[d, j])
                    risk = rng * stop_mode if stop_mode > 0 else max(abs(px - (rl if tr > 0 else rh)), 1.0)
                    ent[d] = j; side[d] = tr; e[d] = px; st[d] = px - tr * risk; tg[d] = px + tr * tp_r * risk; lim[d] = True
                    break
            continue
        s = 0; i0 = -1
        for i in range(or_e - 1 + step, min(last, nm - 2) + 1, step):
            if C[d, i] > rh:
                s = 1
            elif C[d, i] < rl:
                s = -1
            if s != 0:
                i0 = i
                break
        if s == 0 or s != tr:
            continue
        if mode == 0:
            px = C[d, i0]
            risk = rng * stop_mode if stop_mode > 0 else max(abs(px - (rl if s > 0 else rh)), 1.0)
            ent[d] = i0; side[d] = s; e[d] = px; st[d] = px - s * risk; tg[d] = px + s * tp_r * risk
        else:
            px = rh if s > 0 else rl
            risk = rng * stop_mode if stop_mode > 0 else rng
            tgt = px + s * tp_r * risk
            for j in range(i0 + 1, min(fill_until, nm - 2)):
                if (s > 0 and L_[d, j] <= px - TICK) or (s < 0 and H[d, j] >= px + TICK):
                    ent[d] = j; side[d] = s; e[d] = px; st[d] = px - s * risk; tg[d] = tgt; lim[d] = True
                    break
                if (s > 0 and H[d, j] >= tgt) or (s < 0 and L_[d, j] <= tgt):
                    break
    return ent, side, e, st, tg, lim


@numba.njit(cache=True)
def exits_be(O, H, L_, C, ent_i, side, entry, stop, tgt, exit_i, limit_fill, be_r):
    """Like strategies.exits, plus an optional breakeven: once price has gone be_r x risk in favour,
    the stop moves to the entry from the next minute on (be_r <= 0: off)."""
    nd = C.shape[0]
    pts = np.zeros(nd); mae = np.zeros(nd); xi = np.full(nd, -1); mfe = np.zeros(nd)
    for d in range(nd):
        s = side[d]
        if s == 0:
            continue
        e = entry[d]; st = stop[d]; tg = tgt[d]; i0 = ent_i[d]; ie = exit_i[d]
        risk = abs(e - st)
        if ie <= i0:
            continue
        done = False
        if limit_fill[d]:
            adv = (e - L_[d, i0]) if s > 0 else (H[d, i0] - e)
            mae[d] = max(mae[d], adv)
            if (s > 0 and L_[d, i0] <= st) or (s < 0 and H[d, i0] >= st):
                pts[d] = (st - e) * s; xi[d] = i0; done = True
        if done:
            continue
        for i in range(i0 + 1, ie + 1):
            o, h, l, c = O[d, i], H[d, i], L_[d, i], C[d, i]
            adv = (e - l) if s > 0 else (h - e)
            fav = (h - e) if s > 0 else (e - l)
            if adv > mae[d]:
                mae[d] = adv
            if (s > 0 and l <= st) or (s < 0 and h >= st):
                px = min(st, o) if s > 0 else max(st, o)
                pts[d] = (px - e) * s; xi[d] = i; done = True; break
            if (s > 0 and h >= tg) or (s < 0 and l <= tg):
                px = max(tg, o) if s > 0 else min(tg, o)
                pts[d] = (px - e) * s; xi[d] = i; done = True; break
            if fav > mfe[d]:
                mfe[d] = fav
            if be_r > 0 and mfe[d] >= be_r * risk:
                st = e
        if not done:
            pts[d] = (C[d, ie] - e) * s; xi[d] = ie
    return pts, mae, xi


def to_daily(D, pts, mae, side, risk, qty=1, risk_budget=None, min_one=False):
    """Daily P&L with costs and Lucid's $600 daily loss limit (same rules as zoo.daily)."""
    if risk_budget:
        q = np.floor(risk_budget / np.maximum(risk * MULT + COST, 1e-9)).clip(0, L["max_micros"])
        if min_one:
            q = np.maximum(q, 1)
    else:
        q = np.full(D["nd"], float(qty))
    q = np.where(side != 0, q, 0)
    pnl = pts * MULT * q - COST * q
    worst = -(mae * MULT * q + COST * q)
    hit = (q > 0) & (-worst >= L["dll"])
    pnl = np.where(hit, -L["dll"] - 0.25 * MULT * q, pnl)
    worst = np.maximum(worst, -L["dll"] - 0.25 * MULT * q)
    worst = np.minimum(worst, np.minimum(pnl, 0))
    return pd.DataFrame({"pnl": pnl, "worst": np.where(q > 0, worst, 0), "side": np.where(q > 0, side, 0), "qty": q,
                         "risk_usd": np.where(q > 0, risk * MULT * q + COST * q, 0)}, index=D["idx"])


def pstats(d, pts_r=None):
    x = d[d["side"] != 0]; p = x["pnl"]
    gw, gl = p[p > 0].sum(), -p[p < 0].sum()
    eq = d["pnl"].cumsum()
    return {"trades": int(len(x)), "win_rate": round(float((p > 0).mean()), 3) if len(x) else 0.0,
            "pf": round(float(gw / gl), 3) if gl > 0 else 0.0, "net": round(float(p.sum())),
            "avg_win": round(float(p[p > 0].mean())) if (p > 0).any() else 0, "avg_loss": round(float(p[p < 0].mean())) if (p < 0).any() else 0,
            "max_dd": round(float((eq - eq.cummax()).min()))}


def periods(d, start12):
    return {"disc": pstats(d[d.index <= DISC_END]), "test": pstats(d[d.index > DISC_END]), "last12": pstats(d[d.index >= start12])}


EXIT = {"12:00": S.m(12) - 1, "14:00": S.m(14) - 1, "16:00": 419}
ENTRY = {"5-min close (current)": (0, 5), "1-min close": (0, 1), "pullback to the range edge": (1, 5), "stop order at the range edge": (2, 1)}
STOP = {"1.0x range (current)": 1.0, "0.5x range": 0.5, "far edge of the range": 0.0}
TARGET = {"1R": 1.0, "1.5R": 1.5, "2R (current)": 2.0, "3R": 3.0, "none (time exit)": 50.0}
BE = {"no": 0.0, "at +1R": 1.0}


def main():
    D, F = zoo.prep()
    idx = D["idx"]
    O, H, Lo, C = D["O"], D["H"], D["L"], D["C"]
    start12 = idx.max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    prev_rng = np.r_[np.nan, (H[:, 30:].max(1) - Lo[:, 30:].min(1))[:-1]] / D["atr"]
    calm = ~(prev_rng > 1.3)
    trend = np.where(calm, D["trend"], 0).astype(np.int64)  # wild-day skip folded into the trend gate

    def run(entry, stop, target, exit, breakeven, last=S.m(11), trend_arr=trend):
        exit_at, be = exit, breakeven
        mode, step = ENTRY[entry]
        ent, side, e, st, tg, lim = _entries(O, H, Lo, C, 30, 45, step, last, mode, STOP[stop], TARGET[target], trend_arr, S.m(12))
        ex = np.full(D["nd"], EXIT[exit_at], np.int64)
        side = np.where(ent < ex, side, 0)
        pts, mae, xi = exits_be(O, H, Lo, C, ent, side, e, st, tg, ex, lim, BE[be])
        return pts, mae, side, np.abs(e - st), dict(ent=ent, entry=e, stop=st, tgt=tg, xi=xi)

    # ---------------- stage 1: structure grid
    rows = []
    for en, sp, tp, ex, be in itertools.product(ENTRY, STOP, TARGET, EXIT, BE):
        pts, mae, side, risk, _ = run(en, sp, tp, ex, be)
        d = to_daily(D, pts, mae, side, risk, qty=1)
        p = periods(d, start12)
        rows.append({"entry": en, "stop": sp, "target": tp, "exit": ex, "breakeven": be,
                     **{f"{k}_{m}": v for k, s in p.items() for m, v in s.items()}})
    g = pd.DataFrame(rows)
    g["current"] = (g.entry == "5-min close (current)") & (g.stop == "1.0x range (current)") & (g.target == "2R (current)") & (g.exit == "16:00") & (g.breakeven == "no")
    g.to_csv(RES / "improve_a_grid.csv", index=False)
    ok = g[g.disc_trades >= 150]
    pick = ok.sort_values("disc_pf", ascending=False).iloc[0]
    cur = g[g.current].iloc[0]
    print("current:", cur[["disc_pf", "test_pf", "last12_pf", "test_win_rate", "test_net"]].to_dict())
    print("pick on 2019-22:", pick[["entry", "stop", "target", "exit", "breakeven", "disc_pf", "test_pf", "last12_pf", "test_win_rate", "test_net"]].to_dict())
    print("test PF across all", len(g), "structures: median", round(g.test_pf.median(), 3), "share > 1:", round((g.test_pf > 1).mean(), 2))
    # one dimension at a time around the current rule (what each choice does)
    dims = []
    base = dict(entry="5-min close (current)", stop="1.0x range (current)", target="2R (current)", exit="16:00", breakeven="no")
    for dim, opts in (("entry", ENTRY), ("stop", STOP), ("target", TARGET), ("exit", EXIT), ("breakeven", BE)):
        for o in opts:
            q = dict(base); q[dim] = o
            r = g[(g.entry == q["entry"]) & (g.stop == q["stop"]) & (g.target == q["target"]) & (g.exit == q["exit"]) & (g.breakeven == q["breakeven"])].iloc[0]
            dims.append({"key": f"{dim}|{o}", "change": dim, "option": o, "is_current": o == base[dim],
                         **{c: r[c] for c in ["disc_pf", "disc_win_rate", "test_pf", "test_win_rate", "test_net", "test_max_dd", "last12_pf", "last12_net", "test_trades"]}})
    dims = pd.DataFrame(dims)
    print(dims.to_string())

    # ---------------- stage 2: filters on top of the stage-1 pick and on top of the current rule
    v5 = D["V"].reshape(D["nd"], 84, 5).sum(2)
    rng15 = H[:, 30:45].max(1) - Lo[:, 30:45].min(1)
    or_atr = rng15 / D["atr"]
    gap = (O[:, 30] - D["prev_close"]) / D["atr"]
    drive = np.sign(C[:, 44] - O[:, 30])
    vix = D["vix"]
    struct = {"current rule": base, "2019-22 pick": {k: pick[k] for k in base}}
    frows = []
    for sname, sd in struct.items():
        pts, mae, side, risk, info = run(**sd)
        k5 = np.clip(info["ent"] // 5, 0, 83)
        bvol = v5[np.arange(D["nd"]), k5]
        ovol = v5[:, 6:9].mean(1)
        sgn = side
        filters = {
            "no extra filter": np.ones(D["nd"], bool),
            "range not tiny (> 0.1x daily range)": or_atr > 0.10,
            "range not huge (< 0.4x daily range)": or_atr < 0.40,
            "range between 0.1x and 0.4x": (or_atr > 0.10) & (or_atr < 0.40),
            "breakout by 10:15": info["ent"] <= S.m(10, 15),
            "breakout by 10:30": info["ent"] <= S.m(10, 30),
            "breakout bar volume above the opening bars'": bvol >= ovol,
            "first 15 minutes moved with the trade": drive * sgn > 0,
            "opened with a gap in the trade's direction": gap * sgn > 0.1,
            "no big gap against the trade": gap * sgn > -0.3,
            "breakout also beyond the overnight high/low": np.where(sgn > 0, info["entry"] > D["on_hi"], info["entry"] < D["on_lo"]),
            "VIX 15 or higher": vix >= 15,
            "VIX below 30": vix < 30,
        }
        base_d = to_daily(D, pts, mae, side, risk, qty=1)
        bp = periods(base_d, start12)
        for fname, mask in filters.items():
            s2 = np.where(mask, side, 0)
            d = to_daily(D, pts, mae, s2, risk, qty=1)
            p = periods(d, start12)
            keep = (p["disc"]["pf"] > bp["disc"]["pf"] + 0.02) and (p["disc"]["net"] >= 0.8 * bp["disc"]["net"])
            frows.append({"key": f"{sname}|{fname}", "structure": sname, "filter": fname,
                          "kept_on_2019_22": "baseline" if fname == "no extra filter" else ("yes" if keep else "no"),
                          **{f"{k}_{m}": v for k, s in p.items() for m, v in s.items()}})
    fx = pd.DataFrame(frows)
    fx.to_csv(RES / "improve_a_filters.csv", index=False)
    print(fx[["structure", "filter", "kept_on_2019_22", "disc_pf", "test_pf", "last12_pf", "test_win_rate", "test_trades"]].to_string())

    # ---------------- stage 3: sizing for Lucid 25K, chosen on 2019-2022 (risk-based sizing makes eras comparable)
    sizes = [("1 micro", dict(qty=1)), ("2 micros", dict(qty=2)),
             ("risk $150 a trade", dict(risk_budget=150)), ("risk $200 a trade", dict(risk_budget=200)),
             ("risk $250 a trade", dict(risk_budget=250)), ("risk $300 a trade", dict(risk_budget=300)),
             ("risk $400 a trade", dict(risk_budget=400)),
             ("risk $200, at least 1 micro", dict(risk_budget=200, min_one=True)),
             ("risk $250, at least 1 micro", dict(risk_budget=250, min_one=True)),
             ("risk $300, at least 1 micro", dict(risk_budget=300, min_one=True))]
    srows = []
    for sname, sd in struct.items():
        pts, mae, side, risk, info = run(**sd)
        for zname, kw in sizes:
            d = to_daily(D, pts, mae, side, risk, **kw)
            sd_ = zoo.lucid_score(d[d.index <= DISC_END])
            st_ = zoo.lucid_score(d, DISC_END + pd.Timedelta(days=1))
            x = d[(d.index > DISC_END) & (d["side"] != 0)]
            srows.append({"key": f"{sname}|{zname}", "structure": sname, "size": zname,
                          "avg_micros_test": round(float(x["qty"].mean()), 1) if len(x) else 0,
                          "median_risk_test": round(float(x["risk_usd"].median())) if len(x) else 0,
                          "disc_pass": sd_["pass"], "disc_ev": sd_["ev_per_eval"],
                          "test_pass": st_["pass"], "test_fail": st_["fail"], "test_days": st_["median_days_to_pass"],
                          "test_paid_if_pass": st_["avg_payout_if_pass"], "test_ev": st_["ev_per_eval"]})
            print(srows[-1])
    sz = pd.DataFrame(srows)
    sz.to_csv(RES / "improve_a_sizing.csv", index=False)

    json.dump({"pick": {k: (v.item() if hasattr(v, "item") else v) for k, v in pick.to_dict().items()},
               "current": {k: (v.item() if hasattr(v, "item") else v) for k, v in cur.to_dict().items()},
               "grid_test_pf_median": float(g.test_pf.median()), "grid_share_test_pf_above_1": float((g.test_pf > 1).mean()),
               "n_structures": int(len(g))}, open(RES / "improve_a.json", "w"), indent=1, default=str)
    return g, dims, fx, sz, pick


if __name__ == "__main__":
    main()
