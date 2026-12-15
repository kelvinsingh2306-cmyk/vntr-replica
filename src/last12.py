"""Round 4: the two breakout strategies (plus the new noise-area momentum contender) day by
day over the last 12 months at Lucid 25K sizing, what is hurting each, fixes tested on unseen
years, and a back-to-back Lucid evaluation replay. Writes results/last12_*.csv/json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategies as S  # noqa: E402
import zoo  # noqa: E402
from research_v2 import DISC_END, DATA  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"
MULT, COST = zoo.MULT, zoo.COST

STRATS = {
    "A: ORB 9:30 (15-min range)": lambda D: S.gen_orb(D, 30, 15, 5, S.m(11), 1.0, 2.0, True),
    "B: ORB 9:00-11:00": lambda D: S.gen_orb(D, 0, 120, 60, 360, 0.5, 1.0, True),
}
NOISE = lambda D: S.run_noise(D, 1.5, 30, True)  # noqa: E731  the setting picked on 2019-2022 in zoo.py (band x1.5, checks every 30 min, with trend)


def news_days(D):
    """Days with a major 8:30 ET data release (CPI, jobs report, PPI, retail sales...), found from
    the data itself: the 8:30-8:35 volume is over 3x its usual level."""
    df = pd.read_parquet(DATA / "NQ_1m_full.parquet")
    df.index = df.index.tz_convert("America/New_York")
    t = df.index.hour * 60 + df.index.minute
    v = df[(t >= 8 * 60 + 30) & (t < 8 * 60 + 35)]["Volume"]
    v = v.groupby(v.index.normalize().tz_localize(None)).sum()
    base = v.rolling(20, min_periods=5).median().shift(1)
    flag = (v / base > 3.0).reindex(D["idx"]).fillna(False)
    return flag.to_numpy()


def trades(D, t, risk_budget=250):
    """Trade-level table for single-trade strategies at Lucid sizing."""
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    pts, mae, xi = S.exits(O, H, L, C, t["ent_i"], t["side"], t["entry"], t["stop"], t["tgt"], t["exit_i"], t["limit_fill"])
    d = zoo.daily(D, t, risk_budget=risk_budget)
    risk = np.abs(t["entry"] - t["stop"])
    rows = []
    for k in np.flatnonzero(t["side"] != 0):
        s, e, i0, i1 = t["side"][k], t["entry"][k], t["ent_i"][k], xi[k]
        seg_h, seg_l = H[k, i0 + 1:i1 + 1], L[k, i0 + 1:i1 + 1]
        mfe = ((seg_h.max() - e) if s > 0 else (e - seg_l.min())) if len(seg_h) else 0.0
        r = pts[k] / risk[k] if risk[k] > 0 else 0
        reason = "stop" if abs(pts[k] - (t["stop"][k] - e) * s) < 0.3 else "target" if abs(pts[k] - (t["tgt"][k] - e) * s) < 0.3 else "time"
        if d["qty"].iloc[k] > 0 and d["pnl"].iloc[k] <= -zoo.LUCID["dll"]:
            reason = "daily loss limit"
        rows.append({"date": D["idx"][k], "side": "long" if s > 0 else "short", "entry_time": f"{9 + (i0 + 1) // 60}:{(i0 + 1) % 60:02d}",
                     "exit_time": f"{9 + (i1 + 1) // 60}:{(i1 + 1) % 60:02d}", "entry": e, "stop": t["stop"][k], "target": t["tgt"][k],
                     "risk_pts": risk[k], "R": r, "mfe_R": mfe / risk[k] if risk[k] > 0 else 0, "reason": reason,
                     "micros": int(d["qty"].iloc[k]), "pnl": float(d["pnl"].iloc[k]), "ent_i": int(i0)})
    return pd.DataFrame(rows).set_index("date"), d


def lucid_replay(d, start, fee=53.20):
    """Back-to-back Lucid accounts from `start`: buy an eval; if it fails, buy another the next
    day; if it passes, trade the funded account until it is blown (or the data ends), then buy
    a new eval. Returns a log and totals."""
    L = zoo.LUCID
    x = d[d.index >= start]
    pnl, worst, dates = x["pnl"].to_numpy(), x["worst"].to_numpy(), x.index
    log = []; i = 0; fees = 0.0; paid = 0.0
    while i < len(x):
        fees += fee
        bal = peak = best = 0.0; j = i; res = "open"
        while j < len(x):
            floor = peak - L["mll"]
            if bal + worst[j] <= floor or bal + pnl[j] <= floor:
                res = "fail"; bal += max(pnl[j], floor - bal); break
            bal += pnl[j]; peak = max(peak, bal); best = max(best, pnl[j])
            if bal >= L["target"] and best <= L["consistency"] * bal:
                res = "pass"; break
            j += 1
        log.append({"phase": "evaluation", "start": str(dates[i].date()), "end": str(dates[min(j, len(x) - 1)].date()),
                    "result": res, "days": min(j, len(x) - 1) - i + 1, "pnl": round(bal), "paid_out": 0})
        if res != "pass":
            i = j + 1
            if res == "open":
                break
            continue
        # funded
        k = j + 1; bal = peak = 0.0; locked = False; qual = 0; since = 0.0; got = 0.0; npay = 0; fres = "open"
        while k < len(x):
            floor = L["lock_floor"] if locked else peak - L["mll"]
            if bal + worst[k] <= floor or bal + pnl[k] <= floor:
                fres = "blown"; break
            bal += pnl[k]; since += pnl[k]; peak = max(peak, bal)
            if bal >= L["lock_at"]:
                locked = True
            if pnl[k] >= L["payout_day"]:
                qual += 1
            if qual >= L["payout_days"] and since > 0:
                req = min(L["payout_max"], L["payout_share"] * bal)
                if req >= L["payout_min"]:
                    got += req * L["split"]; npay += 1; bal -= req; locked = True; qual = 0; since = 0.0
            k += 1
        paid += got
        log.append({"phase": "funded", "start": str(dates[min(j + 1, len(x) - 1)].date()), "end": str(dates[min(k, len(x) - 1)].date()),
                    "result": fres, "days": min(k, len(x) - 1) - j, "pnl": round(bal), "paid_out": round(got), "payouts": npay})
        i = k + 1
        if fres == "open":
            break
    return log, {"evals_bought": sum(1 for r in log if r["phase"] == "evaluation"), "passed": sum(1 for r in log if r["result"] == "pass"),
                 "fees": round(fees), "paid_out": round(paid), "net": round(paid - fees)}


def bucket(tr, col, bins=None, labels=None):
    x = tr.copy()
    if bins is not None:
        x["b"] = pd.cut(x[col], bins, labels=labels)
    else:
        x["b"] = x[col]
    out = []
    for b, g in x.groupby("b", observed=True):
        gd, gt = g[g.index <= DISC_END], g[g.index > DISC_END]
        out.append({"factor": col, "bucket": str(b), "disc_trades": len(gd), "disc_avg_R": round(gd["R"].mean(), 3) if len(gd) else None,
                    "test_trades": len(gt), "test_avg_R": round(gt["R"].mean(), 3) if len(gt) else None})
    return out


def main():
    D, F = zoo.prep()
    idx = D["idx"]
    news = news_days(D)
    fomc = F["fomc"].to_numpy()
    prev_rng = np.r_[np.nan, (D["H"][:, 30:].max(1) - D["L"][:, 30:].min(1))[:-1]] / D["atr"]
    close = D["C"][:, -1]
    sma20 = pd.Series(close).shift(1).rolling(20).mean().to_numpy()
    trend_str = np.abs(D["prev_close"] - sma20) / D["atr"]
    end = idx.max(); start12 = end - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    out = {"window": [str(start12.date()), str(end.date())]}
    tables, dailies = {}, {}

    for name, fn in STRATS.items():
        t = fn(D)
        tr, d = trades(D, t, 250)
        k = np.array([idx.get_loc(i) for i in tr.index])
        tr["weekday"] = tr.index.day_name().str[:3]
        tr["news_830"] = np.where(news[k], "8:30 news day", "normal day")
        tr["fed_day"] = np.where(fomc[k], "Fed day", "normal day")
        tr["vix"] = D["vix"][k]
        tr["range_atr"] = (np.abs(tr["entry"] - tr["stop"]) / (1.0 if name.startswith("A") else 0.5)) / D["atr"][k]
        tr["prev_range_atr"] = prev_rng[k]
        tr["trend_strength"] = trend_str[k]
        tr["gap_atr"] = (D["O"][k, 30] - D["prev_close"][k]) / D["atr"][k] * np.where(tr["side"] == "long", 1, -1)
        tables[name] = tr; dailies[name] = d
        diag = []
        diag += bucket(tr, "weekday")
        diag += bucket(tr, "news_830")
        diag += bucket(tr, "fed_day")
        diag += bucket(tr, "vix", [0, 15, 20, 25, 100], ["<15", "15-20", "20-25", "25+"])
        diag += bucket(tr, "range_atr", [0, 0.15, 0.25, 0.4, 0.6, 9], ["tiny", "small", "medium", "large", "huge"])
        diag += bucket(tr, "prev_range_atr", [0, 0.7, 1.0, 1.3, 9], ["quiet day before", "normal", "busy", "wild day before"])
        diag += bucket(tr, "trend_strength", [0, 0.5, 1.0, 2.0, 99], ["weak trend", "moderate", "strong", "very strong"])
        diag += bucket(tr, "gap_atr", [-9, -0.3, 0.3, 9], ["gapped against trade", "small gap", "gapped with trade"])
        diag += bucket(tr, "entry_time", None)
        diag += bucket(tr, "reason", None)
        out[name] = {"diagnosis": diag}
        # losers that were winning first: share of stopped trades that reached +1R before the stop
        st = tr[tr["reason"] == "stop"]
        out[name]["stopped_after_1R"] = round(float((st["mfe_R"] >= 1).mean()), 3)
        out[name]["stopped_after_half_R"] = round(float((st["mfe_R"] >= 0.5).mean()), 3)
        print(f"\n=== {name}  trades {len(tr)}  stopped trades that were +1R first: {out[name]['stopped_after_1R']:.0%}, +0.5R: {out[name]['stopped_after_half_R']:.0%}")
        dd = pd.DataFrame(diag)
        print(dd.to_string())

    # noise-area momentum daily at Lucid sizing (fixed micros: risk proxy is fuzzy for a multi-trade strategy)
    nz = NOISE(D)
    for q in (2, 3, 4):
        dailies[f"C: Noise-area momentum ({q} micros)"] = zoo.daily(D, nz, qty=q)

    # last 12 months, day by day
    keys = ["A: ORB 9:30 (15-min range)", "B: ORB 9:00-11:00", "C: Noise-area momentum (3 micros)"]
    day = pd.DataFrame({k: dailies[k]["pnl"] for k in keys})
    day = day[day.index >= start12]
    out["last12"] = {k: {"net": round(float(day[k].sum())), "days_traded": int((dailies[k].loc[day.index, "side"] != 0).sum()),
                         "win_days": int((day[k] > 0).sum()), "loss_days": int((day[k] < 0).sum()),
                         "best_day": round(float(day[k].max())), "worst_day": round(float(day[k].min())),
                         "max_dd": round(float((day[k].cumsum() - day[k].cumsum().cummax()).min())),
                         "months_up": int((day[k].resample("ME").sum() > 0).sum()), "months": int(len(day[k].resample("ME").sum()))} for k in keys}
    print("\nLAST 12 MONTHS", json.dumps(out["last12"], indent=1))
    print(day.resample("ME").sum().round(0))

    # Lucid back-to-back replay over the last 12 months, several sizes
    rep = []
    for name in STRATS:
        for rb in (150, 200, 250, 300, 350):
            d = zoo.daily(D, STRATS[name](D), risk_budget=rb)
            log, tot = lucid_replay(d, start12)
            rep.append({"strategy": name, "size": f"risk ${rb}/trade", **tot})
            if rb == 250:
                out[name]["lucid_log"] = log
    for q in (2, 3, 4):
        log, tot = lucid_replay(dailies[f"C: Noise-area momentum ({q} micros)"], start12)
        rep.append({"strategy": "C: Noise-area momentum", "size": f"{q} micros", **tot})
        if q == 3:
            out["C: Noise-area momentum (3 micros)"] = {"lucid_log": log}
    # replay over the whole unseen period too (2023-2026), for a bigger sample
    rep_all = []
    for name in STRATS:
        for rb in (200, 250, 300):
            log, tot = lucid_replay(zoo.daily(D, STRATS[name](D), risk_budget=rb), DISC_END)
            rep_all.append({"strategy": name, "size": f"risk ${rb}/trade", **tot})
    for q in (2, 3, 4):
        log, tot = lucid_replay(dailies[f"C: Noise-area momentum ({q} micros)"], DISC_END)
        rep_all.append({"strategy": "C: Noise-area momentum", "size": f"{q} micros", **tot})
    out["replay_12m"] = rep; out["replay_2023_2026"] = rep_all
    print(pd.DataFrame(rep).to_string()); print(pd.DataFrame(rep_all).to_string())

    # fixes: each judged on 2019-2022 first (keep if PF up and net >= 80%), then scored on 2023-2026
    fomc_m = ~fomc; vix15 = D["vix"] >= 15
    base1 = {"A: ORB 9:30 (15-min range)": zoo.daily(D, STRATS["A: ORB 9:30 (15-min range)"](D), qty=1),
             "B: ORB 9:00-11:00": zoo.daily(D, STRATS["B: ORB 9:00-11:00"](D), qty=1),
             "C: Noise-area momentum": zoo.daily(D, nz, qty=1)}
    fix_defs = {"skip Fed days": fomc_m, "only when VIX is 15+": vix15}
    for th in (1.2, 1.3, 1.5):
        fix_defs[f"skip the day after a wild day (range > {th}x normal)"] = ~(prev_rng > th)
    fix_defs["skip Fed days + VIX 15+ + day after wild day (1.3x)"] = fomc_m & vix15 & ~(prev_rng > 1.3)
    fixes = []
    for name, d in base1.items():
        for fx, m_ in [("no fix", np.ones(len(d), bool))] + list(fix_defs.items()):
            x = d.copy(); x.loc[~m_, ["pnl", "worst", "side", "qty"]] = 0
            row = {"strategy": name, "fix": fx}
            for lab, sub in (("disc", x[x.index <= DISC_END]), ("test", x[x.index > DISC_END]), ("last12", x[x.index >= start12])):
                p = sub["pnl"]; w, l = p[p > 0].sum(), -p[p < 0].sum()
                row[f"{lab}_pf"] = round(w / l, 2) if l else None; row[f"{lab}_net"] = round(float(p.sum()))
                row[f"{lab}_trades"] = int((sub["side"] != 0).sum()); row[f"{lab}_max_dd"] = round(float((p.cumsum() - p.cumsum().cummax()).min()))
            fixes.append(row)
    fx = pd.DataFrame(fixes)
    for name in base1:
        b = fx[(fx.strategy == name) & (fx.fix == "no fix")].iloc[0]
        sel = fx.strategy == name
        fx.loc[sel, "kept_on_2019_22"] = (fx.loc[sel, "disc_pf"] > b.disc_pf) & (fx.loc[sel, "disc_net"] >= 0.8 * b.disc_net) & (fx.loc[sel, "fix"] != "no fix")
    print(fx.to_string())
    out["fixes"] = fx.to_dict("records")
    out["note_fixes"] = "The day-after-a-wild-day pattern was spotted in a table that showed both periods, so it is not fully blind; it held at 1.2x, 1.3x and 1.5x."

    # save
    for name, tr in tables.items():
        tr.to_csv(RES / f"trades_{name[0]}.csv")
    full = pd.DataFrame({k: dailies[k]["pnl"] for k in dailies})
    full.to_csv(RES / "last12_daily_all.csv")
    (RES / "last12.json").write_text(json.dumps(out, indent=1, default=str))
    return D, F, tables, dailies, out


if __name__ == "__main__":
    main()
