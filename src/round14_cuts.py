"""Round 14b: cuts. Each idea is chosen on the years its strategy was picked on and then gets one exam on the other years.
  1 rule cuts : D (chosen 2010-18, exam 2019-26), B and C (chosen 2019-26, exam 2010-18), dip buying (chosen to 2008, exam 2009-26).
                Sent to the exam only if average result AND Sharpe improve with at least half the trades kept. Passes if both improve again.
                A and A7 had the same 20 ideas in round 12, so they are not repeated.
  2 pairs     : strategies run side by side, same total risk.
  3 money rules on D: size, half size when the loss room is half gone, half size until the floor locks, bigger in the evaluation, smaller once
                funded. Best rule per account is chosen on 2010-18 and scored on 2019-26.
  4 stress    : D on every account with half its edge, and with costs doubled."""
import json

import numpy as np
import pandas as pd

import round14 as F
from round13_etf import C as ETFC

LS, Z = F.LS, F.Z
OLD, NEW = ("2010-01-01", "2018-12-31"), ("2019-01-01", "2026-12-31")


def stat(x):
    y = x[x != 0]
    return {"trades": len(y), "win": round(float((y > 0).mean()), 3), "avg": round(float(y.mean()), 4), "sharpe": round(float(x.mean() / x.std() * 252 ** .5), 2), "pf": round(float(y[y > 0].sum() / -y[y < 0].sum()), 2), "worst_dip": round(float((x.cumsum() - x.cumsum().cummax()).min()), 2)}


def judge(name, ideas, dev, exam, key):
    b = ideas["plain rule"]; bd, be = stat(b[dev[0]:dev[1]]), stat(b[exam[0]:exam[1]]); out = []
    for k, x in ideas.items():
        d = stat(x[dev[0]:dev[1]]); sent = k != "plain rule" and d["avg"] > bd["avg"] and d["sharpe"] > bd["sharpe"] and d["trades"] >= .5 * bd["trades"]; r = {"strategy": name, "idea": k, "chosen_on": d, "sent": sent}
        if sent or k == "plain rule":
            e = stat(x[exam[0]:exam[1]]); r["exam"] = e; r["p"] = round(Z.boot_p(x[exam[0]:exam[1]][lambda q: q != 0].to_numpy())[0], 4); r["passes"] = bool(sent and e["avg"] > be["avg"] and e["sharpe"] > be["sharpe"])
        out.append(r); print(name, k[:55].ljust(56), d, "| EXAM" if "exam" in r else "| -", r.get("exam", ""), r.get("p", ""), r.get("passes", ""))
    return out


def rule_cuts(m, T, U):
    out = []; idx = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize(); D = m["D"]; ok = np.arange(m["nd"]) >= 21
    for n, dev, ex in (("D", OLD, NEW), ("B", NEW, OLD)):
        t = T[n]; hi, lo = t["rng"] if "rng" in t else (D["H"][:, :120].max(1), D["L"][:, :120].min(1)); v = {}
        for k, a in LS.EXITS.items():
            p = dict(fail=0, tmin=0, tneed=0.0, trail_at=0.0, trail_r=0.0, part_at=0.0, be_after=False); p.update(a)
            pts, _, _, _ = LS.walk(D["O"], D["H"], D["L"], D["C"], t["ent"], t["side"], t["entry"], t["stop"], t["tgt"], hi, lo, **p); v[k] = (pts, t["side"])
        for k, f in LS.filters(m, {**t, "brk": t["ent"]}).items():
            v[k] = (v["plain rule"][0], np.where(f, t["side"], 0))
        k2 = 2 * 150 / Z.R.cap_points(m, True); s = {k: pd.Series(np.nan_to_num(np.where(sd != 0, (p - m["cost_today"]) * k2, 0.0))[ok], idx[ok]) for k, (p, sd) in v.items()}
        out += judge(n, s, dev, ex, n)
    c = U["C"]["pnl"]; vix = pd.Series(D["vix"][ok], idx[ok]); vol = pd.Series((m["atr"] / D["prev_close"])[ok], idx[ok]); tr = pd.Series(D["trend"][ok], idx[ok])
    out += judge("C", {"plain rule": c, "VIX 15 or higher": c.where(vix >= 15, 0), "VIX 20 or higher": c.where(vix >= 20, 0), "daily range at least 1% of price": c.where(vol >= .01, 0), "daily range at least 1.25% of price": c.where(vol >= .0125, 0),
                       "longs only": c.where(tr > 0, 0), "shorts only": c.where(tr < 0, 0)}, NEW, OLD, "C")
    return out


def dips(c, stop=0, tmax=0, first_up=False, rising=False, crash=0):
    P = pd.read_csv(F.DATA / "etf_close.csv", index_col=0, parse_dates=True)[c].dropna(); d = P.diff(); u = d.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); v = (-d.clip(upper=0)).ewm(alpha=.5, adjust=False).mean(); rsi = (100 * u / (u + v)).to_numpy()
    m2 = P.rolling(200).mean(); a = (P > m2).to_numpy() & ((m2 > m2.shift(20)).to_numpy() if rising else True); x = (P > P.rolling(5).mean()).to_numpy(); p = P.to_numpy(); r = P.pct_change().to_numpy(); out = {}; h = 0
    for i in range(221, len(p)):
        if h:
            g = p[i] / p[e] - 1
            if x[i] or (stop and g <= -stop) or (tmax and i - e >= tmax) or (first_up and g > 0):
                out[P.index[e]] = (g - 2 * ETFC) * 100; h = 0
        elif rsi[i] < 10 and a[i] and not (crash and r[i] <= -crash):
            h = 1; e = i
    return pd.Series(out).reindex(P.index).fillna(0)


def dip_cuts():
    I = {"plain rule": {}, "stop loss 2% (at the close)": dict(stop=.02), "stop loss 3%": dict(stop=.03), "stop loss 5%": dict(stop=.05), "out after 3 days at most": dict(tmax=3), "out after 5 days at most": dict(tmax=5), "out after 8 days at most": dict(tmax=8),
         "sell the first close in profit": dict(first_up=True), "only when the 200-day average is rising": dict(rising=True), "skip after a 2% down day": dict(crash=.02), "skip after a 3% down day": dict(crash=.03)}
    return sum([judge("dips " + c, {k: dips(c, **a) for k, a in I.items()}, ("1993-01-01", "2008-12-31"), ("2009-01-01", "2026-12-31"), c) for c in ("SPY", "QQQ")], [])


def pairs(U):
    out = []
    for c in (("D",), ("D", "A7"), ("D", "B"), ("D", "C"), ("B", "C"), ("A7", "B", "C"), ("D", "A7", "B", "C")):
        x = sum(U[k]["pnl"] for k in c) / len(c); out.append({"mix": "+".join(c), "2010-18": stat(x[OLD[0]:OLD[1]]), "2019-26": stat(x[NEW[0]:NEW[1]])}); print(out[-1])
    return out


POL = {"30% of the loss limit per trade (base)": (.30, (1, 1, 1, 1)), "15% per trade": (.15, (1, 1, 1, 1)), "45% per trade": (.45, (1, 1, 1, 1)), "half size when half the loss room is gone": (.30, (1, 1, .5, 1)), "half size once funded, until the floor locks": (.30, (1, 1, 1, .5)),
       "half size once funded": (.30, (1, .5, 1, 1)), "half size in the evaluation": (.30, (.5, 1, 1, 1)), "1.5x in the evaluation, half once funded": (.30, (1.5, .5, 1, 1))}


def money(U):
    d = U["D"]; o, n = F.cut(d, OLD), F.cut(d, NEW); out = []
    for a in F.FIRMS:
        if a["kind"] == "stock":
            continue
        rows = []
        for k, (sh, pol) in POL.items():
            z = F.micros(a, sh)
            if a["kind"] == "futures" and any(abs(z * q - round(z * q)) > 1e-6 for q in {pol[0] * 1.0, pol[1] * pol[3], pol[0] * pol[2]}):
                continue            # half a micro does not exist
            rows.append({"account": a["name"], "rule": k, "size": z, "chosen_on": F.play(o, a, z, pol=pol), "exam": F.play(n, a, z, pol=pol), "exam_coin": F.play(n, a, z, True, pol=pol)})
        b = max(rows, key=lambda r: r["chosen_on"]["value"]); b["picked"] = True; out += rows
        print(a["name"][:36].ljust(37), "base", rows[0]["exam"]["pass"], rows[0]["exam"]["value"], "| picked:", b["rule"][:46].ljust(47), b["exam"]["pass"], b["exam"]["value"], "coin", b["exam_coin"]["value"], "| all exam", [r["exam"]["value"] for r in rows])
    return out


def stress(U):
    d = F.cut(U["D"], NEW); l = F.cut(U["D"], F.LAST); x2 = F.cut(F.intraday(2.0)[2]["D"], NEW); on = d[:, 0] != 0; mu = d[on, 0].mean(); out = []; print("avg per trade", mu, "costs doubled", x2[on, 0].mean())
    for a in F.FIRMS:
        if a["kind"] == "stock":
            continue
        for sh in (.10, .15, .30):
            z = F.micros(a, sh)
            if a["kind"] == "futures" and out and out[-1]["account"] == a["name"] and out[-1]["size"] == z:
                continue
            r = {"account": a["name"], "share": sh, "size": z, "as_seen": F.play(d, a, z), "half_edge": F.play(d, a, z, shift=mu / 2), "double_cost": F.play(x2, a, z), "coin": F.play(d, a, z, True), "last12": F.play(l, a, z)}; out.append(r)
            print(a["name"][:34].ljust(35), sh, *[f"{k} {r[k]['pass']:.0%} ${r[k]['value']} paid {r[k]['paid_share']:.0%} |" for k in ("as_seen", "half_edge", "double_cost", "coin", "last12")], "days", r["as_seen"]["days"], r["as_seen"]["first_pay_days"])
    return out


def main():
    m, T, U = F.intraday(); out = {}
    out["rules"] = rule_cuts(m, T, U) + dip_cuts(); out["pairs"] = pairs(U); out["money"] = money(U); out["stress"] = stress(U)
    out["new_trials"] = sum(r["idea"] != "plain rule" for r in out["rules"]) + len(out["pairs"]) - 1; print("new trials", out["new_trials"])
    json.dump(out, open(F.OUTD / "cuts.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["stress"]:        # only the stress part, kept in the same file
        o = json.load(open(F.OUTD / "cuts.json")); o["stress"] = stress(F.intraday()[2]); json.dump(o, open(F.OUTD / "cuts.json", "w"), indent=1)
    else:
        main()
