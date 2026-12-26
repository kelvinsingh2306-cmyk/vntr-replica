"""Round 14: every strategy (A, A7, B, C, D, dip buying, trend) on every prop account in round14_firms.py.

Method, fixed before the first run
  Years : each strategy is scored on the years it was NOT picked on: A, A7, B, C on 2010-18, D on 2019-26, dips on 2009-26 (rule from a
          2008 book), trend on 2013-26 (2012 paper). The flattering years are shown next to it.
  Paths : 4,000 redrawn futures per case, made of 10-day blocks of real days from those years. Evaluation up to 500 trading days, funded up to 500.
  Coin flip : the same trades with their average profit taken out. An account only shows skill if it beats this.
  Size  : main table risks about 30% of the max loss per trade at most (whole micros, 1 MNQ = up to $300; CFDs are fractional). 15% and 50% are in the size test.
  Dollars : every year scaled to today's NQ size, as in round 12. Swing trades use daily bars, low against the previous close, today's index level.
  Value : payouts after split, minus every fee (monthly fees until pass, activation on pass, payout fees), per evaluation bought.
Not modelled: bad fills, a firm refusing or changing a payout, inactivity rules, news bans, being moved to a live account."""
import functools
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12 as Z  # noqa: E402
import round12_losses as LS  # noqa: E402
import strategies as S  # noqa: E402
from round13_etf import C as ETFC  # noqa: E402
from round13_etf import T15  # noqa: E402
from round14_firms import FIRMS  # noqa: E402

OUTD = Z.R.RES / "round14"; OUTD.mkdir(exist_ok=True)
DATA = Z.R.DATA
NP, H = 4000, 500
CLEAN = {"A": ("2010-01-01", "2018-12-31"), "A7": ("2010-01-01", "2018-12-31"), "B": ("2010-01-01", "2018-12-31"), "C": ("2010-01-01", "2018-12-31"), "D": ("2019-01-01", "2026-12-31"),
         "dips SPY": ("2009-01-01", "2026-12-31"), "dips QQQ": ("2009-01-01", "2026-12-31"), "trend": ("2013-01-01", "2026-12-31")}
SEEN = {k: ("2019-01-01", "2026-12-31") for k in CLEAN}; SEEN["D"] = ("2010-01-01", "2018-12-31")
LAST = ("2025-12-24", "2026-12-31")


# ------------------------------------------------------------------ strategies as daily (pnl, worst, best) per unit
def rule_d(m):
    """D: 45-minute range from 9:30, first 5-min close outside by 11:00, stop half the range (cut to the cap), target 2 stops of the full half range, out 16:00, candle agrees, no wild day before."""
    D = m["D"]; O, Hi, L, C = D["O"], D["H"], D["L"], D["C"]; nd = m["nd"]; cap = Z.R.cap_points(m, True)
    hi, lo = Hi[:, 30:75].max(1), L[:, 30:75].min(1); drive = np.sign(C[:, 74] - O[:, 30]); ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64)
    for d in range(nd):
        for i in range(79, 121, 5):
            s = 1 if C[d, i] > hi[d] else (-1 if C[d, i] < lo[d] else 0)
            if s:
                if s * drive[d] > 0 and not m["wild"][d]:
                    side[d], ent[d] = s, i
                break
    e = C[np.arange(nd), ent]; raw = .5 * (hi - lo); risk = np.minimum(raw, cap); side = np.where(risk >= 1, side, 0)
    return dict(side=side, ent=ent, entry=e, stop=e - side * risk, tgt=e + side * 2 * raw, risk=risk, rng=(hi, lo))


def rule_b(m):
    D = m["D"]; b = S.gen_orb(D, 0, 120, 60, 360, 0.5, 1.0, True); fed = m["idx"].isin(pd.to_datetime(Z.R.FOMC))
    side = np.where((D["vix"] >= 15) & ~fed & ~m["wild"], b["side"], 0)
    return dict(side=side, ent=b["ent_i"], entry=b["entry"], stop=b["stop"], tgt=b["tgt"], risk=np.maximum(np.abs(b["entry"] - b["stop"]), 1e-9))


def unit(m, t, cost_mult=1.0):
    """Dollars per 1 MNQ at today's market size: (pnl, worst open loss, best open profit)."""
    k = 2 * 150.0 / Z.R.cap_points(m, True); on = t["side"] != 0; c = m["cost_today"] * cost_mult
    p = np.where(on, (t["pts"] - c) * k, 0.0)
    return np.column_stack([p, np.where(on, np.minimum(-(t["mae"] + c) * k, np.minimum(p, 0)), 0.0), np.where(on, np.maximum((t["mfe"] - c) * k, np.maximum(p, 0)), 0.0)])


def intraday(cost_mult=1.0):
    m = Z.market(); T = Z.rules(m); T["B"] = rule_b(m); T["D"] = rule_d(m); U = {n: unit(m, LS.apply_exit(m, t), cost_mult) for n, t in T.items()}
    cp, cmae, cn, _ = S.run_noise(m["D"], 1.5, 30, True); on = (cn > 0) & ~m["wild"]
    U["C"] = unit(m, dict(side=on.astype(int), pts=np.nan_to_num(cp), mae=cmae, mfe=np.maximum(cp, 0)), np.maximum(cn, 1) * cost_mult)
    ok = np.arange(m["nd"]) >= 21
    idx = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize()
    return m, T, {n: pd.DataFrame(np.nan_to_num(u)[ok], idx[ok], ["pnl", "worst", "best"]) for n, u in U.items()}


def download():
    """Free Yahoo daily bars for the swing strategies: python round14.py download"""
    import yfinance as yf
    d = yf.download(T15, start="1993-01-01", auto_adjust=True, progress=False)
    for c in ("Open", "High", "Low", "Close"):
        d[c].to_csv(DATA / f"etf_{c.lower()}.csv")
    yf.download(["^IRX", "^GSPC", "^NDX"], start="1993-01-01", progress=False, auto_adjust=False)["Close"].to_csv(DATA / "rates_index.csv")


def swing():
    """Fractions of the money invested per day: pnl, worst, best, plus financing for futures (T-bill rate inside the price) and CFDs (T-bill + 2.5% a year on calendar nights)."""
    P, Lo, Hi = (pd.read_csv(DATA / f"etf_{c}.csv", index_col=0, parse_dates=True)[T15] for c in ("close", "low", "high")); ix = pd.read_csv(DATA / "rates_index.csv", index_col=0, parse_dates=True)
    rf = (ix["^IRX"] / 100).reindex(P.index).ffill().fillna(0); nights = pd.Series(P.index, P.index).diff().dt.days.fillna(1); R = P.pct_change(fill_method=None); dn = Lo / P.shift() - 1; up = Hi / P.shift() - 1; out = {}
    for c in ("SPY", "QQQ"):
        p = P[c].dropna(); d = p.diff(); u = d.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); v = (-d.clip(upper=0)).ewm(alpha=.5, adjust=False).mean(); rsi = (100 * u / (u + v)).to_numpy()
        a = (p > p.rolling(200).mean()).to_numpy(); x = (p > p.rolling(5).mean()).to_numpy(); h = 0; pos = np.zeros(len(p), int)
        for i in range(200, len(p)):
            h = 1 if (h == 0 and rsi[i] < 10 and a[i]) else (0 if h and x[i] else h); pos[i] = h
        pos = pd.Series(pos, p.index).reindex(P.index).fillna(0); held = pos.shift(1, fill_value=0); cost = pos.diff().abs().shift(1).fillna(0) * ETFC
        out[f"dips {c}"] = pd.DataFrame({"pnl": held * R[c].fillna(0) - cost, "worst": np.minimum(held * dn[c].fillna(0) - cost, 0), "best": np.maximum(held * up[c].fillna(0) - cost, 0), "held": held})
    vol = R.rolling(60).std() * 252 ** .5; me = P.groupby([P.index.year, P.index.month]).tail(1).index[:-1]; mom = P / P.shift(252) - 1
    w = ((mom > 0) * .10 / vol).where(mom.notna()).clip(0, 1).loc[me]; w = w.div(w.notna().sum(axis=1), axis=0).mul(2.0); w = w.div(np.maximum(w.sum(axis=1), 1), axis=0); W = w.reindex(P.index).ffill().shift(1).fillna(0)
    cost = W.diff().abs().sum(axis=1) * ETFC; f = lambda q: (W * q.fillna(0)).sum(axis=1) - cost
    out["trend"] = pd.DataFrame({"pnl": f(R), "worst": np.minimum(f(dn), 0), "best": np.maximum(f(up), 0), "held": W.sum(axis=1)})
    res = {}
    for n, d in out.items():
        d = d["2007-01-01":]
        for kind in ("stock", "futures", "cfd"):
            fin = 0 if kind == "stock" else (rf * nights / 365 if kind == "futures" else (rf + .025) * nights / 365) * d["held"]
            res[n, kind] = pd.DataFrame({"pnl": d["pnl"] - fin, "worst": np.minimum(d["worst"] - fin, 0), "best": d["best"]}).loc["2007-01-01":].fillna(0)
    return res, {"MES": float(ix["^GSPC"].dropna().iloc[-1] * 5), "MNQ": float(ix["^NDX"].dropna().iloc[-1] * 2)}


# ------------------------------------------------------------------ the account
DD = {"eod": 0, "intraday": 1, "static": 2}
KE = ["M", "dd", "lock", "dll", "hard", "cons", "cons_t", "days", "limit", "win_days", "win_amt"]
KF = ["M", "dd", "lock", "dll", "hard", "need", "dayp", "wait", "cons", "bal", "buf", "cyc", "pct", "minp", "maxp", "floor_after"]
DEF = {"lock": 1e9, "limit": 1e9, "pct": 1., "maxp": 1e9, "floor_after": -1e9, "bal": -1e9, "cyc": .01}


def pack(a):
    g = lambda d, K: np.array([float(DD[d[k]] if k == "dd" else (d.get(k) or 0 if k in ("cons", "cons_t", "dll") else d.get(k, DEF.get(k, 0)))) for k in K])
    f = a["fu"]; c = a["cost"]; n = 12; fill = lambda x: np.array([(x[min(i, len(x) - 1)] if x else 1e9) for i in range(n)], float)
    return g(a["ev"], KE), np.array(a["ev"]["T"], float), g(f, KF), fill(f.get("caps")), fill(f["split"]), np.array([c.get("fee", 0), c.get("monthly", 0), c.get("activation", 0), c.get("payfee", 0), c.get("refund", 0)], float)


@numba.njit(cache=True)
def one(x, w, b, e, T, f, caps, split, c, hz, pol):
    """One account on one path. pol = size multipliers: evaluation, funded, when less than half the loss room is left, funded until the floor locks. Returns passed (1/0/-1), days to pass, paid, fees, payouts, days to first payout."""
    n = len(x); j = 0; fee = c[0]; paid = 0.0
    for ph in range(len(T)):
        bal = peak = best = 0.0; nd = 0; wd = 0; ok = False; j0 = j
        while j < n and j < hz and j - j0 < e[8]:
            if c[1] > 0 and (j - j0) % 21 == 0:
                fee += c[1]
            floor = -e[0] if e[1] == 2 else min(peak - e[0], e[2]); z = pol[0] * (pol[2] if bal - floor < .5 * e[0] else 1.0); p = x[j] * z; lo = w[j] * z; hi = b[j] * z
            if e[3] > 0 and lo <= -e[3]:
                if e[4]:
                    return -1, 0, 0.0, fee, 0, 0
                p = -e[3]; lo = p
            j += 1
            if x[j - 1] == 0 and w[j - 1] == 0:
                continue
            if bal + lo <= floor:
                return -1, 0, 0.0, fee, 0, 0
            if e[1] == 1:
                peak = max(peak, bal + hi); floor = min(peak - e[0], e[2])
            bal += p; nd += 1; wd += p >= e[10]
            if bal <= floor:
                return -1, 0, 0.0, fee, 0, 0
            peak = max(peak, bal); best = max(best, p); goal = max(T[ph], best / e[6]) if e[6] > 0 else T[ph]
            if bal >= goal and (e[5] == 0 or best <= e[5] * bal) and nd >= e[7] and wd >= e[9]:
                ok = True; break
        if not ok:
            return (-1 if e[8] < 1e8 else 0), 0, 0.0, fee, 0, 0
    days = j; fee += c[2]; bal = peak = cyc = best = 0.0; good = 0; since = 0; k = 0; fl0 = -1e9; first = 0
    while j < n and j < days + hz:
        floor = -f[0] if f[1] == 2 else min(peak - f[0], f[2]); floor = max(floor, fl0); locked = floor >= f[2]; z = pol[1] * (pol[2] if bal - floor < .5 * f[0] else 1.0) * (1.0 if locked else pol[3]); p = x[j] * z; lo = w[j] * z; hi = b[j] * z
        if f[3] > 0 and lo <= -f[3] and not (f[4] and locked):
            if f[4]:
                break
            p = -f[3]; lo = p
        j += 1; since += 1
        if not (x[j - 1] == 0 and w[j - 1] == 0):
            if bal + lo <= floor:
                break
            if f[1] == 1:
                peak = max(peak, bal + hi); floor = max(min(peak - f[0], f[2]), fl0)
            bal += p
            if bal <= floor:
                break
            peak = max(peak, bal); cyc += p; best = max(best, p); good += p >= f[6]
        if (f[5] == 0 or good >= f[5]) and since >= f[7] and cyc >= f[11] and (f[8] == 0 or best <= f[8] * cyc) and bal >= f[9]:
            q = min(caps[min(k, 11)], f[12] * bal, bal - f[10])
            if q >= f[13] and q > 0:
                paid += q * split[min(k, 11)] - c[3]; bal -= q; k += 1; good = 0; since = 0; cyc = 0.0; best = 0.0
                if k == 1:
                    first = j
                    if c[4]:
                        paid += c[0]
                if f[15] > -1e8:
                    fl0 = max(fl0, f[15])
                if f[1] == 2 or f[2] > 1e8:       # static floors, and firms that hand out a fresh account after a payout
                    peak = 0.0
                if k >= f[14]:
                    break
    return 1, days, paid, fee, k, first


@numba.njit(cache=True, parallel=True)
def many(u, path, size, shift, e, T, f, caps, split, c, hz, pol):
    n = len(path); out = np.zeros((n, 6))
    for i in numba.prange(n):
        v = u[path[i]]; on = (v[:, 0] != 0) | (v[:, 1] != 0); x = np.where(on, v[:, 0] - shift, 0.0) * size; w = np.where(on, np.minimum(v[:, 1] - max(shift, 0.0), np.minimum(v[:, 0] - shift, 0)), 0.0) * size; b = np.where(on, np.maximum(v[:, 2] - max(shift, 0.0), np.maximum(v[:, 0] - shift, 0)), 0.0) * size
        r = one(x, w, b, e, T, f, caps, split, c, hz, pol)
        out[i, 0] = r[0]; out[i, 1] = r[1]; out[i, 2] = r[2]; out[i, 3] = r[3]; out[i, 4] = r[4]; out[i, 5] = r[5]
    return out


@functools.lru_cache(16)
def paths(n, seed=7, blk=10):
    return (np.random.default_rng(seed).integers(0, max(n - blk, 1), (NP, 2 * H // blk))[:, :, None] + np.arange(blk)).reshape(NP, -1)


def cut(df, per):
    return df[per[0]:per[1]].to_numpy()


def play(u, a, size, coin=False, shift=None, pt=None, pol=(1., 1., 1., 1.)):
    """u: days x 3 dollars per unit."""
    on = (u[:, 0] != 0) | (u[:, 1] != 0); s = (float(u[on, 0].mean()) if coin else 0.0) if shift is None else shift
    r = many(u, paths(len(u)) if pt is None else pt, float(size), s, *pack(a), H, np.array(pol, float)); ok = r[:, 0] == 1; net = r[:, 2] - r[:, 3]
    return {"pass": round(float(ok.mean()), 3), "days": float(np.median(r[ok, 1])) if ok.any() else None, "paid_share": round(float((r[:, 4] > 0).mean()), 3), "first_pay_days": float(np.median(r[r[:, 4] > 0, 5])) if (r[:, 4] > 0).any() else None,
            "paid": round(float(r[:, 2].mean())), "fees": round(float(r[:, 3].mean())), "value": round(float(net.mean())), "se": round(float(net.std() / NP ** .5)), "open": round(float((r[:, 0] == 0).mean()), 3)}


def micros(a, share=.30):
    x = a["ev"]["M"] * share / 300.0
    return round(x, 3) if a["kind"] != "futures" else max(1, int(x + .5))


def main():
    m, T, U = intraday(); sw, note = swing(); out = {"index_notional": note, "firms": [{k: v for k, v in a.items()} for a in FIRMS], "day": [], "swing": [], "stats": {}}
    for n, d in U.items():
        out["stats"][n] = {}
        for q, per in (("clean", CLEAN[n]), ("seen", SEEN[n]), ("last12", LAST)):
            x = d[per[0]:per[1]]["pnl"]; y = x[x != 0]; out["stats"][n][q] = {"trades": len(y), "win": round(float((y > 0).mean()), 3), "avg": round(float(y.mean()), 1), "pf": round(float(y[y > 0].sum() / -y[y < 0].sum()), 2), "p": round(Z.boot_p(y.to_numpy())[0], 4)}
    print(json.dumps(out["stats"], indent=0))
    for a in FIRMS:
        if a["kind"] == "stock":
            continue
        for n, d in U.items():
            r = {"account": a["name"], "strategy": n, "size": micros(a)}
            for q, per in (("clean", CLEAN[n]), ("seen", SEEN[n]), ("last12", LAST)):
                u = cut(d, per); r[q] = play(u, a, r["size"]); r[q + "_coin"] = play(u, a, r["size"], True)
            out["day"].append(r)
    for a in FIRMS:
        if a["overnight"] != "yes":
            continue
        acc = a["size"] * 1000
        for n in ("dips SPY", "dips QQQ", "trend"):
            d = sw[n, a["kind"]]
            if a["kind"] == "futures" and n != "trend":
                N = note["MES" if "SPY" in n else "MNQ"]; opts = [(f"{k} {'MES' if 'SPY' in n else 'MNQ'}", k * N) for k in (1, 2, 3)]
            else:
                opts = [(f"{x}x", x * acc) for x in ((1,) if a["kind"] == "stock" else (.5, 1, 2, 3))]
            for lab, notional in opts:
                r = {"account": a["name"], "strategy": n, "size": lab}
                for q, per in (("clean", CLEAN[n]), ("last12", LAST)):
                    u = cut(d, per); r[q] = play(u, a, notional); r[q + "_coin"] = play(u, a, notional, True)
                out["swing"].append(r)
    json.dump(out, open(OUTD / "firms.json", "w"), indent=1)
    show(out)


def show(out):
    g = lambda r, q: f"{r[q]['pass']:.0%}/{r[q+'_coin']['pass']:.0%} ${r[q]['value']:>6}/{r[q+'_coin']['value']:>6}"
    for r in out["day"]:
        print(r["account"][:36].ljust(37), r["strategy"].ljust(3), str(r["size"]).rjust(5), "| clean", g(r, "clean"), "| seen", g(r, "seen"), "| last12", g(r, "last12"), "| days", r["clean"]["days"], r["clean"]["first_pay_days"])
    for r in out["swing"]:
        print(r["account"][:36].ljust(37), r["strategy"].ljust(9), r["size"].rjust(6), "| clean", g(r, "clean"), "| last12", g(r, "last12"), "| days", r["clean"]["days"], "open", r["clean"]["open"], "paid", r["clean"]["paid_share"])


if __name__ == "__main__":
    download() if sys.argv[1:] == ["download"] else main()
