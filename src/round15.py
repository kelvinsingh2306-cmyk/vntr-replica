"""Round 15 (Kelvin, Dec 27 2026): "Run back tests on all strategies so far over the last 5 years and see what gets our win rate the best".

One window for everything: 2021-12-27 to 2026-12-24. One line per closed trade, after costs.
  Nasdaq rules : actual dollars on 1 MNQ in each year, $2.50 a round trip (commission + 1 tick a side). Not rescaled to today's prices.
  ETF rules    : dollars on $10,000 put into each trade, 0.05% a side.
Part 1, the strategies in play: A, A7, B, C, D, dip buying (SPY, QQQ), trend following (15 ETFs, per position).
Part 2, everything else tried in rounds 3-13 that still has rules and data: the round 3 grid, the round 11 grid, the exit and filter ideas of
round 12 on A, A7, B and D, A7's target sweep, the round 13 clock trades and turn of month. Settings are listed, not re-picked, so the best ones here
are best IN HINDSIGHT.
Not covered: gold (2 years of data), ES and Russell versions, news and order-flow filters (round 7), the 10,080 neighbours of A.
Run: python round15.py"""
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round11 as E11  # noqa: E402
import round12_data as X  # noqa: E402
import round13_etf as ETF  # noqa: E402
import round13_fut as FUT  # noqa: E402
import round14 as F  # noqa: E402
import round14_cuts as CUT  # noqa: E402
import strategies as S  # noqa: E402
import zoo  # noqa: E402

LS, Z = F.LS, F.Z
START, END = pd.Timestamp("2021-12-27"), pd.Timestamp("2026-12-24")
USD, COST, STAKE = 2.0, 2.50, 10_000
OUTD = F.Z.R.RES / "round15"; OUTD.mkdir(exist_ok=True)
MIN_TRADES = 30


@numba.njit(cache=True)
def noise_trades(O, H, L, C, V, prev_close, sig, vm, step, trend, use_trend):
    """strategies._noise, but one row per round trip (day, points) instead of one number per day."""
    nd, nm = C.shape; out = []
    for d in range(nd):
        if np.isnan(prev_close[d]) or np.isnan(sig[d, 0]):
            continue
        o = O[d, 30]; up_ref = max(o, prev_close[d]); lo_ref = min(o, prev_close[d]); pv = 0.0; vv = 0.0; pos = 0; e = 0.0
        for i in range(30, nm):
            v = max(V[d, i], 1.0); pv += (H[d, i] + L[d, i] + C[d, i]) / 3 * v; vv += v; vw = pv / vv
            if i < 59 or (i + 1 - 30) % step != 0 or i >= nm - 1:
                continue
            s_ = sig[d, i - 30] * vm; ub = up_ref * (1 + s_); lb = lo_ref * (1 - s_); c = C[d, i]
            if (pos > 0 and c < max(ub, vw)) or (pos < 0 and c > min(lb, vw)):
                out.append((d, (c - e) * pos)); pos = 0
            want = 1 if c > ub else (-1 if c < lb else 0)
            if use_trend and want * trend[d] <= 0:
                want = 0
            if want != 0 and want != pos:
                if pos != 0:
                    out.append((d, (c - e) * pos))
                pos = want; e = c
        if pos != 0:
            out.append((d, (C[d, nm - 1] - e) * pos))
    return out


def window(s):
    return s[(s.index >= START) & (s.index <= END)].dropna()


def stat(s, unit="1 MNQ"):
    s = window(s).sort_index(); n = len(s)
    if n < 5:
        return {"trades": n}
    w, l = s[s > 0], s[s <= 0]; eq = np.r_[0, s.cumsum()]; q = (w.size + 1.645 ** 2 / 2) / (n + 1.645 ** 2); h = 1.645 * (q * (1 - q) / (n + 1.645 ** 2)) ** .5
    aw, al = float(w.mean()) if len(w) else 0.0, float(-l.mean()) if len(l) else 0.0
    return {"unit": unit, "trades": n, "per_year": round(n / 5, 1), "win": round(len(w) / n, 4), "win_lo90": round(q - h, 3), "win_hi90": round(q + h, 3), "avg_win": round(aw, 1), "avg_loss": round(al, 1),
            "breakeven_win": round(al / (aw + al), 3) if aw + al else None, "avg": round(float(s.mean()), 2), "net": round(float(s.sum())), "pf": round(float(w.sum() / -l.sum()), 2) if l.sum() else None,
            "worst_drop": round(float((eq - np.maximum.accumulate(eq)).min())), "p": round(Z.boot_p(s.to_numpy())[0], 4),
            "years": {int(y): [len(v), round(float((v > 0).mean()), 3), round(float(v.sum()))] for y, v in s.groupby(np.maximum(s.index.year, 2022))}}


def nasdaq():
    """{name: trades in dollars per 1 MNQ} for the strategies in play and for everything else."""
    m = Z.market(); D = m["D"]; days = pd.DatetimeIndex(m["idx"]).tz_localize(None).normalize(); T = Z.rules(m); T["B"] = F.rule_b(m); T["D"] = F.rule_d(m)
    one = lambda t: pd.Series((t["pts"] * USD - COST)[t["side"] != 0], days[t["side"] != 0])
    rows = lambda tr: pd.Series(tr[:, 6] * USD - COST, days[tr[:, 0].astype(int)])
    main, rest = {}, {}
    for n, t in T.items():
        main[n] = one(LS.apply_exit(m, t))
    args = (D["O"], D["H"], D["L"], D["C"], D["V"], D["prev_close"], S.noise_sigma(D))
    noise = lambda vm, st, tr: np.array(noise_trades(*args, vm, st, D["trend"], tr))
    c = noise(1.5, 30, True); p, _, k, _ = S.run_noise(D, 1.5, 30, True)
    assert len(c) == k.sum() and abs(c[:, 1].sum() - np.nansum(p)) < 1e-6, "C: per-trade and per-day engines disagree"
    c = c[~m["wild"][c[:, 0].astype(int)]]; main["C"] = pd.Series(c[:, 1] * USD - COST, days[c[:, 0].astype(int)])
    main["C by day"] = main["C"].groupby(level=0).sum()
    # exits and filters on the rules in play
    for n, t in T.items():
        hi, lo = t["rng"] if "rng" in t else ((D["H"][:, :120].max(1), D["L"][:, :120].min(1)) if n == "B" else (D["H"][:, 30:45].max(1), D["L"][:, 30:45].min(1)))
        for k_, a in LS.EXITS.items():
            if not a:
                continue
            q = dict(fail=0, tmin=0, tneed=0.0, trail_at=0.0, trail_r=0.0, part_at=0.0, be_after=False); q.update(a)
            pts, _, _, _ = LS.walk(D["O"], D["H"], D["L"], D["C"], t["ent"], t["side"], t["entry"], t["stop"], t["tgt"], hi, lo, **q); rest[f"{n} exit", k_] = one({**t, "pts": pts})
        base = LS.apply_exit(m, t)
        for k_, f in LS.filters(m, {**t, "brk": t["ent"]}).items():
            rest[f"{n} filter", k_] = one({**base, "side": np.where(f, t["side"], 0)})
        for x in (.125, .25, .375, .5, .75):
            rest[f"{n} closer target", f"target at {x:g} of the usual distance"] = one(LS.apply_exit(m, {**t, "tgt": t["entry"] + (t["tgt"] - t["entry"]) * x}))
    # round 3 grid
    for fam, cfg in zoo.grids(D).items():
        for par, fn in cfg:
            if fam.startswith("Noise"):
                r = noise(*par); rest[fam, str(par)] = pd.Series(r[:, 1] * USD - COST, days[r[:, 0].astype(int)]); continue
            t = fn(); pts, _, _ = S.exits(D["O"], D["H"], D["L"], D["C"], t["ent_i"], t["side"], t["entry"], t["stop"], t["tgt"], t["exit_i"], t["limit_fill"]); rest[fam, str(par)] = one({**t, "pts": pts})
    # round 11 grid
    old = pd.read_parquet; pd.read_parquet = X._full
    try:
        tdo = E11.tdo_open(m)
    finally:
        pd.read_parquet = old
    f8 = lambda *a: np.column_stack(a).astype(float); O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    g = E11.grids(m, D, E11.vwap_arr(H, L, C, D["V"]), f8(D["pd_hi"], D["on_hi"]), f8(D["pd_lo"], D["on_lo"]), f8(D["pd_hi"], D["pd_lo"], D["on_hi"], D["on_lo"], tdo, O[:, 30]), np.asarray(m["atr"], float))
    cap = Z.R.cap_points(m, True).astype(float)
    g["more trades: A7 + reversal / both sides"] = [(k_, E11.gen_a_multi(O, H, L, C, m["gate"], D["trend"].astype(np.int64), cap, i, 419)) for i, k_ in ((1, "A7, then one reversal after a stop-out"), (2, "both sides, then one reversal"))]
    for fam, l in g.items():
        for par, tr in l:
            rest[fam, par] = rows(tr)
    # round 13 clock trades, as dollars per 1 MNQ
    s = FUT.sessions("NQ"); pos = FUT.dip_state(s["c16"]); on = pos.shift(1, fill_value=0) == 1; d = lambda a, b: (s[b] - s[a]) * USD - COST; sg = np.sign(s["c1530"] - s["c16"].shift(1))
    rest["clock trades", "overnight 6 PM to 9:30 AM"] = d("o18", "o930"); rest["clock trades", "2 to 3 AM"] = d("o2", "c3"); rest["clock trades", "9:30 AM to 4 PM"] = d("o930", "c16")
    rest["clock trades", "last half hour with the day's move"] = ((s["c16"] - s["c1530"]) * sg * USD - COST)[sg != 0]
    rest["dip buying on MNQ", "9:30 AM to 4 PM only"] = d("o930", "c16")[on]; k_ = (pos != pos.shift()).cumsum()[pos == 1].reindex(s.index).shift(1)[on]
    x = d("o18", "c1645")[on].groupby(k_).sum(); x.index = pd.DatetimeIndex(pd.Series(s.index, s.index)[on].groupby(k_).first()); rest["dip buying on MNQ", "held until the bounce, out 4:45-6 PM"] = x
    return main, rest


def etfs():
    P = ETF.load(); main, rest = {}, {}
    for c in ("SPY", "QQQ"):
        x = CUT.dips(c); main[f"dips {c}"] = x[x != 0] / 100 * STAKE
        for n, a in {"stop loss 3%": dict(stop=.03), "out after 5 days at most": dict(tmax=5), "sell the first close in profit": dict(first_up=True), "only when the 200-day average is rising": dict(rising=True)}.items():
            x = CUT.dips(c, **a); rest[f"dips {c} idea", n] = x[x != 0] / 100 * STAKE
        p = P[c].dropna(); g = p.groupby([p.index.year, p.index.month]); tm = ((g.cumcount(ascending=False) <= 1) | (g.cumcount() + 1 <= 2)).astype(int); tm.iloc[-5:] = 0; rest["turn of month", c] = ETF.trades(tm, p) * STAKE
    for c in ("IWM", "EFA", "EEM"):
        x = CUT.dips(c); rest["dips on other ETFs", c] = x[x != 0] / 100 * STAKE
    # trend: a position opens at the month end that turns its 12-month return positive and closes at the one that turns it negative; still-open ones are marked at the last close
    me = P.groupby([P.index.year, P.index.month]).tail(1).index[:-1]; sig = ((P / P.shift(252) - 1) > 0).loc[me]; out = []
    for c in P:
        k = (sig[c] != sig[c].shift()).cumsum()
        for _, q in sig[c].groupby(k):
            if q.iloc[0]:
                j = me.get_loc(q.index[-1]) + 1; b = me[j] if j < len(me) else P[c].dropna().index[-1]
                if b > q.index[0]:
                    out.append((q.index[0], (P.loc[b, c] / P.loc[q.index[0], c] - 1 - 2 * ETF.C) * STAKE))
    main["trend"] = pd.Series([v for _, v in out], pd.DatetimeIndex([a for a, _ in out]))
    return main, rest, P


def main():
    nq, r1 = nasdaq(); et, r2, P = etfs(); w = P.loc[START:END]
    out = {"window": [str(START.date()), str(END.date())], "etf_data_to": str(P.index[-1].date()), "main": {n: stat(s) for n, s in nq.items()} | {n: stat(s, "$10,000 per trade") for n, s in et.items()},
           "hold_10k": {c: round(float(w[c].iloc[-1] / w[c].iloc[0] - 1) * STAKE) for c in ("SPY", "QQQ")}}
    sw = F.swing()[0]["trend", "stock"]["pnl"]; sw = sw[(sw.index >= START) & (sw.index <= END)]; e = (1 + sw).cumprod(); out["trend_portfolio_10k"] = {"net": round(float(e.iloc[-1] - 1) * STAKE), "worst_drop": round(float((e / e.cummax() - 1).min()) * STAKE)}
    out["rest"] = [{"family": k[0], "setting": k[1], **stat(s, "1 MNQ" if s is r1.get(k) else "$10,000 per trade")} for k, s in (r1 | r2).items()]
    json.dump(out, open(OUTD / "round15.json", "w"), indent=1); df = pd.DataFrame([r for r in out["rest"] if r["trades"] >= MIN_TRADES]).drop(columns="years"); df.sort_values("win", ascending=False).to_csv(OUTD / "everything_else.csv", index=False)
    pd.DataFrame({n: {k: v for k, v in r.items() if k != "years"} for n, r in out["main"].items()}).T.sort_values("win", ascending=False).to_csv(OUTD / "main.csv", index_label="strategy")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60, "display.max_rows", 200)
    print(pd.read_csv(OUTD / "main.csv").to_string()); [print(n, r["years"]) for n, r in out["main"].items()]
    c = ["family", "setting", "trades", "win", "breakeven_win", "avg_win", "avg_loss", "avg", "net", "pf", "worst_drop", "p"]
    print(out["hold_10k"], out["trend_portfolio_10k"], out["etf_data_to"], "| settings", len(out["rest"]), "enough trades", len(df)); print(df.sort_values("win", ascending=False)[c].head(30).to_string())
    for lo, hi in ((0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)):
        q = df[(df.win >= lo) & (df.win < hi)]; print(f"win {lo:.0%}-{hi:.0%}: {len(q)} settings, {int((q.net > 0).sum())} made money, median PF {q.pf.median():.2f}")
    print("best PF with win >= 55%"); print(df[df.win >= .55].sort_values("pf", ascending=False)[c].head(20).to_string())
    print(df[df.family.str.match(r"^(A7|D|B|A) (exit|closer)")][c].to_string())


if __name__ == "__main__":
    main()
