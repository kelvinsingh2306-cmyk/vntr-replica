"""Round 10: popular add-ons to strategy A (Kelvin, Dec 11 2026: "FVGs or different ones"), plus one separate,
research-backed strategy that trades a different time of day.

Part 1, add-ons (keep-filters on A and A7, known at the 5-minute breakout close):
  - Fair value gap (FVG): the breakout bar leaves a 3-candle gap (its low above the high two bars back, for a
    long); or any FVG in the trade's direction formed between 9:30 and the breakout.
  - Displacement: breakout bar bigger than half the opening range (ICT "displacement") / the opposite.
  - Breakout bar closes in the top 30% of its own range (strong close).
  - Price on the right side of session VWAP (from 9:30).
  - Price on the right side of the 20-bar EMA of 5-minute closes; 9 EMA above 21 EMA.
  - RSI(14) on 5-minute closes above 50 for longs / below 50 for shorts; RSI not stretched (<70 / >30).
Part 1b, entry refinement: wait for price to come back into the breakout FVG (limit at its edge), same stop and
  target prices as A (so the trade risks less and makes more R). Filled until 12:00, before the target.
Part 2, separate strategy: last-half-hour momentum (Gao, Han, Li & Zhou 2018; Baltussen et al. 2021): at 3:30 PM
  trade in the direction of the move from yesterday's close, exit at 4:00 PM, stop 0.1 or 0.2 x the 20-day range.

Same discipline: chosen on 2019-2022 only (round 8/9 rule), 2023-2026 reported once.
Run:  python round10.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round7 as R  # noqa: E402
import round8 as R8m  # noqa: E402
import improve_a as I  # noqa: E402

P = R.P
OUTD = R.RES / "round10"
OUTD.mkdir(exist_ok=True)


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rsi(x, n=14):
    d = np.diff(x, prepend=x[0])
    up = pd.Series(np.maximum(d, 0)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.maximum(-d, 0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).fillna(50).to_numpy()


def features5(m):
    """5-minute RTH bars (9:30-16:00) strung together across days for EMA/RSI."""
    D = m["D"]
    o5, h5, l5, c5 = D["o5"], D["h5"], D["l5"], D["c5"]
    nd = m["nd"]
    rth = slice(6, 84)
    flat = c5[:, rth].reshape(-1)
    e20 = ema(flat, 20).reshape(nd, -1); e9 = ema(flat, 9).reshape(nd, -1); e21 = ema(flat, 21).reshape(nd, -1)
    r14 = rsi(flat).reshape(nd, -1)
    return dict(o5=o5, h5=h5, l5=l5, c5=c5, e20=e20, e9=e9, e21=e21, rsi=r14)


def addon_masks(m, t, f):
    D = m["D"]; H, L, C, V = D["H"], D["L"], D["C"], D["V"]
    nd = m["nd"]; s = t["side"]; brk = t["brk"]
    keep = {k: np.zeros(nd, bool) for k in (
        "FVG: breakout bar leaves a fair value gap", "FVG: any gap our way between 9:30 and the breakout",
        "displacement: breakout bar bigger than half the range", "small breakout bar (half the range or less)",
        "breakout bar closes in its top 30%", "price on our side of VWAP", "price on our side of the 20 EMA (5-min)",
        "9 EMA beyond 21 EMA our way (5-min)", "RSI(14) 5-min above 50 (longs) / below 50 (shorts)", "RSI not stretched (<70 longs, >30 shorts)")}
    fvg_edge = np.full(nd, np.nan)
    rng = m["rng"]
    for d in range(nd):
        i0 = brk[d]; sd = s[d]
        if sd == 0 or i0 < 0:
            continue
        k = (i0 + 1) // 5 - 1           # 5-min bar index (bar 6 = 9:30)
        hb, lb, cb = f["h5"][d, k], f["l5"][d, k], f["c5"][d, k]
        # FVG at the breakout bar (it is candle 3)
        if sd > 0 and lb > f["h5"][d, k - 2]:
            keep["FVG: breakout bar leaves a fair value gap"][d] = True; fvg_edge[d] = f["h5"][d, k - 2]
        if sd < 0 and hb < f["l5"][d, k - 2]:
            keep["FVG: breakout bar leaves a fair value gap"][d] = True; fvg_edge[d] = f["l5"][d, k - 2]
        anyg = False
        for j in range(8, k + 1):
            if (sd > 0 and f["l5"][d, j] > f["h5"][d, j - 2]) or (sd < 0 and f["h5"][d, j] < f["l5"][d, j - 2]):
                anyg = True; break
        keep["FVG: any gap our way between 9:30 and the breakout"][d] = anyg
        big = (hb - lb) > 0.5 * rng[d]
        keep["displacement: breakout bar bigger than half the range"][d] = big
        keep["small breakout bar (half the range or less)"][d] = not big
        pos = (cb - lb) / (hb - lb) if hb > lb else 0.5
        keep["breakout bar closes in its top 30%"][d] = pos >= 0.7 if sd > 0 else pos <= 0.3
        tp = (H[d, 30:i0 + 1] + L[d, 30:i0 + 1] + C[d, 30:i0 + 1]) / 3; vv = V[d, 30:i0 + 1].astype(float)
        vwap = (tp * vv).sum() / vv.sum() if vv.sum() > 0 else tp.mean()
        keep["price on our side of VWAP"][d] = (C[d, i0] - vwap) * sd > 0
        kk = k - 6
        keep["price on our side of the 20 EMA (5-min)"][d] = (cb - f["e20"][d, kk]) * sd > 0
        keep["9 EMA beyond 21 EMA our way (5-min)"][d] = (f["e9"][d, kk] - f["e21"][d, kk]) * sd > 0
        r = f["rsi"][d, kk]
        keep["RSI(14) 5-min above 50 (longs) / below 50 (shorts)"][d] = (r - 50) * sd > 0
        keep["RSI not stretched (<70 longs, >30 shorts)"][d] = r < 70 if sd > 0 else r > 30
    return {"no filter": np.ones(nd, bool), **keep}, fvg_edge


def fvg_retest(m, t, edge):
    """Limit order at the breakout FVG's far edge; same stop and target prices as the base trade."""
    D = m["D"]; O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    nd = m["nd"]; tick = m["tick"]
    ent = np.zeros(nd, np.int64); side = np.zeros(nd, np.int64); e = np.zeros(nd); st = t["stop"].copy(); tg = t["tgt"].copy()
    lim = np.zeros(nd, bool)
    for d in range(nd):
        s = t["side"][d]
        if s == 0 or np.isnan(edge[d]):
            continue
        px = edge[d]
        for j in range(t["ent"][d] + 1, 180):  # until 12:00
            if (s > 0 and H[d, j] >= tg[d]) or (s < 0 and L[d, j] <= tg[d]):
                break
            if (s > 0 and L[d, j] <= px - tick) or (s < 0 and H[d, j] >= px + tick):
                ent[d] = j; side[d] = s; e[d] = px; lim[d] = True
                break
    ex = np.full(nd, 419, np.int64)
    pts, mae, xi = I.exits_be(O, H, L, C, ent, side, e, st, tg, ex, lim, 0.0)
    mfe = P._mfe(H, L, ent, side, e, xi)
    return dict(side=side, pts=pts, mae=mae, mfe=mfe, risk=np.abs(e - st), ent=ent, entry=e, stop=st, tgt=tg, brk=t["brk"], xi=xi)


def last_half_hour(m, stop_atr, signal="day"):
    D = m["D"]; O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    nd = m["nd"]; atr = np.nan_to_num(m["atr"], nan=1e9)
    i0 = 389  # 15:29 bar closes at 15:30
    ref = D["prev_close"] if signal == "day" else O[:, 30]
    side = np.sign(C[:, i0] - ref).astype(np.int64)
    side = np.where(np.isnan(ref) | (m["atr"] != m["atr"]), 0, side)
    e = C[:, i0]; risk = stop_atr * atr
    st = e - side * risk; tg = e + side * 1e6
    ent = np.full(nd, i0, np.int64); ex = np.full(nd, 419, np.int64)
    pts, mae, xi = I.exits_be(O, H, L, C, ent, side, e, st, tg, ex, np.zeros(nd, bool), 0.0)
    mfe = P._mfe(H, L, ent, side, e, xi)
    return dict(side=side, pts=pts, mae=mae, mfe=mfe, risk=risk, ent=ent, entry=e, stop=st, tgt=tg, brk=np.full(nd, -1), xi=xi)


def combo_lucid(m, parts, start, size=25):
    """Several trades a day on 1 MNQ each: add daily P&L (worst = sum of worsts, conservative)."""
    z = P.SIZES[size]
    pnl = sum(p[0] for p in parts); worst = sum(p[1] for p in parts); best = sum(p[2] for p in parts)
    idx = m["idx"]
    starts = [i for i, tt in enumerate(idx) if tt >= start and i + 60 < len(idx)]
    res = []
    for s in starts:
        r, j = P.sim_eval(pnl, worst, s, z["T"], z["M"], 0.40)
        res.append((1, P.sim_funded("Flex", size, pnl, worst, best, j + 1, z["M"])[0]) if r == "pass" else (0, 0.0))
    pr = float(np.mean([x[0] for x in res])); paid = [x[1] for x in res if x[0]]
    return {"pass": round(pr, 3), "ev": round(pr * (float(np.mean(paid)) if paid else 0.0) - P.FEES["Flex"][size])}


def main():
    m = R.load("MNQ"); M = R.masks(m)
    start12 = m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    f = features5(m)
    B_rel, cap_rel = R8m.bases(m, True); B_usd, _ = R8m.bases(m, False)
    rows = []
    for bname in ("A", "A7"):
        tr, tu = B_rel[bname], B_usd[bname]
        (mr, er), (mu, eu) = addon_masks(m, tr, f), addon_masks(m, tu, f)
        for fname in mr:
            r2 = {**tr, "side": np.where(mr[fname], tr["side"], 0)}
            u2 = {**tu, "side": np.where(mu[fname], tu["side"], 0)}
            row = {"key": f"{bname}|{fname}", "base": bname, "group": "add-on filter", "idea": fname, **R8m.score(m, M, r2, cap_rel, u2, start12)}
            rows.append(row); print(row["key"], {k: row[k] for k in ("disc_trades", "disc_win_rate", "disc_pf", "test_trades", "test_win_rate", "test_pf", "test_flex25_ev")}, flush=True)
        r2, u2 = fvg_retest(m, tr, er), fvg_retest(m, tu, eu)
        row = {"key": f"{bname}|entry: wait for a retest of the breakout FVG", "base": bname, "group": "entry", "idea": "entry: wait for a retest of the breakout FVG",
               **R8m.score(m, M, r2, cap_rel, u2, start12)}
        rows.append(row); print(row["key"], {k: row[k] for k in ("disc_trades", "disc_win_rate", "disc_pf", "test_trades", "test_win_rate", "test_pf", "test_flex25_ev")}, flush=True)
    df = pd.DataFrame(rows)
    adopt = []
    for b in ("A", "A7"):
        base = df[(df.base == b) & (df.idea == "no filter")].iloc[0]
        for i, r in df[df.base == b].iterrows():
            if r.idea == "no filter":
                continue
            ok = (r.disc_pf > base.disc_pf) and (r.disc_avg_r > base.disc_avg_r) and (r.disc_trades >= 0.5 * base.disc_trades) and (r.disc_flex25_ev > base.disc_flex25_ev)
            holds = (r.test_pf >= base.test_pf) and (r.test_flex25_ev >= base.test_flex25_ev)
            df.loc[i, "passes_2019_22"] = bool(ok); df.loc[i, "holds_2023_26"] = bool(holds)
            if ok and holds:
                adopt.append(r.key)
    # ---- part 2: last half hour, alone and next to A
    lh = []
    a_usd = R.dollars(m, B_usd["A"])
    a_parts = (a_usd["pnl"].to_numpy(), a_usd["worst"].to_numpy(), a_usd["best"].to_numpy())
    for sig in ("day", "session"):
        for k in (0.1, 0.2):
            t = last_half_hour(m, k, sig)
            on = t["side"] != 0
            pnl = np.where(on, t["pts"] * m["mult"] - m["cost"], 0.0)
            worst = np.where(on, np.minimum(-(t["mae"] * m["mult"] + m["cost"]), np.minimum(pnl, 0)), 0.0)
            best = np.where(on, np.maximum(t["mfe"] * m["mult"] - m["cost"], np.maximum(pnl, 0)), 0.0)
            row = {"key": f"last half hour | signal from {'yesterday close' if sig == 'day' else '9:30 open'} | stop {k} x range"}
            for per in ("disc", "test", "last12"):
                msk = M[per] & on; x = pnl[msk]
                gw, gl = x[x > 0].sum(), -x[x < 0].sum()
                row.update({f"{per}_trades": int(msk.sum()), f"{per}_win_rate": round(float((x > 0).mean()), 3), f"{per}_pf": round(float(gw / gl), 3),
                            f"{per}_net": round(float(x.sum())), f"{per}_avg_risk": round(float((t['risk'][msk] * m['mult']).mean()))})
            row["corr_with_A_test"] = round(float(np.corrcoef(pnl[M["test"]], a_parts[0][M["test"]])[0, 1]), 3)
            c = combo_lucid(m, [a_parts, (pnl, worst, best)], R.T0); a_only = combo_lucid(m, [a_parts], R.T0)
            row.update({"A_plus_test_flex25_pass": c["pass"], "A_plus_test_flex25_ev": c["ev"], "A_only_test_flex25_pass": a_only["pass"], "A_only_test_flex25_ev": a_only["ev"]})
            lh.append(row); print(row, flush=True)
    df.to_csv(OUTD / "addons.csv", index=False); pd.DataFrame(lh).to_csv(OUTD / "last_half_hour.csv", index=False)
    json.dump({"adopted": adopt, "addons": df.astype(object).where(df.notna(), None).to_dict("records"), "last_half_hour": lh},
              open(OUTD / "round10.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("ADOPTED:", adopt)
    cols = ["key", "disc_trades", "disc_win_rate", "disc_pf", "disc_avg_r", "disc_flex25_ev", "test_trades", "test_win_rate", "test_pf", "test_avg_r",
            "test_flex25_pass", "test_flex25_ev", "usd_last12_net", "last12_flex25_pass", "passes_2019_22", "holds_2023_26"]
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 62):
        print(df[cols].to_string(index=False))
        print(pd.DataFrame(lh).to_string(index=False))


if __name__ == "__main__":
    main()
