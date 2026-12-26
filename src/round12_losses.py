"""Round 12c: where A7's and A's losses come from, and ideas to cut them.

Protocol (fixed before running): every idea is judged on 2019-2026 first. It goes on to the 2010-2018 exam only if on
2019-2026 it lifts average R AND Sharpe over the plain rule and keeps at least half the trades. The exam then asks for
the same two improvements, plus average R above 0 with p < 0.05 / (number of ideas sent). Costs: today's share of range.
Ideas: exits not tried before (failed-breakout exit, time stops, trailing, part profit), the watch-list filters from rounds 5-10,
a volatility floor, and longs/shorts only. Nothing here changes signal2.py or the A/A7 paper rules."""
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12 as Z  # noqa: E402
import round8 as R8  # noqa: E402


@numba.njit(cache=True)
def walk(O, H, L, C, ent, side, entry, stop, tgt, hi, lo, fail, tmin, tneed, trail_at, trail_r, part_at, be_after):
    """fail: 1 = out on a 5-min close back inside the range, 2 = back past its middle. tmin/tneed: after tmin minutes
    leave if open profit < tneed R. trail_at/trail_r: once trail_at R up, stop follows trail_r R behind the best price.
    part_at: half off at that many R; be_after: then the rest has its stop at entry. All stop moves act from the next minute."""
    nd = len(ent); out = np.zeros(nd); mfe = np.zeros(nd); mae = np.zeros(nd); mins = np.zeros(nd)
    for d in range(nd):
        s = side[d]
        if s == 0:
            continue
        e = entry[d]; st = stop[d]; tg = tgt[d]; risk = abs(e - st); left = 1.0; got = 0.0; best = 0.0; done = False
        for i in range(ent[d] + 1, 420):
            if (s > 0 and L[d, i] <= st) or (s < 0 and H[d, i] >= st):
                px = min(st, O[d, i]) if s > 0 else max(st, O[d, i])
                got += left * (px - e) * s; mae[d] = max(mae[d], (e - px) * s); mins[d] = i - ent[d]; done = True; break
            fav = (H[d, i] - e) if s > 0 else (e - L[d, i]); mae[d] = max(mae[d], (e - L[d, i]) if s > 0 else (H[d, i] - e))
            if part_at > 0 and left == 1.0 and fav >= part_at * risk:
                got += 0.5 * part_at * risk; left = 0.5
                if be_after:
                    st = e
            if (s > 0 and H[d, i] >= tg) or (s < 0 and L[d, i] <= tg):
                px = max(tg, O[d, i]) if s > 0 else min(tg, O[d, i])
                got += left * (px - e) * s; best = max(best, (px - e) * s); mins[d] = i - ent[d]; done = True; break
            best = max(best, fav)
            if trail_at > 0 and best >= trail_at * risk:
                ns = e + s * (best - trail_r * risk)
                st = max(st, ns) if s > 0 else min(st, ns)
            c = C[d, i]; out_now = False
            if fail > 0 and (i + 1) % 5 == 0:
                edge = (hi[d] if s > 0 else lo[d]) if fail == 1 else (hi[d] + lo[d]) / 2
                out_now = (c - edge) * s < 0
            if tmin > 0 and i - ent[d] == tmin and (c - e) * s < tneed * risk:
                out_now = True
            if out_now:
                got += left * (c - e) * s; mins[d] = i - ent[d]; done = True; break
        if not done:
            got += left * (C[d, 419] - e) * s; mins[d] = 419 - ent[d]
        out[d] = got; mfe[d] = best / risk; mae[d] = mae[d] / risk
    return out, mfe, mae, mins


EXITS = {"plain rule": {}, "out when a 5-min bar closes back inside the range": dict(fail=1), "out when a 5-min bar closes past the middle of the range": dict(fail=2),
         "out after 30 min if not in profit": dict(tmin=30), "out after 60 min if not in profit": dict(tmin=60), "out after 120 min if not in profit": dict(tmin=120),
         "after +1R, trail the stop 1R behind": dict(trail_at=1.0, trail_r=1.0), "after +1R, trail the stop 0.5R behind": dict(trail_at=1.0, trail_r=0.5),
         "take half at +1R, hold the rest": dict(part_at=1.0), "take half at +1R, rest at breakeven": dict(part_at=1.0, be_after=True),
         "take half at +0.5R, hold the rest": dict(part_at=0.5)}


def apply_exit(m, t, **k):
    D = m["D"]; H, L = D["H"], D["L"]; p = dict(fail=0, tmin=0, tneed=0.0, trail_at=0.0, trail_r=0.0, part_at=0.0, be_after=False); p.update(k)
    pts, mfe, mae, mins = walk(D["O"], H, L, D["C"], t["ent"], t["side"], t["entry"], t["stop"], t["tgt"], H[:, 30:45].max(1), L[:, 30:45].min(1), **p)
    return {**t, "pts": pts, "mfe": mfe * t["risk"], "mae": mae * t["risk"], "mfe_r": mfe, "mae_r": mae, "mins": mins}


def filters(m, t):
    D = m["D"]; s = t["side"]; nd = m["nd"]; H, L, C, O = D["H"], D["L"], D["C"], D["O"]
    gap = O[:, 30] - D["prev_close"]; lq = R8.liquidity_masks(m, t)
    c5 = C.reshape(nd, 84, 5)[:, :, -1]; h5 = H.reshape(nd, 84, 5).max(2); l5 = L.reshape(nd, 84, 5).min(2)
    fvg = np.zeros(nd, bool); rsi = np.full(nd, 50.0)
    for d in np.nonzero(s)[0]:
        b = t["brk"][d] // 5
        for j in range(8, b + 1):       # three 5-min bars from 9:30 up to the breakout bar
            fvg[d] |= (l5[d, j] > h5[d, j - 2]) if s[d] > 0 else (h5[d, j] < l5[d, j - 2])
        x = pd.Series(np.r_[c5[d - 1], c5[d, :b + 1]] if d else c5[d, :b + 1]).diff()
        u = x.clip(lower=0).ewm(alpha=1 / 14).mean().iloc[-1]; v = (-x.clip(upper=0)).ewm(alpha=1 / 14).mean().iloc[-1]
        rsi[d] = 100 * u / max(u + v, 1e-9)
    volp = m["atr"] / D["prev_close"]
    with np.errstate(invalid="ignore"):
        return {"overnight gap agrees with the trade": gap * s > 0, "fair value gap our way since 9:30": fvg, "RSI (5-min) on our side of 50": (rsi - 50) * s > 0,
                "no sweep of the other side first": lq["no sweep of the other side first"], "already beyond the overnight high/low": lq["breakout already beyond the overnight high/low (watch list)"],
                "VIX 15 or higher": D["vix"] >= 15, "daily range at least 1% of price": volp >= 0.01, "daily range at least 1.25% of price": volp >= 0.0125,
                "longs only": s > 0, "shorts only": s < 0}


def diagnose(m, t, msk):
    r, on = Z.in_r(m, t); k = on & msk; x = r[k]; D = m["D"]; idx = m["idx"]
    df = pd.DataFrame({"r": x, "side": np.where(t["side"][k] > 0, "long", "short"), "mfe": t["mfe_r"][k], "mins": t["mins"][k], "ent": t["ent"][k],
                       "dow": idx[k].day_name(), "vix": pd.cut(D["vix"][k], [0, 15, 20, 30, 99]).astype(str), "vol": pd.cut((m["atr"] / D["prev_close"])[k], [0, .01, .0125, .02, 1]).astype(str)})
    df["hour"] = np.where(df.ent < 60, "9:50-10:00", np.where(df.ent < 90, "10:00-10:30", "10:30-11:00"))
    g = lambda c: {a: [int(len(b)), round(float((b.r > 0).mean()), 2), round(float(b.r.mean()), 2), round(float(b.r.sum()), 1)] for a, b in df.groupby(c)}
    los = df[df.r < 0]; w = df[df.r > 0]; s = np.sort(x)[::-1]
    return {"by": {c: g(c) for c in ("side", "dow", "hour", "vix", "vol")}, "losers": len(los), "full_stop_losses": round(float((los.r <= -0.95).mean()), 2),
            "losers_never_up_0.25R": round(float((los.mfe < .25).mean()), 2), "losers_up_0.5R_first": round(float((los.mfe >= .5).mean()), 2), "losers_up_1R_first": round(float((los.mfe >= 1).mean()), 2),
            "loss_minutes_median": float(los.mins.median()), "win_minutes_median": float(w.mins.median()), "avg_win": round(float(w.r.mean()), 2), "avg_loss": round(float(los.r.mean()), 2),
            "profit_without_best_10": round(float(s[10:].sum()), 1), "profit": round(float(s.sum()), 1), "winners_dip_median_r": round(float(np.median(t["mae_r"][k][x > 0])), 2)}


def main():
    m = Z.market(); T = Z.rules(m); dev = np.asarray(m["idx"] >= "2019-01-01"); old = ~dev; out = {"diagnosis": {}, "ideas": []}
    for n, t0 in T.items():
        t = apply_exit(m, t0); assert abs((t["pts"] - t0["pts"])).max() < 1e-6, "exit engines disagree"
        out["diagnosis"][n] = {"2019-26": diagnose(m, t, dev), "2010-18": diagnose(m, t, old)}
        v = {k: apply_exit(m, t0, **a) for k, a in EXITS.items()}
        v.update({k: {**t0, "side": np.where(f, t0["side"], 0)} for k, f in filters(m, t0).items()})
        base = Z.summary(m, t0, dev)
        for k, tt in v.items():
            s = Z.summary(m, tt, dev); s26 = Z.summary(m, tt, Z.mask(m, "2023-26 (looked at often)"))
            out["ideas"].append({"base": n, "idea": k, "dev": s, "d1922": Z.summary(m, tt, Z.mask(m, "2019-22 (picked on)")), "d2326": s26,
                                 "sent": k != "plain rule" and s["avg_r"] > base["avg_r"] and s["sharpe"] > base["sharpe"] and s["trades"] >= .5 * base["trades"], "_t": tt})
    ns = sum(i["sent"] for i in out["ideas"]); out["sent"] = ns
    for i in out["ideas"]:
        tt = i.pop("_t"); b = Z.summary(m, T[i["base"]], old)
        if i["sent"] or i["idea"] == "plain rule":
            o = Z.summary(m, tt, old); i["old"] = o
            i["passes"] = bool(i["sent"] and o["avg_r"] > b["avg_r"] and o["sharpe"] > b["sharpe"] and o["p"] < .05 / max(ns, 1))
    json.dump(out, open(Z.OUTD / "losses.json", "w"), indent=1)
    print(json.dumps(out["diagnosis"]))
    f = lambda s: f"n{s['trades']:4d} win {s['win']:.2f} R {s['avg_r']:+.3f} Sh {s['sharpe']:+.2f} dip {s['worst_dip_r']:.0f} tot {s['total_r']:.0f}"
    for i in out["ideas"]:
        print(i["base"], i["idea"][:52].ljust(53), "|", f(i["dev"]), "|", "SENT " + f(i["old"]) + f" p{i['old']['p']} pass={i['passes']}" if "old" in i else "-")


if __name__ == "__main__":
    main()
