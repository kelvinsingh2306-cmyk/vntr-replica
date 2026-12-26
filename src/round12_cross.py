"""Round 12e: the one version that held in both eras. "D" was picked as the best Sharpe of the 10,080 neighbours of A on
2010-2018 only, then read once on 2019-2026: 45-min range (9:30-10:15), first 5-min close outside it by 11:00, stop half
the range (at most 0.39 daily ranges), target 2x the stop, out 16:00, 9:30-10:15 move agrees, day before was not wild. No trend rule."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12 as Z  # noqa: E402
import round12_prop as Q  # noqa: E402
import round12_video as VD  # noqa: E402


def trade_d(m, rlen=45, stop=0.5, tr=2.0):
    """D as single trades, written separately from Z.family so the two can be checked against each other."""
    D = m["D"]; O, H, L, C = D["O"], D["H"], D["L"], D["C"]; nd = m["nd"]; e0 = 30 + rlen; cap = Z.R.cap_points(m, True)
    t = dict(side=np.zeros(nd, int), pts=np.zeros(nd), mae=np.zeros(nd), risk=np.ones(nd), ent=np.zeros(nd, int))
    for d in range(nd):
        hi, lo = H[d, 30:e0].max(), L[d, 30:e0].min(); s = 0
        for i in range(e0 + 4, 121, 5):
            s = 1 if C[d, i] > hi else -1 if C[d, i] < lo else 0
            if s:
                break
        if not s or m["wild"][d] or s * (C[d, e0 - 1] - O[d, 30]) <= 0 or hi <= lo:
            continue
        raw = stop * (hi - lo); risk = min(raw, cap[d])
        if risk < 1:
            continue
        e = C[d, i]; st, tg = e - s * risk, e + s * tr * raw; px = C[d, 419]; mae = 0.0
        for j in range(i + 1, 420):
            bad, good = (L[d, j], H[d, j]) if s > 0 else (H[d, j], L[d, j]); mae = max(mae, (e - bad) * s)
            if (bad - st) * s <= 0:
                px = min(st * s, O[d, j] * s) * s; break
            if (good - tg) * s >= 0:
                px = max(tg * s, O[d, j] * s) * s; break
        t["side"][d] = s; t["pts"][d] = (px - e) * s; t["risk"][d] = risk; t["mae"][d] = mae; t["ent"][d] = i
    return t


def main():
    m = Z.market(); idx = m["idx"]; e1 = np.asarray(idx < "2019-01-01"); e2 = ~e1; out = {}
    M1, M2 = Z.family_matrix(m, e1), Z.family_matrix(m, e2); s1, s2 = VD.sharpe(M1), VD.sharpe(M2); k = int(s1.argmax()); t = trade_d(m)
    r, on = Z.in_r(m, t)
    out["pick"] = Z.fam_label(k); out["engines_agree"] = [round(float(M1[:, k].sum() + M2[:, k].sum()), 1), round(float(r.sum()), 1)]
    out["era2_context"] = {"pick": float(s2[k]), "rank": int((s2 > s2[k]).sum() + 1), "median_version": float(np.median(s2)), "mean_of_era1_top100": float(s2[np.argsort(-s1)[:100]].mean()), "A": float(s2[Z.fam_index(0)]), "A7": float(s2[Z.fam_index(1)])}
    MM = np.concatenate([M1, M2]); sr = VD.sharpe(MM); h, p = Z.dsr(r, float(sr.std()), Z.TRIALS + MM.shape[1]); rc, _ = VD.reality_check(MM, k, studentized=True)
    out["all_years"] = {"sharpe": float(sr[k]), "luck_sharpe": h, "dsr_prob": p, "reality_p": rc["p"], "rank": int((sr > sr[k]).sum() + 1)}
    out["periods"] = {q: {c: Z.summary(m, t, Z.mask(m, q), c) for c in ("today", "flat")} for q in Z.PER}
    out["2019-26"] = Z.summary(m, t, e2); y = idx.year
    out["years"] = {int(a): [int(on[y == a].sum()), round(float(r[y == a].sum()), 1)] for a in np.unique(y)}
    out["sides_2019_26"] = {n: Z.summary(m, {**t, "side": np.where(t["side"] == s, s, 0)}, e2) for n, s in (("long", 1), ("short", -1))}
    out["neighbours_sharpe_2010_18__2019_26"] = {}
    for a, b, c in [(30, .5, 2.), (60, .5, 2.), (45, .75, 2.), (45, 1., 2.), (45, .5, 1.5), (45, .5, 3.), (45, .5, 1.)]:
        x, _ = Z.in_r(m, trade_d(m, a, b, c)); out["neighbours_sharpe_2010_18__2019_26"][f"{a}m stop {b} target {c}"] = [round(float(VD.sharpe(x[e][:, None])[0]), 2) for e in (e1, e2)]
    A7 = Z.rules(m)["A7"]; ra, oa = Z.in_r(m, A7); out["corr_with_A7"] = float(np.corrcoef(r[e2], ra[e2])[0, 1]); out["both_trade_days"] = int((on & oa & e2).sum())
    out["prop"] = {}
    for size in (25, 50):
        pnl, w = Q.usd(m, t, size // 25)
        for q, (a, z) in Z.PER.items():
            ok = np.flatnonzero((idx >= a) & (idx <= z)); lim = ok[-1] + 1 if q.startswith("2010") else len(idx)
            out["prop"][f"{size}K {q}"] = Q.run(pnl[:lim], w[:lim], [i for i in ok if i + 60 < lim and i >= 21], size)
    out["median_risk_usd_last12"] = float(np.median(t["risk"][on & Z.mask(m, "last 12 months")]) * 2)
    json.dump(out, open(Z.OUTD / "cross.json", "w"), indent=1)
    for a, b in out.items():
        print(a, b if not isinstance(b, dict) else "")
        if isinstance(b, dict):
            for c, d in b.items():
                print("   ", c, d)


if __name__ == "__main__":
    main()
