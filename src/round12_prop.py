"""Round 12d: (1) paper strategies B and C on the unseen 2010-18 years, (2) what a fresh pick on one era does in the other,
(3) Lucid Flex accounts (fees and rules as in plans.py; 25K = 1 MNQ, 50K = 2 MNQ, stop risk about $300 per MNQ, every era scaled
to today's market size): one account opened each month like the video, every-day starts, and 4,000 redrawn futures in which A7's edge is
kept as seen 2019-26, set to its 2010-26 average, halved, or removed. Redraws use 10-day blocks of real days."""
import json
import sys
from pathlib import Path

import numba
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12 as Z  # noqa: E402
import round12_video as VD  # noqa: E402
import strategies as S  # noqa: E402
P = Z.R.P
RULE = {25: (1250., 1000., 100., 1000., 53.20), 50: (3000., 2000., 150., 2000., 88.90)}   # target, max loss, payout day, payout cap, fee


@numba.njit(cache=True)
def account(pnl, worst, s, T, M, gday, pcap):
    """One Flex eval from day s, then funded. Returns (1 pass / -1 blown / 0 open, days to pass, $ paid)."""
    n = len(pnl); bal = 0.0; peak = 0.0; best = 0.0; j = s; ok = 0
    while j < min(n, s + 250):
        fl = 100.0 if peak >= M + 100 else peak - M
        if bal + worst[j] <= fl or bal + pnl[j] <= fl:
            return -1, j - s + 1, 0.0
        bal += pnl[j]; peak = max(peak, bal); best = max(best, pnl[j])
        if bal >= T and best <= 0.4 * bal:
            ok = 1; break
        j += 1
    if not ok:
        return 0, 0, 0.0
    days = j - s + 1; s2 = j + 1; bal = 0.0; peak = 0.0; paid = 0.0; good = 0; cyc = 0.0; k = 0
    for i in range(s2, min(n, s2 + 250)):
        fl = 100.0 if (peak >= M + 100 or k > 0) else peak - M
        if bal + worst[i] <= fl or bal + pnl[i] <= fl:
            break
        bal += pnl[i]; peak = max(peak, bal); cyc += pnl[i]; good += pnl[i] >= gday
        if good >= 5 and cyc > 0:
            q = min(pcap, .5 * bal)
            if q >= 500:
                paid += .9 * q; bal -= q; k += 1; good = 0; cyc = 0.0
                if k >= 5:
                    break
    return 1, days, paid


def usd(m, t, n):
    """Day P&L and worst open loss on n MNQ with every era scaled to today's size (cap = 150 points = $300)."""
    k = 150.0 / Z.R.cap_points(m, True); on = t["side"] != 0
    pnl = np.where(on, (t["pts"] - m["cost_today"]) * k * 2 * n, 0.0)
    return pnl, np.where(on, np.minimum(-(t["mae"] + m["cost_today"]) * k * 2 * n, np.minimum(pnl, 0)), 0.0)


def run(pnl, worst, starts, size):
    T, M, g, c, fee = RULE[size]; r = np.array([account(pnl, worst, s, T, M, g, c) for s in starts], float)
    return {"n": len(r), "pass": round(float((r[:, 0] == 1).mean()), 3), "blown": round(float((r[:, 0] == -1).mean()), 3), "open": round(float((r[:, 0] == 0).mean()), 3),
            "days_to_pass": float(np.median(r[r[:, 0] == 1, 1])) if (r[:, 0] == 1).any() else None, "got_paid": round(float((r[:, 2] > 0).mean()), 3), "net_per_eval": round(float(r[:, 2].mean() - fee))}


def main():
    m = Z.market(); D = m["D"]; idx = m["idx"]; T = Z.rules(m); out = {}
    # --- B and C, in units of the 20-day average range so eras compare
    b = S.gen_orb(D, 0, 120, 60, 360, 0.5, 1.0, True)
    bp, _, _ = S.exits(D["O"], D["H"], D["L"], D["C"], b["ent_i"], b["side"], b["entry"], b["stop"], b["tgt"], b["exit_i"], b["limit_fill"])
    fed = idx.isin(pd.to_datetime(Z.R.FOMC))      # list starts in 2019; Fed days cannot be skipped before that
    bo = (b["side"] != 0) & (D["vix"] >= 15) & ~fed & ~m["wild"]
    cp, _, cn, _ = S.run_noise(D, 1.5, 30, True); co = (cn > 0) & ~m["wild"]
    out["others"] = {}
    for n, p, on, k in (("B", bp, bo, np.ones(len(bp))), ("C", cp, co, np.maximum(cn, 1))):
        x = np.where(on, (p - m["cost_today"] * k) / m["atr"], 0.0); out["others"][n] = {}
        for q in Z.PER:
            s = Z.mask(m, q); y = x[s & on]; pv, lo, hi = Z.boot_p(y)
            out["others"][n][q] = {"trades": len(y), "win": round(float((y > 0).mean()), 3), "pf": round(float(y[y > 0].sum() / -y[y < 0].sum()), 2), "p": round(pv, 4), "sharpe": round(float(np.nanmean(x[s]) / np.nanstd(x[s]) * 252 ** .5), 2)}
    # --- cross-era picks from the 10,080 neighbours of A
    e1, e2 = np.asarray(idx < "2019-01-01"), np.asarray(idx >= "2019-01-01"); M1, M2 = Z.family_matrix(m, e1), Z.family_matrix(m, e2); s1, s2 = VD.sharpe(M1), VD.sharpe(M2)
    k1, k2 = int(s1.argmax()), int(s2.argmax())
    out["cross"] = {"best_2010_18": [Z.fam_label(k1), float(s1[k1]), float(s2[k1])], "best_2019_26": [Z.fam_label(k2), float(s2[k2]), float(s1[k2])],
                    "top100_of_2019_26_mean_sharpe_in_2010_18": float(s1[np.argsort(-s2)[:100]].mean()), "all_versions_mean_2010_18": float(s1.mean()), "rank_correlation": float(pd.Series(s1).corr(pd.Series(s2), method="spearman"))}
    # --- accounts
    first = pd.Series(np.arange(len(idx)), index=idx).groupby([idx.year, idx.month]).first()
    out["monthly"], out["daily"] = {}, {}
    for n, t in T.items():
        for size in (25, 50):
            pnl, worst = usd(m, t, size // 25)
            for q, (a, z) in Z.PER.items():
                ok = np.flatnonzero((idx >= a) & (idx <= z)); e = ok[-1] + 1
                if q.startswith("2010"):
                    lim = e
                else:
                    lim = len(idx)
                st = [i for i in ok if i + 60 < lim and i >= 21]; mo = [i for i in first if i in set(st)]
                out["daily"][f"{n} {size}K {q}"] = run(pnl[:lim], worst[:lim], st, size); out["monthly"][f"{n} {size}K {q}"] = run(pnl[:lim], worst[:lim], mo, size)
    rng = np.random.default_rng(7); out["redrawn"] = {}
    recent = np.flatnonzero(idx >= "2019-01-01"); starts = rng.integers(0, len(recent) - 10, (4000, 50)); path = recent[(starts[:, :, None] + np.arange(10)).reshape(4000, -1)]
    for n, t in T.items():
        r, on = Z.in_r(m, t); mu = r[on & e2].mean(); mall = r[on].mean()
        for size in (25, 50):
            pnl, worst = usd(m, t, size // 25); rk = np.abs(t["risk"]) * 150 / Z.R.cap_points(m, True) * 2 * (size // 25)
            for name, keep in (("edge as in 2019-26", mu), ("2010-26 average edge", mall), ("half the 2019-26 edge", mu / 2), ("no edge", 0.0)):
                sh = np.where(on, (mu - keep) * rk, 0.0); p2 = pnl - sh; w2 = np.minimum(worst, np.minimum(p2, 0))
                T_, M_, g, c, fee = RULE[size]; a = np.array([account(p2[q], w2[q], 0, T_, M_, g, c) for q in path], float)
                out["redrawn"][f"{n} {size}K {name}"] = {"avg_r": round(float(keep), 3), "pass": round(float((a[:, 0] == 1).mean()), 3), "blown": round(float((a[:, 0] == -1).mean()), 3), "got_paid": round(float((a[:, 2] > 0).mean()), 3), "net_per_eval": round(float(a[:, 2].mean() - fee))}
    json.dump(out, open(Z.OUTD / "prop.json", "w"), indent=1)
    for k, v in out.items():
        print("==", k)
        for a, c in v.items():
            print("  ", a, c)


if __name__ == "__main__":
    main()
