"""Round 9 follow-up: the one idea that passed 2019-22 (overnight gap agrees with the trade) used as a
size tilt instead of a filter (keep every trade, more size when the gap agrees). Judged in R on 2019-22
(return / max drawdown, normalised to the same average size), then Lucid Flex 50K on 2023-26."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round7 as R, round8 as R8m, round9 as R9
P = R.P

def r_series(m, t, w):
    on = t["side"] != 0
    r = np.where(on, (t["pts"] * m["mult"] - m["cost"]) / (t["risk"] * m["mult"]), 0.0)
    return r * w

def rdd(x):
    eq = np.cumsum(x); return float((np.maximum.accumulate(eq) - eq).max())

def plan_mix(m, t, qa, qb, agree, kind="Flex", size=50, start=None, end=None):
    z = P.SIZES[size]; M = z["M"]; dll = z["DLL"]; mm = R.as_m(m, t)
    cap = 0.30 * M
    pa = P.daily(mm, qa, cap * qa / 2, dll); pb = P.daily(mm, qb, cap * qb / 2, dll)  # $300 per micro either way
    pnl, worst, best = (np.where(agree, a, b) for a, b in zip(pa[:3], pb[:3]))
    idx = m["idx"]
    starts = [i for i, tt in enumerate(idx) if tt >= start and (end is None or tt <= end) and i + 60 < len(idx)]
    res = []
    for s in starts:
        r, j = P.sim_eval(pnl, worst, s, z["T"], M, 0.40)
        res.append((1, P.sim_funded(kind, size, pnl, worst, best, j + 1, M)[0]) if r == "pass" else (0, 0.0))
    pr = np.mean([x[0] for x in res]); paid = [x[1] for x in res if x[0]]
    return {"pass": round(float(pr), 3), "ev": round(float(pr * (np.mean(paid) if paid else 0) - P.FEES[kind][size]))}

m = R.load("MNQ"); M = R.masks(m); f = R9.day_features(m)
start12 = m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
B_rel, _ = R8m.bases(m, True); B_usd, _ = R8m.bases(m, False)
out = []
for b in ("A", "A7"):
    for tilt, (wa, wb) in {"flat (2 and 2)": (2, 2), "tilt 2 agree / 1 against": (2, 1), "tilt 3 agree / 1 against": (3, 1)}.items():
        row = {"base": b, "sizing": tilt}
        for per, t in (("disc", B_rel[b]), ("test", B_usd[b])):
            agree = np.sign(f["gap"]) == t["side"]
            w = np.where(agree, wa, wb).astype(float)
            on = t["side"] != 0
            w = w / w[on & M[per]].mean()  # same average size as flat
            x = r_series(m, t, w)[M[per]]
            row[f"{per}_R"] = round(float(x.sum()), 1); row[f"{per}_maxdd_R"] = round(rdd(x), 1)
            row[f"{per}_ret_dd"] = round(row[f"{per}_R"] / row[f"{per}_maxdd_R"], 2)
        agree_u = np.sign(f["gap"]) == B_usd[b]["side"]
        for per, st in (("test", R.T0), ("last12", start12)):
            r = plan_mix(m, B_usd[b], wa, wb, agree_u, start=st)
            row[f"{per}_flex50_pass"] = r["pass"]; row[f"{per}_flex50_ev"] = r["ev"]
        print(row, flush=True); out.append(row)
json.dump(out, open(R9.OUTD / "tilt.json", "w"), indent=1)
pd.DataFrame(out).to_csv(R9.OUTD / "tilt.csv", index=False)
