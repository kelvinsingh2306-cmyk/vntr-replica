"""Round 14, add-on (Dec 27 2026): B with its target cut to half (found in round 15) on the same prop accounts.
The half target was picked on 2021-26, so 2010-18 is its fairest test. Same sizes and same coin-flip check as round14.py.
Run: python src/round14_bhalf.py"""
import json

import numpy as np
import pandas as pd

import round14 as F

PER = {"clean": F.CLEAN["B"], "seen": F.SEEN["B"], "last12": F.LAST}


def half(m):
    t = F.rule_b(m)
    return F.LS.apply_exit(m, {**t, "tgt": t["entry"] + (t["tgt"] - t["entry"]) * .5})


def frame(m, t, like, cost_mult=1.0):
    u = np.nan_to_num(F.unit(m, t, cost_mult))[np.arange(m["nd"]) >= 21]
    return pd.DataFrame(u, like.index, like.columns)


def main():
    m, T, U = F.intraday(); h = half(m); ds = {"B": U["B"], "B half": frame(m, h, U["B"])}; x2 = frame(m, h, U["B"], 2.0); out = {"stats": {}, "accounts": []}
    for n, d in ds.items():
        for q, per in PER.items():
            y = d[per[0]:per[1]]["pnl"]; y = y[y != 0]
            out["stats"][f"{n} {q}"] = {"trades": len(y), "win": round(float((y > 0).mean()), 3), "avg": round(float(y.mean()), 1), "pf": round(float(y[y > 0].sum() / -y[y < 0].sum()), 2), "p": round(F.Z.boot_p(y.to_numpy())[0], 4)}
    for a in F.FIRMS:
        if a["kind"] == "stock":
            continue
        seen = set()
        for sh in (.30, .15):
            z = F.micros(a, sh)
            if z in seen:
                continue
            seen.add(z)
            for n, d in ds.items():
                r = {"account": a["name"], "strategy": n, "share": sh, "size": z}
                for q, per in PER.items():
                    u = F.cut(d, per); r[q] = F.play(u, a, z); r[q + "_coin"] = F.play(u, a, z, True)
                if n == "B half":
                    r["clean_double_cost"] = F.play(F.cut(x2, PER["clean"]), a, z)
                out["accounts"].append(r)
    json.dump(out, open(F.OUTD / "bhalf.json", "w"), indent=1)
    for k, v in out["stats"].items():
        print(k, v)
    for n in ds:
        for sh in (.30, .15):
            R = [r for r in out["accounts"] if r["strategy"] == n and r["share"] == sh and "Apex" not in r["account"]]
            print(n, sh, len(R), "medians", {q: (round(float(np.median([r[q]["pass"] for r in R])), 3), round(float(np.median([r[q]["value"] for r in R])))) for q in ("clean", "clean_coin", "seen", "seen_coin", "last12")},
                  "beats coin by >2 se:", sum(r["clean"]["value"] - r["clean_coin"]["value"] > 2 * (r["clean"]["se"] ** 2 + r["clean_coin"]["se"] ** 2) ** .5 for r in R), "clean value>0:", sum(r["clean"]["value"] > 0 for r in R))
    for r in out["accounts"]:
        if r["strategy"] == "B half":
            print(r["account"][:36].ljust(37), str(r["size"]).rjust(5), *[f"{q} {r[q]['pass']:.0%} ${r[q]['value']} |" for q in ("clean", "clean_coin", "clean_double_cost", "seen", "last12")], r["clean"]["days"], r["clean"]["first_pay_days"])


if __name__ == "__main__":
    main()
