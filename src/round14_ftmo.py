"""Round 14, add-on (Dec 27 2026): D, B with the half target and the dips at FTMO with the charges on FTMO's own symbols page
(https://ftmo.com/en/symbols/, read Dec 26 2026 at 10:18 PM Eastern, market closed, so the spreads are the last quotes shown).
US100.cash 27,964.08 / 27,965.53, long swap -710.21 points; US500.cash 7,426.30 / 7,426.90, long swap -188.06 points; index commission 0.
FTMO does not print the size of a swap point. 0.01 is taken (prices have 2 decimals): both indices then give about 9.25% a year; 1.0 would be 2.5% a night.
Run: python src/round14_ftmo.py"""
import json

import numpy as np

import round14 as F
import round14_bhalf as BH

Q = {"QQQ": dict(mid=27964.805, spread=1.45, swap=7.1021), "SPY": dict(mid=7426.60, spread=.60, swap=1.8806)}
RF = .0433                                            # 13-week T-bill, Dec 24 2026
ASSUMED_MARKUP, FUT_COST = .025, 1.25


def main():
    out = {"quotes": Q, "financing_per_year": {k: round(q["swap"] / q["mid"] * 365, 4) for k, q in Q.items()}, "day": [], "dips": []}; print(out["financing_per_year"])
    accts = [a for a in F.FIRMS if a["name"].startswith("FTMO")]; k = Q["QQQ"]["spread"] / FUT_COST
    m, _, U0 = F.intraday(); U1 = F.intraday(k)[2]; h = BH.half(m); sets = {"D": (U0["D"], U1["D"], F.CLEAN["D"]), "B half": (BH.frame(m, h, U0["B"]), BH.frame(m, h, U0["B"], k), F.CLEAN["B"])}
    for a in accts:
        for sh in (.15, .30):
            z = F.micros(a, sh)
            for n, (o, r, per) in sets.items():
                out["day"].append({"account": a["name"], "strategy": n, "size": z, "assumed": F.play(F.cut(o, per), a, z), "real": F.play(F.cut(r, per), a, z), "real_coin": F.play(F.cut(r, per), a, z, True)})
    sw = F.swing()[0]
    for c, q in Q.items():
        o = sw[f"dips {c}", "cfd"]; s = sw[f"dips {c}", "stock"]; held = sw[f"dips {c}", "futures"]
        nf = (s["pnl"] - o["pnl"]); rf = (s["pnl"] - held["pnl"])                     # T-bill + 2.5% and T-bill, as charged on held nights
        extra = (nf - rf) * ((out["financing_per_year"][c] - RF) / ASSUMED_MARKUP - 1)   # raise the markup from 2.5% to FTMO's
        r = o.copy(); r["pnl"] -= extra; r["worst"] = np.minimum(r["worst"] - extra, 0); per = F.CLEAN[f"dips {c}"]
        for a in accts:
            if a["overnight"] != "yes":
                continue
            for x in (1, 2):
                amt = x * a["size"] * 1000
                out["dips"].append({"account": a["name"], "strategy": f"dips {c}", "size": f"{x}x", "assumed": F.play(F.cut(o, per), a, amt), "real": F.play(F.cut(r, per), a, amt), "real_coin": F.play(F.cut(r, per), a, amt, True)})
    json.dump(out, open(F.OUTD / "ftmo.json", "w"), indent=1)
    for r in out["day"] + out["dips"]:
        print(r["account"].ljust(26), r["strategy"].ljust(9), str(r["size"]).rjust(5), *[f"{q} {r[q]['pass']:.1%} ${r[q]['value']} |" for q in ("assumed", "real", "real_coin")])


if __name__ == "__main__":
    main()
