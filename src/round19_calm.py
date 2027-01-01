"""Round 19d, descriptive only, added after 19c: the same chain with the calm shares that 19a chose on 2010-18 (best value per evaluation), next to 19c's bold shares. Nothing new is picked."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import round14 as F, round16 as R, round19_size as S, round19_plan as P
B = S.bets(); A = P.accounts(); z = json.load(open(S.OUT / "plan.json")); bold = {(r["account"], r["mix"]): tuple(r["shares"]) for r in z}; o = []
for nm in ("Tradeify Growth Gauntlet 50K", "Tradeify Growth Gauntlet 100K", "Lucid Flex 50K", "Lucid Flex 100K", "Lucid Flex 150K"):
    a = A[nm]; print(nm, a["ev"], a["fu"], a["cost"])
    for mx, ks in (("D+We", ["We", "D"]), ("D+Wn", ["Wn", "D"])):
        for lab, s in (("calm", (.10, .05, .05)), ("middle", (.20, .10, .05)), ("bold", bold[nm, mx])):
            r = {"account": nm, "mix": mx, "style": lab, "shares": s}
            for l, e in (("full", 1), ("half", .5), ("none", 0), ("noskill", -1)): r[l] = P.run(S.stack(B, ks, R.NEW, e), a, s)
            U = S.stack(B, ks, R.NEW, 1); n = len(U); L = []
            k = float({"Lucid": {50: 20, 100: 30, 150: 40}}.get(a["firm"], S.KMAX)[a["size"]])
            for st in range(0, n - 252, 5):
                c, i = P.chains(U, np.arange(st, n)[None], *F.pack(a), *s, k, 1e9, 2); t = c[0].cumsum(); L.append((t[-1] / ((n - st) / 252), t[252] > 0, t.min(), i[0, 0], i[0, 1], i[0, 2]))
            L = np.array(L, float); r["real"] = dict(med=round(np.median(L[:, 0])), worst=round(L[:, 0].min()), up1=round(L[:, 1].mean(), 2), hole=round(L[:, 2].min()), from2019=[round(x, 1) for x in L[0]]); o.append(r)
            print(" ", mx, lab, s, *(f"| {l}: ${r[l]['per_year']}/y pass {r[l]['pass']:.0%} up3 {r[l]['up']:.0%} up1 {r[l]['up_1y']:.0%} hole {r[l]['deepest_hole']} ev/y {r[l]['evals_year']} pay/y {r[l]['payouts_year']}" for l in ("full", "half", "none", "noskill")), "| real", r["real"], flush=True)
json.dump(o, open(S.OUT / "calm.json", "w"), indent=1, default=float)
