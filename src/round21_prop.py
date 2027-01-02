"""Round 21c: the drawn setup on a Lucid Flex 50K, round 19's calm sizing (10% of the loss room per trade in the evaluation, 5% funded), one account at a time, 3 years, rebuy on failure.
Shown next to D + W. Dollars per MES: $5 a point, $2.50 costs."""
import json
import numpy as np, pandas as pd
import round16 as R, round19_plan as P, round19_size as S, round21 as M


def main():
    x = M.load(); Z = M.setup(x); A = P.accounts()["Lucid Flex 50K"]; B = S.bets(); ix = B["D"].index; out = {}
    days = pd.DatetimeIndex(x.index.tz_localize(None).normalize()); d = x.d.to_numpy()
    def add(tag, g):
        r = M.go(Z, *g); day = days[r[:, 0].astype(int)]; nth = pd.Series(day).groupby(day).cumcount().to_numpy(); c = []
        for j in range(nth.max() + 1):
            q = r[nth == j]; B[f"{tag}{j}"] = pd.DataFrame({"pnl": q[:, 6] * 5, "worst": q[:, 7] * 5, "best": q[:, 8] * 5, "risk": q[:, 5] * 5 + 2.5, "cost": 2.5}, day[nth == j]).reindex(ix).fillna(0); c.append(f"{tag}{j}")
        return c
    dr = add("S", M.DRAWN); al = add("B", ("matched", 0, 0, 0, 3.5, "none", 600))
    for n, ks in (("D+W", ["Wn", "D"]), ("drawn setup", dr), ("every flip, both sides", al), ("D+W+drawn setup", ["Wn", "D"] + dr)):
        for l, per in (("2019-26", R.NEW), ("2023-26", ("2023-01-01", "2026-12-31"))): out[f"{n} {l}"] = o = P.run(S.stack(B, ks, per, 1), A, (.10, .05, .05)); print(n, l, o, flush=True)
    json.dump(out, open(M.OUT / "prop.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
