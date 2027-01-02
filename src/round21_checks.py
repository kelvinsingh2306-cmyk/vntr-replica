"""Round 21b: is the drawn setup bad because of the signal, the costs or my fill rules?
  Random : the same rule with its sell signals moved to other days at the same minute (200 shuffles).
  Kind   : target fills on a touch and wins when a bar hits both stop and target (the most generous reading of a minute bar).
  Years, ES costs (0.34 point), and the same rule on NQ (2010-26) with the stop scaled by price."""
import json, sys
import numpy as np, pandas as pd, numba
import round21 as M


@numba.njit(cache=True)
def kind(o, h, l, c, d, r):
    """Net-of-nothing points for the same entries with the generous fill order."""
    out = np.zeros(len(r))
    for q in range(len(r)):
        k = int(r[q, 1]); s = r[q, 3]; e = r[q, 4]; S = e - s * r[q, 5]; T = e + s * r[q, 5] * 3.5; j = k
        while True:
            if ((h[j] if s > 0 else l[j]) - T) * s >= 0: out[q] = (T - e) * s; break
            if ((l[j] if s > 0 else h[j]) - S) * s <= 0: out[q] = ((S if j == k or (o[j] - S) * s > 0 else o[j]) - e) * s; break
            if j + 1 >= len(c) or d[j + 1] != d[j]: out[q] = (c[j] - e) * s; break
            j += 1
    return out


def main():
    x = M.load(); Z = M.setup(x); r = M.go(Z, *M.DRAWN); out = {}; f, L, a = Z["st"]["matched"]; m = x.m.to_numpy(); d = x.d.to_numpy(); rng = np.random.default_rng(5); R = []
    A = np.zeros((d.max() + 1, 390)); A[d, m - 570] = f; n = len(A)
    for _ in range(200): Z["st"]["r"] = (A[rng.permutation(n)][d, m - 570], L, a); q = M.go(Z, "r", *M.DRAWN[1:]); R.append((q[:, 6].mean() + M.COST, (q[:, 9] == 2).mean()))
    R = np.array(R); g = r[:, 6].mean() + M.COST; out["random"] = dict(signal_gross=g, random_gross=R[:, 0].mean(), lo=np.quantile(R[:, 0], .05), hi=np.quantile(R[:, 0], .95), beaten=(R[:, 0] < g).mean(), signal_target=(r[:, 9] == 2).mean(), random_target=R[:, 1].mean())
    k = kind(*Z["a"][:5], r); out["kind fills"] = dict(gross=k.mean(), net_mes=k.mean() - .5, net_es=k.mean() - .34, win=(k > 0).mean(), t_gross=k.mean() / k.std() * len(k) ** .5)
    y = x.index.year.to_numpy()[r[:, 0].astype(int)]; out["years net $ per MES"] = (pd.Series(r[:, 6] * 5).groupby(y).sum().round()).to_dict(); out["trades a day"] = len(r) / n; cu = np.cumsum(r[:, 6] * 5); out["median stop pts"] = float(np.median(r[:, 5]))
    N = pd.concat([pd.read_parquet(M.DATA / "NQ_1m_2010_18.parquet"), pd.read_parquet(M.DATA / "NQ_1m_full.parquet")]); N = N[~N.index.duplicated()].sort_index(); N.columns = [c.lower() for c in N.columns]; N.index = N.index.tz_convert("America/New_York"); t = N.index.hour * 60 + N.index.minute; N = N[(t >= 570) & (t < 960)].copy(); N["m"] = N.index.hour * 60 + N.index.minute; N["d"] = pd.factorize(N.index.normalize())[0]; Y = M.setup(N)
    for nm, gr in (("drawn", M.DRAWN), ("both sides, no level", ("matched", 0, 0, 0, 3.5, "none", 600))): q = M.go(Y, *gr, cost=1.25); out["NQ " + nm] = M.st(q, 1.25)
    print(json.dumps(out, indent=1, default=float)); json.dump(out, open(M.OUT / "checks.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
