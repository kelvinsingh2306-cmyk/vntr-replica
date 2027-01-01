"""Round 18b: the month-end bond trade in dollars on one 10-year note future (ZN), day by day, by year, flat-by-16:45 version, and against random days. Exploratory where marked."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, round18 as R
USD, COST = 1000., 19.6
def days(s, flat):
    """Dollar move of each 16:00-to-16:00 day, or only the 18:00-to-16:00 part, one contract, rolls removed."""
    d = pd.read_parquet(R.H / f"{s}.parquet"); d = d[~d.index.duplicated()].sort_index(); t = d.index.tz_convert("America/New_York"); pc = d.close.shift(); same = d.instrument_id == d.instrument_id.shift(); mv = pd.Series(np.where(same, d.close - pc, d.close - d.open), d.index).fillna(0)
    if flat: mv = pd.Series(np.where(t.hour == 18, d.close - d.open, mv), d.index); keep = (t.hour < 16) | (t.hour >= 18); mv, t = mv[keep], t[keep]
    day = (t + pd.Timedelta(hours=8 if not flat else 6)).tz_localize(None).normalize(); x = mv.groupby(day).sum(); return x[x.index.dayofweek < 5][:"2026-11-30"] * USD
def desc(x):
    c = x.cumsum(); return dict(n=len(x), win=round((x > 0).mean() * 100), avg=round(x.mean()), net=round(x.sum()), pf=round(x[x > 0].sum() / -x[x < 0].sum(), 2), t=round(x.mean() / x.std() * len(x) ** .5, 2), worst=round(x.min()), drop=round((c - np.maximum(c.cummax(), 0)).min()))
if __name__ == "__main__":
    for s in ("ZN", "ZB"):
        a = days(s, False); L = R.left(a.index); g = [a.index.year, a.index.month]; tr = a[L < 3].groupby([a.index[L < 3].year, a.index[L < 3].month]).sum() - COST * (1 if s == "ZN" else 1.8); tr = tr[1:] if s else tr
        y = tr.index.get_level_values(0); print(s, "3-day hold"); [print("  ", n, desc(tr[(y >= lo) & (y <= hi)])) for n, lo, hi in (("2010-18", 2010, 2018), ("2019-26", 2019, 2026), ("2021-26", 2021, 2026))]; print("   by year", tr.groupby(y).sum().round().to_dict())
        tr.index = [pd.Period(year=i, month=j, freq="M") for i, j in tr.index]; tr.to_csv(R.OUT / f"monthend_{s}.csv"); l18 = tr["2025-07":]; print("   last 17 months", desc(l18))
        f = days(s, True); L2 = R.left(f.index); q = f[L2 < 3] - COST * (1 if s == "ZN" else 1.8); print("   sold by 16:00 each day, each day a trade", desc(q["2019":]))
        e = a["2019":]; l = R.left(e.index); print("   avg $ by trading days left (0 = last), before costs", {int(k): round(e[l == k].mean()) for k in range(10)}, "others", round(e[l > 9].mean()))
        b = a["2010":]; l = R.left(b.index); ot = b[l >= 3]; on = b[l < 3]; print("   2010-26 per day on/off", round(on.mean(), 1), round(ot.mean(), 1), "t of gap", round((on.mean() - ot.mean()) / np.sqrt(on.var() / len(on) + ot.var() / len(ot)), 2))
        rng = np.random.default_rng(1); E = e.to_numpy(); m = [np.flatnonzero((e.index.year == yy) & (e.index.month == mm)) for yy, mm in sorted(set(zip(e.index.year, e.index.month)))]; real = sum(E[k[-3:]].sum() for k in m); sim = [sum(E[k[(j := rng.integers(0, len(k) - 2)):j + 3]].sum() for k in m) for _ in range(5000)]; print("   random 3-day window in the same month beats it", round(np.mean(np.array(sim) >= real), 4))
    P = R.prices(); r = (P["IEF"].pct_change() - (P["^IRX"].ffill() / 25200).shift(1)).dropna(); l = R.left(r.index); z = r[l < 3]; print("IEF before costs, last 3 days, bp/day:", {k: round(z[a:b].mean() * 1e4, 1) for k, a, b in (("2002-18", "2002", "2018"), ("2019-26", "2019", "2026"))}, "other days", {k: round(r[l >= 3][a:b].mean() * 1e4, 1) for k, a, b in (("2002-18", "2002", "2018"), ("2019-26", "2019", "2026"))})
    print("PUT worst days", P["^PUT"].pct_change().nsmallest(4).to_dict(), P["^PUT"].pct_change().nlargest(3).to_dict()); v = P["^VIX"] / P["^VIX3M"]; print(v["2018-01-31":"2018-02-07"].round(3).to_dict()); print(P["VIXY"].pct_change()["2018-02-01":"2018-02-07"].round(3).to_dict())
