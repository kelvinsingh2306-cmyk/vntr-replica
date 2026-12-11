"""Round 9: ideas from published research on what makes intraday traders / strategies profitable.

Each idea is a keep-filter on strategy A and A7, built only from what is known at the breakout bar.
Sources (see the round 9 report):
  1. "Stocks in play" (Zarattini, Barbon & Aziz 2024, opening range breakout): the breakout works
     best when the opening is unusually busy. -> opening 15-min volume vs its own 14-day average.
  2. Contraction -> expansion (Crabel 1990): breakouts after a quiet day / narrow opening range.
     -> yesterday an NR4 / NR7 / inside day; opening range small vs the 20-day average range.
  3. Intraday momentum is stronger on volatile days and when option dealers are short gamma
     (Gao, Han, Li & Zhou 2018; Baltussen, Da, Lammers & Martens 2021). No gamma data here, so
     proxies: VIX above its 20-day average, VIX >= 20, yesterday a big down day.
  4. Overnight / opening momentum agreement: the overnight gap points the same way as our trade.
  5. Calendar effects with a known cause: turn of the month (flows, Lakonishok & Smidt 1988) and
     the pre-FOMC drift (Lucca & Moench 2015) -> skip shorts on those days.

Same pre-declared rule as round 8 (decided on 2019-2022 only): a filter is adopted only if on
2019-2022 it raises the profit factor AND the average trade in R, keeps at least half the trades,
and raises the era-scaled Lucid Flex 25K value per eval. Because ~13 ideas x 2 bases are tried, a
filter that passes is then also required to not make 2023-2026 worse (PF and Lucid value).

Run:  python round9.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round7 as R  # noqa: E402
import round8 as R8m  # noqa: E402
from research_v2 import FOMC  # noqa: E402

OUTD = R.RES / "round9"
OUTD.mkdir(exist_ok=True)


def day_features(m):
    D = m["D"]; O, H, L, C, V = D["O"], D["H"], D["L"], D["C"], D["V"]
    idx = m["idx"]; nd = m["nd"]
    disc = idx <= R.DISC_END
    # 1. relative volume of the opening range (9:30-9:44)
    ov = V[:, 30:45].sum(1).astype(float)
    rvol = ov / pd.Series(ov).shift(1).rolling(14).mean().to_numpy()
    # 2. contraction
    rth = H[:, 30:].max(1) - L[:, 30:].min(1)
    s = pd.Series(rth)
    nr4 = (s == s.rolling(4).min()).shift(1).fillna(False).to_numpy()
    nr7 = (s == s.rolling(7).min()).shift(1).fillna(False).to_numpy()
    hi, lo = H[:, 30:].max(1), L[:, 30:].min(1)
    inside = np.r_[False, (hi[1:] < hi[:-1]) & (lo[1:] > lo[:-1])]
    inside = np.r_[False, inside[:-1]]  # yesterday was an inside day
    or_atr = m["rng"] / m["atr"]
    med_or = np.nanmedian(or_atr[disc])  # threshold from 2019-2022 only
    # 3. volatility / gamma proxies (yesterday's VIX close, known before the open)
    vix = D["vix"]
    vix20 = pd.Series(vix).rolling(20).mean().to_numpy()
    close = C[:, -1]
    prev_ret = np.r_[np.nan, np.diff(close)]; prev_ret = np.r_[np.nan, prev_ret[:-1]]  # yesterday's close-to-close
    big_down_yday = prev_ret < -0.5 * m["atr"]
    # 4. gap
    gap = O[:, 30] - D["prev_close"]
    # 5. calendar
    ym = idx.to_period("M")
    pos = pd.Series(np.arange(nd), index=idx).groupby(ym).cumcount().to_numpy()
    last_of_m = np.r_[idx.month[1:] != idx.month[:-1], False]   # next trading day is in a new month
    tom = (pos <= 2) | last_of_m   # last trading day + first 3
    fomc = idx.isin(pd.to_datetime(FOMC))
    return dict(rvol=rvol, nr4=nr4, nr7=nr7, inside=inside, or_atr=or_atr, med_or=med_or, vix=vix, vix20=vix20,
                big_down_yday=big_down_yday, gap=gap, tom=tom, fomc=fomc)


def research_masks(m, t, f):
    s = t["side"]
    nd = m["nd"]
    with np.errstate(invalid="ignore"):
        return {
            "no filter": np.ones(nd, bool),
            "busy open: opening volume above its 14-day average": f["rvol"] > 1.0,
            "very busy open: opening volume 1.5x its 14-day average": f["rvol"] > 1.5,
            "quiet open: opening volume below average (opposite check)": f["rvol"] <= 1.0,
            "yesterday was a narrow day (NR4)": f["nr4"],
            "yesterday was a narrow day (NR7)": f["nr7"],
            "yesterday was an inside day": f["inside"],
            "opening range small vs 20-day range (below 2019-22 median)": f["or_atr"] < f["med_or"],
            "opening range large vs 20-day range (above 2019-22 median)": f["or_atr"] >= f["med_or"],
            "VIX above its 20-day average": f["vix"] > f["vix20"],
            "VIX 20 or higher": f["vix"] >= 20,
            "after a big down day (gamma proxy)": f["big_down_yday"],
            "overnight gap in the trade's direction": np.sign(f["gap"]) == s,
            "overnight gap against the trade (opposite check)": np.sign(f["gap"]) == -s,
            "skip shorts at the turn of the month": ~(f["tom"] & (s < 0)),
            "skip shorts on Fed days (pre-FOMC drift)": ~(f["fomc"] & (s < 0)),
        }


def main():
    m = R.load("MNQ")
    M = R.masks(m)
    start12 = m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    f = day_features(m)
    B_rel, cap_rel = R8m.bases(m, True)
    B_usd, _ = R8m.bases(m, False)
    rows = []
    for bname in ("A", "A7"):
        tr, tu = B_rel[bname], B_usd[bname]
        mr, mu = research_masks(m, tr, f), research_masks(m, tu, f)
        for fname in mr:
            r2 = {**tr, "side": np.where(mr[fname], tr["side"], 0)}
            u2 = {**tu, "side": np.where(mu[fname], tu["side"], 0)}
            row = {"key": f"{bname}|{fname}", "base": bname, "idea": fname, **R8m.score(m, M, r2, cap_rel, u2, start12)}
            rows.append(row)
            print(row["key"], {k: row[k] for k in ("disc_trades", "disc_win_rate", "disc_pf", "disc_avg_r", "disc_flex25_ev",
                                                  "test_trades", "test_win_rate", "test_pf", "test_flex25_pass", "test_flex25_ev", "usd_last12_net")}, flush=True)
    df = pd.DataFrame(rows)
    adopt = []
    for b in ("A", "A7"):
        base = df[(df.base == b) & (df.idea == "no filter")].iloc[0]
        for i, r in df[df.base == b].iterrows():
            if r.idea == "no filter":
                continue
            ok = (r.disc_pf > base.disc_pf) and (r.disc_avg_r > base.disc_avg_r) and (r.disc_trades >= 0.5 * base.disc_trades) and (r.disc_flex25_ev > base.disc_flex25_ev)
            holds = (r.test_pf >= base.test_pf) and (r.test_flex25_ev >= base.test_flex25_ev)
            df.loc[i, "passes_2019_22"] = bool(ok)
            df.loc[i, "holds_2023_26"] = bool(holds)
            if ok and holds:
                adopt.append(r.key)
    df.to_csv(OUTD / "round9.csv", index=False)
    json.dump({"adopted": adopt, "rows": df.astype(object).where(df.notna(), None).to_dict("records")},
              open(OUTD / "round9.json", "w"), indent=1, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("PASSED BOTH:", adopt)
    cols = ["key", "disc_trades", "disc_win_rate", "disc_pf", "disc_avg_r", "disc_flex25_ev",
            "test_trades", "test_win_rate", "test_pf", "test_avg_r", "test_flex25_pass", "test_flex25_ev", "usd_last12_net", "last12_flex25_pass", "passes_2019_22", "holds_2023_26"]
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_colwidth", 62):
        print(df[cols].to_string(index=False))
    return df


if __name__ == "__main__":
    main()
