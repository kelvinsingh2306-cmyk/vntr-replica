"""Round 8: ideas from two TikToks Kelvin sent (Dec 11, 2026).

1. Video ("LIT data farm"): an ICT-style engine that tracks liquidity pools (overnight and prior-day
   highs/lows) getting swept, structure shifts and order blocks. We test the liquidity ideas as
   filters on strategy A / A7, using only what is known at the breakout bar:
     - "sweep first": before breaking out, price ran the stops on the OTHER side (overnight or
       prior-day low for a long, high for a short);
     - "liquidity ahead": the overnight / prior-day high (for a long) is still above our entry, so
       there is a pool for price to run to.
   (Order-block / retest entries were already tested in rounds 5 and 7 as pullback entries.)
2. Screenshot ("24/7 trading bot" prompt): a risk agent that stops trading after 3 losses in a row
   (and at -3% on the day). With one trade a day risking at most $300, the -3% day ($750 on 25K)
   can never trigger, so only the losing-streak pause is tested, in a few versions.

Pre-declared choice (same discipline as before): decided on 2019-2022 only, with the cap scaled to
the market (see round7.py). A filter is adopted only if, on 2019-2022, it raises both the profit
factor and the average trade (in R), keeps at least half the trades, and raises the era-scaled
Lucid Flex 25K value per eval. A streak pause is adopted only if it raises the 2019-2022 Lucid pass
rate and value. 2023-2026 and the last 12 months are then reported once, with the real $300 cap.

Run:  python round8.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round7 as R  # noqa: E402
P = R.P

R8 = R.RES / "round8"
R8.mkdir(exist_ok=True)


def liquidity_masks(m, t):
    """Keep-masks (True = trade allowed). Uses only bars up to and including the breakout bar."""
    D = m["D"]; H, L = D["H"], D["L"]
    nd = m["nd"]; s = t["side"]; brk = t["brk"]
    lo_before = np.full(nd, np.nan); hi_before = np.full(nd, np.nan)
    for d in range(nd):
        if brk[d] >= 30:
            lo_before[d] = L[d, 30:brk[d] + 1].min(); hi_before[d] = H[d, 30:brk[d] + 1].max()
    onh, onl, pdh, pdl = D["on_hi"], D["on_lo"], D["pd_hi"], D["pd_lo"]
    with np.errstate(invalid="ignore"):
        swept_on = np.where(s > 0, lo_before < onl, hi_before > onh)        # other side's overnight level taken first
        swept_pd = np.where(s > 0, lo_before < pdl, hi_before > pdh)        # other side's prior-day level taken first
        ahead_on = np.where(s > 0, t["entry"] < onh, t["entry"] > onl)      # our side's overnight level still untouched
        ahead_pd = np.where(s > 0, t["entry"] < pdh, t["entry"] > pdl)
        tgt_short_of_pd = np.where(s > 0, t["tgt"] <= pdh, t["tgt"] >= pdl)
    sweep_any = swept_on | swept_pd
    return {
        "no filter": np.ones(nd, bool),
        "sweep first: overnight level on the other side taken before the breakout": swept_on,
        "sweep first: prior-day level on the other side taken before the breakout": swept_pd,
        "sweep first: either level": sweep_any,
        "no sweep of the other side first": ~sweep_any,
        "liquidity ahead: overnight high/low on our side still untouched": ahead_on,
        "liquidity ahead: prior-day high/low on our side still untouched": ahead_pd,
        "liquidity ahead: both untouched": ahead_on & ahead_pd,
        "breakout already beyond the overnight high/low (watch list)": ~ahead_on,
        "target stops short of the prior-day high/low (pool as magnet)": tgt_short_of_pd,
    }


def outcomes(m, t):
    on = t["side"] != 0
    return np.where(on, t["pts"] * m["mult"] - m["cost"], 0.0)


def streak_pause(m, t, n_losses, mode, days=0):
    """Shadow-track every signal; after n_losses losing trades in a row, sit out.
    mode 'days': skip the next `days` trading days; 'win': skip until a signal (tracked on paper) wins,
    then resume with the next one; 'week': skip to the next Monday."""
    pnl = outcomes(m, t); on = t["side"] != 0; idx = m["idx"]
    keep = np.ones(m["nd"], bool)
    streak = 0; pause_until = -1; wait_win = False
    for d in range(m["nd"]):
        if not on[d]:
            continue
        paused = d <= pause_until or wait_win
        if paused:  # sitting out: the signal is only tracked on paper
            keep[d] = False
            if wait_win and pnl[d] > 0:
                wait_win = False
            continue
        streak = streak + 1 if pnl[d] < 0 else 0
        if streak >= n_losses:
            streak = 0
            if mode == "days":
                pause_until = d + days
            elif mode == "win":
                wait_win = True
            else:
                nxt = idx[d] + pd.offsets.Week(weekday=0)
                pause_until = int(idx.searchsorted(nxt)) - 1
    return keep


PAUSES = {
    "no pause": None,
    "3 losses in a row: sit out 5 trading days": (3, "days", 5),
    "3 losses in a row: sit out 10 trading days": (3, "days", 10),
    "3 losses in a row: sit out the rest of the week": (3, "week", 0),
    "3 losses in a row: sit out until a paper trade wins": (3, "win", 0),
    "2 losses in a row: sit out until a paper trade wins": (2, "win", 0),
    "4 losses in a row: sit out until a paper trade wins": (4, "win", 0),
}


def bases(m, relative):
    cap = R.cap_points(m, relative)
    a = R.run(m, cap)
    a7, _ = R.rule_from_pick(m, relative)
    return {"A": a, "A7": a7}, cap


def score(m, M, t_rel, cap_rel, t_usd, start12):
    row = {}
    for per, t in (("disc", t_rel), ("test", t_usd), ("last12", t_usd)):
        r = R.rstats(m, t, M[per])
        row.update({f"{per}_{k}": v for k, v in r.items()})
    a = R.lucid_rel(m, t_rel, cap_rel, pd.Timestamp("2019-01-01"), R.DISC_END)
    row.update({"disc_flex25_pass": a["pass"], "disc_flex25_ev": a["ev"]})
    d = R.dollars(m, t_usd)
    for per in ("test", "last12"):
        s = R.dstats(d, M[per])
        row.update({f"usd_{per}_{k}": s[k] for k in ("trades", "win_rate", "pf", "net", "max_dd")})
    lp = P.score_plan(R.as_m(m, t_usd), "Flex", 25, 1, R.T0)
    l12 = P.score_plan(R.as_m(m, t_usd), "Flex", 25, 1, start12)
    row.update({"test_flex25_pass": lp["pass"], "test_flex25_ev": lp["ev"], "last12_flex25_pass": l12["pass"], "last12_flex25_ev": l12["ev"]})
    return row


def main():
    m = R.load("MNQ")
    M = R.masks(m)
    start12 = m["idx"].max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    B_rel, cap_rel = bases(m, True)
    B_usd, _ = bases(m, False)
    rows = []
    for bname in ("A", "A7"):
        tr, tu = B_rel[bname], B_usd[bname]
        lm_r, lm_u = liquidity_masks(m, tr), liquidity_masks(m, tu)
        for fname in lm_r:
            r2 = {**tr, "side": np.where(lm_r[fname], tr["side"], 0)}
            u2 = {**tu, "side": np.where(lm_u[fname], tu["side"], 0)}
            row = {"key": f"{bname}|{fname}", "base": bname, "group": "liquidity (video)", "idea": fname, **score(m, M, r2, cap_rel, u2, start12)}
            rows.append(row)
            print(row["key"], {k: row[k] for k in ("disc_trades", "disc_win_rate", "disc_pf", "disc_avg_r", "disc_flex25_ev", "test_win_rate", "test_pf", "test_flex25_pass", "test_flex25_ev", "usd_last12_net")}, flush=True)
        for pname, spec in PAUSES.items():
            if spec is None:
                continue
            kr = streak_pause(m, tr, *spec); ku = streak_pause(m, tu, *spec)
            r2 = {**tr, "side": np.where(kr, tr["side"], 0)}
            u2 = {**tu, "side": np.where(ku, tu["side"], 0)}
            row = {"key": f"{bname}|{pname}", "base": bname, "group": "losing-streak pause (screenshot)", "idea": pname, **score(m, M, r2, cap_rel, u2, start12)}
            rows.append(row)
            print(row["key"], {k: row[k] for k in ("disc_trades", "disc_pf", "disc_flex25_pass", "disc_flex25_ev", "test_pf", "test_flex25_pass", "test_flex25_ev", "usd_last12_net")}, flush=True)
    df = pd.DataFrame(rows)
    # pre-declared adoption test (2019-2022 only)
    adopt = []
    for b in ("A", "A7"):
        base = df[(df.base == b) & (df.idea == "no filter")].iloc[0]
        for i, r in df[df.base == b].iterrows():
            if r.idea == "no filter":
                continue
            if r.group.startswith("liquidity"):
                ok = (r.disc_pf > base.disc_pf) and (r.disc_avg_r > base.disc_avg_r) and (r.disc_trades >= 0.5 * base.disc_trades) and (r.disc_flex25_ev > base.disc_flex25_ev)
            else:
                ok = (r.disc_flex25_pass > base.disc_flex25_pass) and (r.disc_flex25_ev > base.disc_flex25_ev)
            df.loc[i, "passes_2019_22"] = bool(ok)
            # did 2023-2026 agree? (reported, not used to choose)
            df.loc[i, "holds_2023_26"] = bool((r.test_pf >= base.test_pf) and (r.test_flex25_ev >= base.test_flex25_ev))
            if ok:
                adopt.append(r.key)
    df["passes_2019_22"] = df.get("passes_2019_22", False)
    df.to_csv(R8 / "round8.csv", index=False)
    json.dump({"passed_2019_22": adopt, "rows": df.astype(object).where(df.notna(), None).to_dict("records")},
              open(R8 / "round8.json", "w"), indent=1, allow_nan=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("PASSED 2019-22:", adopt)
    cols = ["key", "disc_trades", "disc_win_rate", "disc_pf", "disc_avg_r", "disc_flex25_pass", "disc_flex25_ev",
            "test_trades", "test_win_rate", "test_pf", "test_flex25_pass", "test_flex25_ev", "usd_last12_net", "last12_flex25_pass", "passes_2019_22", "holds_2023_26"]
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 70):
        print(df[cols].to_string(index=False))
    return df


if __name__ == "__main__":
    main()
