"""Dashboard datasets for round 4: last 12 months day by day, fixes, Lucid replays. {rows, meta}."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import last12 as L12  # noqa: E402
import zoo  # noqa: E402
from research_v2 import DISC_END  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, SRC = ROOT / "results", Path(__file__).resolve().parent
OUT = RES / "dashboard"


def meta(note):
    return [{"label": s, "value": (SRC / s).read_text(), "type": "code", "lang": "python"} for s in ("strategies.py", "last12.py", "export_last12.py")] + [
        {"label": "Data", "value": "Databento CME Globex 1-minute NQ bars, Jan 2019 to Dec 9 2026; VIX daily close from Yahoo Finance"},
        {"label": "Note", "value": note}]


def write(name, rows, note):
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta(note)}, default=str))
    print(name, len(rows))


def pf(p):
    w, l = p[p > 0].sum(), -p[p < 0].sum()
    return round(float(w / l), 2) if l else None


def main():
    D, F, tables, dailies, out = L12.main()
    idx = D["idx"]; start = idx.max() - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    vix15 = D["vix"] >= 15; nofed = ~F["fomc"].to_numpy()
    tA = L12.STRATS["A: ORB 9:30 (15-min range)"](D); tB = L12.STRATS["B: ORB 9:00-11:00"](D)
    dA = zoo.daily(D, tA, qty=1)
    dB = zoo.daily(D, tB, qty=1); dB.loc[~(vix15 & nofed), ["pnl", "worst", "side", "qty"]] = 0
    nz = L12.NOISE(D)
    dC = zoo.daily(D, nz, qty=1)
    ntrC = pd.Series(nz[2], index=idx)
    S3 = {"A": dA, "B": dB, "C": dC}
    names = {"A": "A: ORB 9:30 open", "B": "B: ORB 9-11am", "C": "C: Noise-area momentum"}
    trA, trB = tables["A: ORB 9:30 (15-min range)"], tables["B: ORB 9:00-11:00"]

    rows = []
    cum = {k: 0.0 for k in S3}
    for dt in idx[idx >= start]:
        r = {"date": str(dt.date())}
        for k, d in S3.items():
            v = float(d.loc[dt, "pnl"]); cum[k] += v
            r[k] = round(v, 2); r[f"{k}_cum"] = round(cum[k], 2)
        for k, tr in (("A", trA), ("B", trB)):
            if dt in tr.index and S3[k].loc[dt, "side"] != 0:
                x = tr.loc[dt]
                r[f"{k}_note"] = f"{x.side} {x.entry_time}, {x.reason} {x.exit_time}"
            else:
                r[f"{k}_note"] = ""
        n = int(ntrC.loc[dt])
        r["C_note"] = (f"{n} trade" + ("s" if n > 1 else "")) if dC.loc[dt, "side"] != 0 else ""
        rows.append(r)
    write("last12_daily", rows, f"Each strategy on 1 MNQ, after $1.50 commission and 1 tick slippage each side, with Lucid's $600 daily loss limit enforced inside the day. {start.date()} to {idx.max().date()}. B uses its filters (20-day trend, VIX 15+, no Fed days); A uses the 20-day trend; C uses the 20-day trend.")

    summ = []
    for k, d in S3.items():
        x = d[d.index >= start]; p = x["pnl"]; tr = x[x["side"] != 0]
        m = p.resample("ME").sum()
        summ.append({"key": k, "strategy": names[k], "net": round(float(p.sum())), "trades": int(len(tr)), "win_days": int((tr["pnl"] > 0).sum()),
                     "win_rate": round(float((tr["pnl"] > 0).mean()), 3) if len(tr) else 0, "profit_factor": pf(p),
                     "max_dd": round(float((p.cumsum() - p.cumsum().cummax()).min())), "best_day": round(float(p.max())), "worst_day": round(float(p.min())),
                     "months_up": int((m > 0).sum()), "months": int(len(m)),
                     "test_pf": pf(d[d.index > DISC_END]["pnl"]), "test_max_dd": round(float((d[d.index > DISC_END]["pnl"].cumsum() - d[d.index > DISC_END]["pnl"].cumsum().cummax()).min()))})
    mon = []
    for k, d in S3.items():
        x = d[d.index >= start]
        for mth, g in x.groupby(x.index.to_period("M")):
            mon.append({"key": f"{k}|{mth}", "strategy": names[k], "month": str(mth), "label": mth.strftime("%b %Y"),
                        "net": round(float(g["pnl"].sum())), "trades": int((g["side"] != 0).sum())})
    write("last12_monthly", mon, "Net $ per calendar month on 1 MNQ per strategy, same rules and costs as the daily table. The first and last months are partial.")

    write("last12_summary", summ, "Last 12 months on 1 MNQ per strategy. test_pf / test_max_dd: same settings over all of 2023 to Dec 2026.")

    fx = pd.DataFrame(out["fixes"])
    fx["key"] = fx["strategy"].str[0] + "|" + fx["fix"]
    fx["strategy"] = fx["strategy"].str[0].map(names)
    fx["kept_on_2019_22"] = fx["kept_on_2019_22"].map({True: "yes", False: "no"}).fillna("baseline")
    fx.loc[fx.fix == "no fix", "kept_on_2019_22"] = "baseline"
    write("fixes", fx.where(pd.notna(fx), None).to_dict("records"), "1 MNQ. Each fix is judged on 2019-2022 (kept if profit factor rises without losing more than 20% of net), then scored on 2023-2026 and the last 12 months. " + out["note_fixes"])

    def combo(*ds):
        c = ds[0].copy()
        for x in ds[1:]:
            c["pnl"] = c["pnl"] + x["pnl"]; c["worst"] = c["worst"] + x["worst"]; c["side"] = np.where((c["side"] != 0) | (x["side"] != 0), 1, 0)
        return c
    rep = []
    for lab, d in (("A: ORB 9:30 open", dA), ("B: ORB 9-11am", dB), ("C: Noise-area momentum", dC), ("B + C together", combo(dB, dC))):
        for per, st in (("Last 12 months", start), ("2023 to 2026", DISC_END)):
            log, tot = L12.lucid_replay(d, st)
            rep.append({"key": f"{lab}|{per}", "strategy": lab, "period": per, **tot})
    # Lucid 25K evaluation started on every trading day of 2023-2026, 1 MNQ, with and without the wild-day skip
    prev_rng = np.r_[np.nan, (D["H"][:, 30:].max(1) - D["L"][:, 30:].min(1))[:-1]] / D["atr"]
    calm = ~(prev_rng > 1.3)

    def skip(d, mask):
        d = d.copy(); d.loc[~mask, ["pnl", "worst", "side", "qty"]] = 0
        return d
    cases = [("A", "A: ORB 9:30 open", "as tested", dA), ("A", "A: ORB 9:30 open", "+ skip the day after a wild day", skip(dA, calm)),
             ("B", "B: ORB 9-11am", "as tested (trend, VIX 15+, no Fed days)", dB), ("B", "B: ORB 9-11am", "+ skip the day after a wild day", skip(dB, calm)),
             ("C", "C: Noise-area momentum", "as tested", dC), ("C", "C: Noise-area momentum", "+ skip the day after a wild day", skip(dC, calm)),
             ("BC", "B + C together", "as tested", combo(dB, dC)), ("AB", "A + B together", "as tested", combo(dA, dB))]
    lu = []
    for k, lab, var, d in cases:
        sc = zoo.lucid_score(d, DISC_END + pd.Timedelta(days=1))
        lu.append({"key": f"{k}|{'fix' if var.startswith('+') else 'base'}", "strategy": lab, "version": var, "pass": sc["pass"], "fail": sc["fail"],
                   "median_days_to_pass": sc["median_days_to_pass"], "avg_payout_if_pass": sc["avg_payout_if_pass"], "ev_per_eval": sc["ev_per_eval"]})
    write("lucid_1mnq", lu, "1 MNQ per strategy. A Lucid 25K Flex evaluation started on every trading day of 2023 to 2026 (about 940 starts each), followed through the funded phase. "
          "Value per eval = chance of passing x average payouts received - $53.20 fee. 'Day after a wild day' = yesterday's 9:30-16:00 range over 1.3x its 20-day average.")

    write("lucid_replay", rep, "1 MNQ per strategy. Back-to-back Lucid 25K Flex accounts: buy an evaluation ($53.20); if it fails, buy another the next day; if it passes, trade the funded account until it is blown, then start again. Paid out = payouts received after the 90% split. One path through history, so luck matters a lot.")


if __name__ == "__main__":
    main()
