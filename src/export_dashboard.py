"""Turn results/dashboard_data.json into the flat JSON row files the dashboard reads.
Each file is {rows, meta}; meta records which scripts made it."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "dashboard"
OUT.mkdir(exist_ok=True)
SRC = Path(__file__).resolve().parent


DATA_NOTE = {
    "1m": "Databento CME Globex 1-minute bars, NQ.v.0 (volume-rolled front month), America/New_York time",
    "1h": "Yahoo Finance NQ=F and GC=F 1-hour bars (free), America/New_York time",
}


def meta(*scripts, note=None, data="1h"):
    m = [{"label": s, "value": (SRC / s).read_text(), "type": "code", "lang": "python"} for s in scripts]
    m.append({"label": "Data", "value": DATA_NOTE[data]})
    if note:
        m.append({"label": "Note", "value": note})
    return m


def write(name, rows, m):
    (OUT / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": m}, default=str))
    print(name, len(rows))


def main():
    d = json.loads((RES / "dashboard_data.json").read_text())
    bt = "1m" if d.get("backtest_data", "").startswith("Databento") else "1h"
    split = d["split_date"]
    eq = d["equity"]
    peak = -1e18
    rows = []
    for r in eq:
        peak = max(peak, r["eq"])
        rows.append({**r, "dd": round(r["eq"] - max(peak, 0), 2), "period": "In-sample" if r["date"] < split else "Out-of-sample"})
    write("equity", rows, meta("engine.py", "research.py", "analytics.py", data=bt,
                               note=f"Book: {d['leg']['qty']} MNQ, {d['leg']['strat']} {d['leg']['params']}, entry on an hourly close, stops and targets checked minute by minute, $1,500 daily stop enforced bar by bar. In-sample before {split}."))

    stat_rows = []
    labels = {"in_sample": "In-sample (tuned here)", "out_of_sample": "Out-of-sample (held back)",
              "no_stop": "Full period, no daily stop", "tiktok_posthoc_clip": "Full period, TikTok-style stop (applied after the fact)"}
    books = [("NQ only", d["stats"]), ("NQ + gold", d["combo"])]
    if bt == "1m" and "stats_bt" in d:  # headline rows come from the minute-data run
        books = [("NQ only", d["stats_bt"]), ("NQ only, Yahoo hourly", d["stats"]), ("NQ + gold, Yahoo hourly", d["combo"])]
    for book, blob in books:
        for k, lab in labels.items():
            s = blob[k]
            stat_rows.append({"key": f"{book}|{k}", "book": book, "period": lab, "days": s["days"], "net": round(s["net"]),
                              "sharpe": round(s["sharpe"], 2), "win_rate": round(s["win_rate"], 3),
                              "profit_factor": round(s["profit_factor"], 2), "max_dd": round(s["max_dd"])})
    mc_path = RES / "minute_compare.json"
    if mc_path.exists():
        cmp_ = json.loads(mc_path.read_text())
        names = {"A_yahoo_1h": "A. Yahoo hourly bars (original)", "B_databento_1h": "B. Databento rolled up to hourly",
                 "C_1m_hourly_entry": "C. 1-minute bars, hourly-close entry (dashboard book)",
                 "D_1m_minute_entry": "D. 1-minute bars, 1-minute-close entry"}
        blobs = [(names[k], v) for k, v in cmp_["variants"].items()] + [
            (f"E. Re-tuned on 1-minute in-sample {cmp_['retuned_1m']['params']}", cmp_["retuned_1m"])]
        for lab, v in blobs:
            for part, plab in (("all", "full"), ("out_of_sample", "out-of-sample")):
                s = v[part]
                stat_rows.append({"key": f"cmp|{lab}|{part}", "book": f"Data check {cmp_['window'][0]} to {cmp_['window'][1]}",
                                  "period": f"{lab}, {plab}", "days": s["days"], "net": round(s["net"]),
                                  "sharpe": round(s["sharpe"], 2), "win_rate": round(s["win_rate"], 3),
                                  "profit_factor": round(s["profit_factor"], 2), "max_dd": round(s["max_dd"])})
    write("stats", stat_rows, meta("engine.py", "research.py", "minute_compare.py",
                                   note="NQ only rows: Databento 1-minute bars (when present). Yahoo hourly rows: the original research run. Data check rows: same NQ rules on Databento 1-minute bars over the overlapping window."))

    mc = d["monte_carlo"]
    write("montecarlo", [{"day": i + 1, **{f"p{p}": mc["pct"][p][i] for p in ("5", "25", "50", "75", "95")}}
                         for i in range(len(mc["pct"]["50"]))],
          meta("analytics.py", data=bt, note="10,000 runs of 252 days resampled with replacement from the backtest's daily P&L."))
    write("montecarlo_summary", [{"median_year": round(mc["median_year"]), "losing_years": round(mc["losing_years"], 4),
                                  "p5": round(mc["p5"]), "p95": round(mc["p95"])}], meta("analytics.py", data=bt))

    p = d["payout"]
    write("payout", [{"day": i + 1, "accounts": n} for i, n in enumerate(p["days_hist"])],
          meta("analytics.py", data=bt, note="Topstep 150K funded: $4,500 trailing max loss (end of day), 5 winning days of $150+ to be payout eligible."))
    write("payout_summary", [{"starts": p["starts"], "eligible": round(p["eligible"], 3), "blown": round(p["blown"], 3),
                              "median_days": p["median_days"]}], meta("analytics.py", data=bt))
    write("surface", [{**r, "stop": str(r["stop"]), "key": f"{r['qty']}|{r['stop']}"} for r in d["surface"]], meta("analytics.py", "engine.py", data=bt))
    sig = d["signal"]
    write("signal", [{k: (v if not isinstance(v, float) else round(v, 2)) for k, v in sig.items()}],
          meta("analytics.py", note="Advice only. Built from the latest session's opening range; not an order."))


if __name__ == "__main__":
    main()
