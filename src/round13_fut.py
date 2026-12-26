"""Round 13b, NQ (2010-26) and Russell (2017-26) minutes, 24 hours. One textbook setting each, written down before running:
  dips      : 2-day RSI (4 PM closes) under 10 and close above the 200-day average -> long from the 6 PM reopen; stay long until a 4 PM close
              above the 5-day average. Held as Lucid allows: out 4:45 PM, back in 6 PM, so each session is its own trade (cost each time).
  dips, day only : same signal, only 9:30 AM to 4 PM.
  overnight : long 6 PM to 9:30 AM every session;  drift 2-3 AM : long 2:00 to 3:00 AM;  daytime : long 9:30 AM to 4 PM.
  last half hour : 3:30-4:00 PM in the direction of the move since yesterday's 4 PM close (Baltussen et al.).
Also: A7 with its profit target moved from 0.25x to 4x, to show what win rate does to profit.
Contract rolls are spliced out (points at a change of contract are not counted)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12 as Z  # noqa: E402
import round12_prop as Q  # noqa: E402
import round12_data as X  # noqa: E402
import round12_losses as LS  # noqa: E402

OUTD = X.RES / "round13"; OUTD.mkdir(exist_ok=True)
PER = {"2010-18": ("2010-01-01", "2018-12-31"), "2019-26": ("2019-01-01", "2026-12-31"), "last 12 months": ("2025-12-24", "2026-12-31")}


def raw(sym):
    if sym == "RTY":
        return pd.read_parquet(X.DATA / "RTY_1m.parquet")
    e = pd.read_csv(X.DATA / "NQ_1m_dec26.csv", index_col=0); e.index = pd.to_datetime(e.index, utc=True)
    d = pd.concat([X._raw(X.DATA / "NQ_1m_2010_18.parquet"), X._raw(X.DATA / "NQ_1m_full.parquet"), e]); return d[~d.index.duplicated()].sort_index()


def sessions(sym):
    """One row per trading session (6 PM to 4:45 PM): adjusted prices at the clock times needed, lows from 6 PM on, raw 4 PM close."""
    d = raw(sym); ch = d["instrument_id"].ne(d["instrument_id"].shift()).to_numpy().copy(); ch[0] = False
    jump = np.where(ch, d["Open"].to_numpy() - d["Close"].shift().to_numpy(), 0.0); adj = np.cumsum(jump)
    t = d.index.tz_convert("America/New_York"); mins = t.hour * 60 + t.minute; ses = (t + pd.Timedelta(hours=6)).normalize().tz_localize(None)
    f = pd.DataFrame({"o": d["Open"].to_numpy() - adj, "l": d["Low"].to_numpy() - adj, "c": d["Close"].to_numpy() - adj, "raw": d["Close"].to_numpy(), "m": (mins - 1080) % 1440}, index=ses)
    f = f[f["m"] < 1365]                               # minutes after 6 PM; 1365 = 4:45 PM
    at = lambda a, b, col, how: getattr(f[(f["m"] >= a) & (f["m"] < b)].groupby(level=0)[col], how)()
    s = pd.DataFrame({"o18": at(0, 60, "o", "first"), "o2": at(480, 485, "o", "first"), "c3": at(480, 540, "c", "last"), "o930": at(930, 935, "o", "first"), "c1530": at(930, 1290, "c", "last"),
                      "c16": at(1290, 1320, "c", "last"), "c1645": at(1290, 1365, "c", "last"), "raw16": at(1290, 1320, "raw", "last"), "low": at(0, 1365, "l", "min"), "lowday": at(930, 1320, "l", "min")})
    n = f.groupby(level=0).size(); return s[(n > 600) & s.notna().all(axis=1) & (s.index.dayofweek < 5)]


def dip_state(c):
    dlt = c.diff(); u = dlt.clip(lower=0).ewm(alpha=.5, adjust=False).mean(); v = (-dlt.clip(upper=0)).ewm(alpha=.5, adjust=False).mean(); rsi = 100 * u / (u + v)
    m200 = c.rolling(200).mean(); m5 = c.rolling(5).mean(); h = 0; pos = np.zeros(len(c), int)
    for i in range(200, len(c)):
        h = 1 if (h == 0 and rsi.iloc[i] < 10 and c.iloc[i] > m200.iloc[i]) else (0 if h and c.iloc[i] > m5.iloc[i] else h); pos[i] = h
    return pd.Series(pos, c.index)


def ts(p):
    """p: % per trade."""
    p = np.asarray(p); w, l = p[p > 0], p[p <= 0]
    if len(p) < 5:
        return {"trades": len(p)}
    pv, _, _ = Z.boot_p(p)
    return {"trades": len(p), "win": round(float((p > 0).mean()), 3), "avg_win": round(float(w.mean()), 3), "avg_loss": round(float(l.mean()), 3), "avg": round(float(p.mean()), 4), "pf": round(float(w.sum() / -l.sum()), 2), "p": round(pv, 4)}


def main():
    out = {}
    for sym, cost in (("NQ", 1.25), ("RTY", 0.5)):
        s = sessions(sym); px = s["raw16"].shift(1).fillna(s["raw16"]); pos = dip_state(s["c16"]); on = pos.shift(1, fill_value=0) == 1
        ret = lambda a, b: (s[b] - s[a] - cost) / px * 100
        prev = s["c16"].shift(1); sg = np.sign(s["c1530"] - prev)
        R = {"dips, held by session": ret("o18", "c1645")[on], "dips, day only": ret("o930", "c16")[on], "every session (no signal)": ret("o18", "c1645"), "overnight 6 PM-9:30 AM": ret("o18", "o930"), "drift 2-3 AM": ret("o2", "c3"),
             "daytime 9:30 AM-4 PM": ret("o930", "c16"), "last half hour with the day's move": (((s["c16"] - s["c1530"]) * sg - cost) / px * 100)[sg != 0].dropna()}
        k = (pos != pos.shift()).cumsum()[pos == 1]; whole = ret("o18", "c1645")[on]; grp = k.shift(0).reindex(s.index).shift(1)[on]; R["dips, whole trade"] = whole.groupby(grp).sum()
        first = pd.Series(s.index, s.index)[on].groupby(grp).first(); R["dips, whole trade"].index = pd.DatetimeIndex(first.to_numpy())
        out[sym] = {n: {q: ts(r[a:b]) for q, (a, b) in PER.items()} for n, r in R.items()}
        w = R["dips, whole trade"]; out[sym]["dip facts"] = {"worst_trade_pct": round(float(w.min()), 2), "avg_sessions": round(float(on.sum() / len(w)), 1), "per_year": round(len(w) / (len(s) / 252), 1), "last_price": float(s["raw16"].iloc[-1]),
                                                              "yearly_pct": {int(y): round(float(v), 1) for y, v in w.groupby(w.index.year).sum().items()}}
        if sym == "NQ":      # Lucid: moves in %, turned into dollars at today's price on 1 MNQ
            usd = 2 * s["raw16"].iloc[-1] / 100; pnl = np.where(on, ret("o18", "c1645") * usd, 0.0); worst = np.where(on, np.minimum((s["low"] - s["o18"] - cost) / px * 100 * usd, np.minimum(pnl, 0)), 0.0)
            out["lucid_dips_1MNQ"] = {"usd_per_1pct": round(float(usd)), "worst_session_usd": round(float(worst.min()))}
            for q, (a, b) in PER.items():
                ok = np.flatnonzero((s.index >= a) & (s.index <= b)); lim = ok[-1] + 1 if q == "2010-18" else len(s); st = [i for i in ok if i >= 200 and i + 60 < lim]
                for size in (25, 50):
                    out["lucid_dips_1MNQ"][f"{size}K {q}"] = Q.run(pnl[:lim], worst[:lim], st, size)
    m = Z.market(); a7 = Z.rules(m)["A7"]; raw_t = np.abs(a7["tgt"] - a7["entry"]) / 2; sw = {}
    for x in (.25, .5, .75, 1, 1.5, 2, 3, 4):
        t = LS.apply_exit(m, {**a7, "tgt": a7["entry"] + a7["side"] * raw_t * x}); sw[str(x)] = {}
        for q in ("2010-18", "2019-26"):
            k = (m["idx"] >= PER[q][0]) & (m["idx"] <= PER[q][1]); r, o = Z.in_r(m, t); y = r[o & k]; sw[str(x)][q] = [round(float((y > 0).mean()), 3), round(float(y[y > 0].mean()), 2), round(float(y[y < 0].mean()), 2), round(float(y.mean()), 3)]
    out["A7 target sweep [win, avg win R, avg loss R, avg R]"] = sw
    json.dump(out, open(OUTD / "futures.json", "w"), indent=1)
    for a, b in out.items():
        print("==", a)
        for c, d in b.items():
            print("  ", c, d)


if __name__ == "__main__":
    main()
