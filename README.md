# vntr-replica

An honest NQ (Nasdaq-100 futures) research bot, inspired by a TikTok "VNTR" algo backtest.
It backtests intraday strategies on Nasdaq (and optionally gold) futures with Topstep 150K
prop-firm rules, builds dashboard data, and prints a daily **take / skip** signal.

**Advice only. Nothing here places orders. Backtests are not live results.**

## What is different from the TikTok backtest

- The $1,500 daily stop is enforced inside the day, bar by bar, not by flooring each
  day's closing loss afterwards.
- Commissions ($1.50 per micro round trip) and 1 tick of slippage per side are charged.
- If a stop and a target fall inside the same bar, the stop is assumed hit.
- Settings are chosen on the first 45% of days only (preferring settings whose
  neighbours also work), then scored once on the held-back rest.

## First results (free Yahoo hourly data, Jul 2024 to Dec 2026)

| Book (2 MNQ) | Held-back net | Profit factor | Max DD |
| --- | --- | --- | --- |
| NQ 2-hour opening range breakout | +$9,219 | 1.30 | -$3,832 |
| NQ + gold | -$7,036 | 0.92 | -$19,569 |

Gold did not survive an honest daily stop, so the bot is NQ-only for now.

## Run it

```bash
pip install -r requirements.txt
python src/data.py              # download free NQ/GC bars into data/
python src/research.py          # grid search on in-sample, score out-of-sample
python src/analytics.py         # Monte Carlo, Topstep payout sim, size x stop surface, today's signal
python src/export_dashboard.py  # JSON row files for the dashboard
```

## Files

- `src/engine.py` – bar-by-bar backtester, strategies (opening range breakout, VWAP trend), stats
- `src/research.py` – in-sample search and out-of-sample scoring
- `src/analytics.py` – Monte Carlo, Topstep payout eligibility, daily signal
- `dashboard/index.html` – the dashboard page (Claude Data artifact)

## Known limits

- Hourly bars are coarse. 1-minute data (e.g. Databento) would sharpen every number.
- About 2.4 years of history is one or two market regimes.
- Topstep rules change; check topstep.com before relying on them.

## Round 14: prop firms

- `src/round14_firms.py` – rules and fees of 46 accounts at 13 firms, read 2026-12-26, with sources
- `src/round14.py` – every strategy on every account, against a coin-flip copy of the same trades (`results/round14/firms.json`)
- `src/round14_cuts.py` – rule cuts, pairs, money rules and stress tests (`results/round14/cuts.json`); `python src/round14_cuts.py stress` reruns only the last part
- Needs `data/etf_{open,high,low,close}.csv` and `data/rates_index.csv` (free Yahoo daily bars for the round 13 ETFs, ^IRX, ^GSPC, ^NDX)
- `src/round14_bhalf.py` – B with its target cut to half (from round 15) on the same accounts (`results/round14/bhalf.json`)
- `src/round14_ftmo.py` – D, B half target and the dips with the charges on FTMO's symbols page, read Dec 26 2026 (`results/round14/ftmo.json`)
