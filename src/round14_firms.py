"""Round 14 rule book: prop-firm account rules as read on 2026-12-26 (firms' own help pages unless marked 3P = third-party page).

One dict per account. Money is in dollars above/below the starting balance. "today" prices include only discounts shown on the day.
  eval : T target(s), M max loss, dd eod|intraday|static, lock = where a trailing floor stops, dll daily loss limit (hard = fails the
         account, soft = done for the day), cons = best day may be at most this share of profit, cons_t = best day above this share of
         the target raises the target, days = fewest trading days, limit = most trading days
  fund : same words, plus need = winning days of at least dayp dollars per payout, wait = trading days between payouts, bal = balance
         needed to ask, buf = balance that must stay in, pct/caps/minp/split = payout size, maxp = payouts per account,
         floor_after = where the floor goes after a payout
  cost : fee once, monthly, activation on passing, payfee per payout, refund of the fee with the first payout"""
EUR = 1.17


def acct(firm, plan, size, ev, fu, cost, overnight="no", bots="", kind="futures", src=(), note=""):
    return dict(firm=firm, plan=plan, size=size, name=f"{firm} {plan} {size}K", ev=ev, fu=fu, cost=cost, overnight=overnight, bots=bots, kind=kind, src=list(src), note=note)


def build():
    L = []; Y = "yes"
    H = "https://help.topstep.com/en/articles/"
    for s, T, M, mo, cap in ((50, 3000, 2000, 49, 2000), (100, 6000, 3000, 99, 3000), (150, 9000, 4500, 199, 5000)):
        L.append(acct("Topstep", "Standard", s, dict(T=[T], M=M, dd="eod", lock=0, cons_t=.55, days=2), dict(M=M, dd="eod", lock=0, need=5, dayp=150, pct=.5, caps=[cap], minp=125, split=[.9], floor_after=0),
                      dict(monthly=mo, activation=149, payfee=30), bots="yes, through its own paid API", src=[H + "8284197-trading-combine-parameters", H + "8284233-topstep-payout-policy", H + "14289835-topstep-pricing-and-payment-questions"]))
    AX = "https://apextraderfunding.com/help-center/"
    CE = {25: [1000], 50: [1500, 1500, 2000, 2500, 2500, 3000], 100: [2000, 2500, 2500, 3000, 4000, 4000]}; CI = {25: [1000], 50: [1500, 2000, 2500, 2500, 3000, 3000], 100: [2000, 2500, 3000, 3000, 4000, 4000]}
    for s, T, M, dll, de, di, fe, fi in ((25, 1500, 1000, 500, 100, 100, 490, 219), (50, 3000, 2000, 1000, 250, 200, 599, 269), (100, 6000, 3000, 1500, 300, 250, 1190, 990)):
        f = lambda dd, d, caps, dl: dict(M=M, dd=dd, lock=100, dll=dl, need=5, dayp=d, cons=.5, bal=M + 600, buf=M + 100, caps=caps, minp=500, split=[1.], maxp=6)
        L.append(acct("Apex", "EOD", s, dict(T=[T], M=M, dd="eod", dll=dll, days=1, limit=21), f("eod", de, CE[s], dll), dict(fee=fe * .5, activation=99), bots="evaluation only; not hands-off once funded",
                      src=[AX + "eod-trailing-drawdown-accounts/eod-evaluations/", AX + "eod-trailing-drawdown-accounts/eod-payouts/", "https://propfirmtricks.com/company/apex", "https://traderpayout.com/apex/apex-trader-funding-cost"], note="50% off price shown Dec 26; 90% off ended Dec 25"))
        L.append(acct("Apex", "Intraday", s, dict(T=[T], M=M, dd="intraday", days=1, limit=21), f("intraday", di, CI[s], 0), dict(fee=fi * .5, activation=79), bots="evaluation only; not hands-off once funded",
                      src=[AX + "intraday-trailing-drawdown-accounts/intraday-trailing-drawdown-payouts/", "https://propfirmtricks.com/company/apex"]))
    TH = "https://help.tradeify.co/en/articles/"; TS = [TH + "12853921-select-evaluation-accounts", TH + "12853966-select-flex-and-select-daily-payout-policies", TH + "14369021-tradeify-pricing-reference"]
    for s, T, M, fee, d, cap in ((25, 1500, 1000, 109, 100, 1250), (50, 3000, 2000, 174, 150, 2500), (100, 6000, 3000, 265, 200, 3500)):
        L.append(acct("Tradeify", "Select Flex", s, dict(T=[T], M=M, dd="eod", lock=100, cons=.4, days=3), dict(M=M, dd="eod", lock=100, need=5, dayp=d, pct=.5, caps=[cap], minp=250, split=[.9], floor_after=100), dict(fee=fee), bots="yes, your own", src=TS))
    L.append(acct("Tradeify", "Select Daily", 50, dict(T=[3000], M=2000, dd="eod", lock=100, cons=.4, days=3), dict(M=2000, dd="eod", lock=100, dll=1000, buf=2100, caps=[1250], minp=250, split=[.9], floor_after=100), dict(fee=174), bots="yes, your own", src=TS))
    for s, T, M, dll, fee, bal, cap, mp in ((25, 1500, 1000, 600, 62, 1500, 1000, 250), (50, 3000, 2000, 1250, 95, 3000, 1500, 500), (100, 6000, 3500, 2500, 170, 4500, 2000, 1000)):
        L.append(acct("Tradeify", "Growth Gauntlet", s, dict(T=[T], M=M, dd="eod", lock=100, dll=dll, days=1), dict(M=M, dd="eod", lock=100, dll=dll, wait=3, cons=.4, bal=bal, buf=100, caps=[cap], minp=mp, split=[.9], maxp=5, floor_after=100), dict(fee=fee),
                      bots="yes, your own", src=[TH + "19080820-growth-gauntlet-faq", TH + "13252431-select-vs-growth-gauntlet-choosing-your-evaluation-type", TS[2]]))
    MF = "https://help.myfundedfutures.com/en/articles/"; MP = "https://propfirmito.com/myfundedfutures-discount-code/"
    for s, T, M, fee in ((25, 1500, 1000, 145), (50, 3000, 2000, 209), (100, 6000, 3000, 356)):
        L.append(acct("MyFundedFutures", "Rapid", s, dict(T=[T], M=M, dd="eod", lock=100, cons=.5, days=2), dict(M=M, dd="intraday", lock=100, buf=M + 100, minp=500, split=[.9]), dict(fee=fee), bots="yes", src=["https://myfundedfutures.com/plans/rapid", MP]))
    L.append(acct("MyFundedFutures", "Builder", 50, dict(T=[3000], M=2000, dd="eod", lock=100, dll=1000, days=1), dict(M=2000, dd="eod", lock=100, dll=1000, wait=2, cons=.5, buf=2100, caps=[2000], minp=500, split=[.8], maxp=5), dict(fee=107), bots="yes",
                  src=[MF + "14290805-builder-plan-50k-a-comprehensive-guide"]))
    L.append(acct("MyFundedFutures", "Pro", 50, dict(T=[3000], M=2000, dd="eod", lock=100, cons=.5, days=2), dict(M=2000, dd="eod", lock=100, wait=10, buf=2100, minp=1000, split=[.8], floor_after=100), dict(fee=265), bots="yes", src=[MF + "17573707-comprehensive-look-into-redesigned-pro-plan", MP]))
    TZ = "https://takeprofittraderhelp.zendesk.com/hc/en-us/articles/"
    for s, T, M, dll, mo in ((25, 1500, 1000, 500, 96), (50, 3000, 2000, 1000, 125.4)):
        L.append(acct("Take Profit Trader", "EOD", s, dict(T=[T], M=M, dd="eod", lock=0, dll=dll, cons=.5, days=3), dict(M=M, dd="eod", lock=0, dll=dll, buf=M, minp=250, split=[.8]), dict(monthly=mo), bots="no",
                      src=[TZ + "40866438043037-EOD-Plan-Overview-Specifications", TZ + "15172219527581-PRO-Account-Profit-Split-Withdrawal-Rules", TZ + "15171769361053-PRO-Account-Rules"], note="price with the firm's NOFEE40 code"))
    AF = ["https://alpha-futures.com/how-it-works", "https://alpha-futures.com/posts/alpha-futures-payout-rules-2026"]
    for p, s, T, M, mo, dle, dlf, ce, cf, de, cap, mp in (("Zero", 25, 1500, 1000, 89, 500, 500, 0, .4, 1, 1000, 200), ("Zero", 50, 3000, 2000, 139, 1000, 1000, 0, .4, 1, 1500, 200), ("Standard", 50, 3000, 2000, 129, 0, 1000, .5, .4, 2, 3000, 500),
                                                          ("Standard", 100, 6000, 3000, 239, 0, 2000, .5, .4, 2, 4000, 500), ("Advanced", 50, 4000, 1750, 209, 0, 0, .4, 0, 3, 15000, 1000)):
        L.append(acct("Alpha Futures", p, s, dict(T=[T], M=M, dd="eod", lock=0, dll=dle, cons=ce, days=de), dict(M=M, dd="eod", lock=0, dll=dlf, need=5, dayp=200, cons=cf, pct=.5, caps=[cap], minp=mp, split=[.9]), dict(monthly=mo), bots="with conditions", src=AF))
    FN = "https://helpfutures.fundednext.com/en/articles/"
    for s, T, M, fee, d, cap in ((50, 2500, 1500, 74.99, 200, 1500), (100, 5000, 2500, 144.99, 200, 2500), (150, 8000, 4000, 259.99, 250, 4000)):
        L.append(acct("FundedNext Futures", "Flex", s, dict(T=[T], M=M, dd="eod", lock=100, cons_t=.4), dict(M=M, dd="eod", lock=100, need=5, dayp=d, cyc=500, pct=.5, caps=[cap], minp=250, split=[.95], maxp=5, floor_after=100), dict(fee=fee), bots="yes",
                      src=[FN + "17229829-fundednext-futures-flex-challenge-all-rules", FN + "17229848-fundednext-futures-flex-fundednext-account-all-rules", FN + "17228971-are-any-countries-restricted-on-fundednext-futures"], note="Ontario is left out of its live-account list"))
    LU = "https://support.lucidtrading.com/en/articles/"
    for s, T, M, fee, d, cap in ((25, 1250, 1000, 53.2, 100, 1000), (50, 3000, 2000, 88.9, 150, 2000), (100, 6000, 3000, 150.5, 200, 2500), (150, 9000, 4500, 226.1, 250, 3000)):
        L.append(acct("Lucid", "Flex", s, dict(T=[T], M=M, dd="eod", lock=100, cons=.4), dict(M=M, dd="eod", lock=100, need=5, dayp=d, pct=.5, caps=[cap], minp=500, split=[.9], maxp=5, floor_after=100), dict(fee=fee), bots="yes",
                      src=[LU + "12945796-lucidflex-payouts", LU + "12945805-lucidflex-consistency-percentage"], note="fee from Kelvin's own screenshot"))
    L.append(acct("Lucid", "Daily", 50, dict(T=[3000], M=2000, dd="eod", lock=100, dll=1200, cons=.4), dict(M=2000, dd="intraday", lock=100, dll=1200, buf=2100, minp=500, split=[.9]), dict(fee=85.4), bots="yes", src=[LU + "15997266-luciddaily-payouts"], note="rules from round 6"))
    PH = ["https://phidiaspropfirm.com/rules", "https://phidiaspropfirm.com/swing-allowed", "https://propfirmexperts.com/futures-prop-firms/phidias/"]
    PS = [.75, .8, .85, .9, 1.]
    L.append(acct("Phidias", "Fundamental", 50, dict(T=[4000], M=2500, dd="eod", lock=100, days=3), dict(M=2500, dd="eod", lock=100, need=10, dayp=150, cons=.3, bal=2600, buf=100, caps=[2000], minp=500, split=[.8]), dict(fee=116), bots="no", src=PH, note="80% off code"))
    for s, T, M, fee, d, b, cap in ((50, 4000, 2500, 145, 150, 2600, 2000), (100, 6000, 3000, 180, 200, 3700, 2500)):
        L.append(acct("Phidias", "Premium", s, dict(T=[T], M=M, dd="eod", lock=100, days=1), dict(M=M, dd="eod", lock=100, need=5, dayp=d, cons=.3, bal=b, buf=100, caps=[cap], minp=500, split=PS), dict(fee=fee), overnight=Y, bots="no", src=PH, note="80% off code"))
    EF = "https://elitetraderfunding.app/"
    L.append(acct("Elite Trader Funding", "Diamond Hands", 100, dict(T=[5000], M=3500, dd="eod", lock=100, dll=1500, hard=1, days=5), dict(M=3500, dd="eod", lock=100, dll=1500, hard=1, need=8, dayp=250, buf=3600, caps=[1750, 2000, 2250, 2500], minp=100, split=[1.]),
                  dict(monthly=397, activation=307), overnight=Y, bots="with approval", src=[EF + "diamond-hands-evaluation", EF + "help/how-the-revamped-diamond-hands-plan-works"]))
    FT = ["https://ftmo.com/en/trading-objectives/", "https://ftmo.com/en/faq/ftmo-swing-account-type/", "https://bestprops.com/ftmo-pricing-and-fees/"]
    for s, e in ((10, 89), (50, 345), (100, 540)):
        A = s * 1000
        L.append(acct("FTMO", "2-Step Swing", s, dict(T=[.1 * A, .05 * A], M=.1 * A, dd="static", dll=.05 * A, hard=1, days=4), dict(M=.1 * A, dd="static", dll=.05 * A, hard=1, wait=10, minp=.01 * A, split=[.8]), dict(fee=e * EUR, refund=1), overnight=Y, bots="yes", kind="cfd", src=FT))
    L.append(acct("FTMO", "1-Step", 100, dict(T=[10000], M=10000, dd="eod", cons=.5, dll=3000, hard=1), dict(M=10000, dd="eod", dll=3000, hard=1, wait=10, cons=.5, minp=1000, split=[.8]), dict(fee=499 * EUR), bots="yes", kind="cfd", src=FT))
    L.append(acct("The5ers", "High Stakes", 10, dict(T=[1000, 500], M=1000, dd="static", dll=500, hard=1, win_days=3, win_amt=50), dict(M=1000, dd="static", dll=500, hard=1, wait=10, minp=100, split=[.8]), dict(fee=55, refund=1), overnight=Y, bots="not checked", kind="cfd",
                  src=["https://the5ers.com/high-stakes/", "https://the5ers.com/the5ers-december-sale-high-stakes-starting-from-15/"], note="larger sizes exist; price not found"))
    L.append(acct("Trade The Pool", "Swing", 20, dict(T=[3000], M=1400, dd="static", dll=600, days=5), dict(M=1400, dd="static", dll=600, wait=10, minp=300, split=[.7]), dict(fee=447), overnight=Y, bots="no (beta tool only)", kind="stock",
                  src=["https://tradethepool.com/the-program/", "https://tradethepool.com/program-terms/", "https://www.quantvps.com/prop-firms/trade-the-pool"]))
    return L


FIRMS = build()
