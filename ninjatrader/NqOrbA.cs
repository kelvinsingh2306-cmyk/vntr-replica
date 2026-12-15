// NQ 9:30 opening-range breakout, "strategy A" from the vntr-replica research.
// DRAFT, NOT TESTED IN NINJATRADER. Run it on the Sim101 account (or Market Replay) for weeks before any real account.
// It places real orders when enabled on a live or prop account. You are responsible for what it does.
//
// Rules (New York time): 20-day trend decides the side (yesterday's 4:00 PM close vs the average of the last 20);
// skip the day after a wild day (yesterday's 9:30-4:00 range > 1.3x its 20-day average); 9:30-9:45 range;
// the 9:30-9:45 candle must move with the trend; skip if the range is wider than 150 points; first 5-minute close outside the range between 9:50 and 11:00
// decides (trend side = enter at market, other side = no trade); stop = entry -/+ range; target = entry +/- 2x range;
// otherwise flat at 4:00 PM. One trade a day.
//
// Setup: 5-minute (or 1-minute) MNQ chart, trading hours template "CME US Index Futures ETH", at least 40 days loaded.
// Install: NinjaTrader > New > NinjaScript Editor > Strategies > right-click > New Strategy, name it NqOrbA,
// replace everything with this file, press F5 to compile.
#region Using declarations
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.ComponentModel.DataAnnotations;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Input;
using System.Windows.Media;
using System.Xml.Serialization;
using NinjaTrader.Cbi;
using NinjaTrader.Gui;
using NinjaTrader.Gui.Chart;
using NinjaTrader.Gui.SuperDom;
using NinjaTrader.Gui.Tools;
using NinjaTrader.Data;
using NinjaTrader.NinjaScript;
using NinjaTrader.Core.FloatingPoint;
using NinjaTrader.NinjaScript.Indicators;
using NinjaTrader.NinjaScript.DrawingTools;
#endregion

namespace NinjaTrader.NinjaScript.Strategies
{
    public class NqOrbA : Strategy
    {
        private TimeZoneInfo nyZone;
        private readonly List<double> dayCloses = new List<double>();
        private readonly List<double> dayRanges = new List<double>();
        private double rthHigh = double.NaN, rthLow = double.NaN, rthClose = double.NaN;
        private DateTime currentDay = DateTime.MinValue;
        private double orHigh, orLow, orOpen, orClose;
        private int trendDir;
        private bool wild, historyOk;
        private int state;   // 0 = before 9:45, 1 = waiting for a breakout, 2 = in a trade, 3 = done for the day

        protected override void OnStateChange()
        {
            if (State == State.SetDefaults)
            {
                Name = "NqOrbA";
                Description = "NQ 9:30 opening-range breakout (strategy A). Draft: simulator first.";
                Calculate = Calculate.OnBarClose;
                EntriesPerDirection = 1;
                EntryHandling = EntryHandling.AllEntries;
                IsExitOnSessionCloseStrategy = true;
                ExitOnSessionCloseSeconds = 30;
                BarsRequiredToTrade = 0;
                StartBehavior = StartBehavior.WaitUntilFlat;
                IsInstantiatedOnEachOptimizationIteration = true;
                Contracts = 1;
                WildMultiple = 1.3;
                UseCandleFilter = true;
                MaxRangePoints = 150;
            }
            else if (State == State.Configure)
            {
                nyZone = TimeZoneInfo.FindSystemTimeZoneById("Eastern Standard Time");
            }
        }

        protected override void OnBarUpdate()
        {
            if (BarsInProgress != 0 || BarsPeriod.BarsPeriodType != BarsPeriodType.Minute || (BarsPeriod.Value != 1 && BarsPeriod.Value != 5))
                return;

            // NinjaTrader stamps a bar with its CLOSE time, in this computer's time zone.
            DateTime ny = TimeZoneInfo.ConvertTime(Time[0], TimeZoneInfo.Local, nyZone);
            int hm = ny.Hour * 60 + ny.Minute;                 // bar close time, minutes after midnight New York
            bool rth = hm > 570 && hm <= 960;                  // bars closing 9:31..16:00

            // ---- first bar of a new session: store yesterday, work out today's trend and wild-day flag
            if (rth && ny.Date != currentDay)
            {
                if (!double.IsNaN(rthHigh))
                {
                    dayCloses.Add(rthClose);
                    dayRanges.Add(rthHigh - rthLow);
                    if (dayCloses.Count > 100) { dayCloses.RemoveAt(0); dayRanges.RemoveAt(0); }
                }
                currentDay = ny.Date;
                rthHigh = High[0]; rthLow = Low[0]; rthClose = Close[0];
                orHigh = High[0]; orLow = Low[0]; orOpen = Open[0]; orClose = Close[0];
                state = 0;
                int n = dayCloses.Count;
                historyOk = n >= 20;
                trendDir = 0; wild = false;
                if (historyOk)
                {
                    double sma = dayCloses.Skip(n - 20).Average();
                    double last = dayCloses[n - 1];
                    trendDir = last > sma ? 1 : (last < sma ? -1 : 0);
                    wild = dayRanges[n - 1] > WildMultiple * dayRanges.Skip(n - 20).Average();
                }
            }
            else if (rth)
            {
                rthHigh = Math.Max(rthHigh, High[0]);
                rthLow = Math.Min(rthLow, Low[0]);
                rthClose = Close[0];
                if (hm <= 585)
                {
                    orHigh = Math.Max(orHigh, High[0]);
                    orLow = Math.Min(orLow, Low[0]);
                    orClose = Close[0];
                }
            }
            if (!rth)
                return;

            // ---- 9:45: is today a trade day?
            if (hm == 585 && state == 0)
            {
                if (!historyOk) { state = 3; Print(ny.Date.ToShortDateString() + " skip: not enough history loaded (need 21 sessions)"); }
                else if (wild) { state = 3; Print(ny.Date.ToShortDateString() + " skip: yesterday was a wild day"); }
                else if (trendDir == 0) { state = 3; }
                else if (MaxRangePoints > 0 && orHigh - orLow > MaxRangePoints) { state = 3; Print(ny.Date.ToShortDateString() + " skip: range " + (orHigh - orLow) + " pts is wider than " + MaxRangePoints); }
                else if (UseCandleFilter && (orClose - orOpen) * trendDir <= 0) { state = 3; Print(ny.Date.ToShortDateString() + " skip: 9:30-9:45 candle against the trend"); }
                else
                {
                    state = 1;
                    Print(ny.Date.ToShortDateString() + " armed: " + (trendDir > 0 ? "long above " + orHigh : "short below " + orLow));
                    Draw.Line(this, "orHi" + ny.Date.ToString("yyyyMMdd"), false, 3, orHigh, 0, orHigh, Brushes.Gray, DashStyleHelper.Dash, 1);
                    Draw.Line(this, "orLo" + ny.Date.ToString("yyyyMMdd"), false, 3, orLow, 0, orLow, Brushes.Gray, DashStyleHelper.Dash, 1);
                }
            }

            // ---- 9:50 to 11:00: the first 5-minute close outside the range decides
            if (state == 1 && hm >= 590 && hm <= 660 && hm % 5 == 0)
            {
                bool up = Close[0] > orHigh, down = Close[0] < orLow;
                if (up || down)
                {
                    int s = up ? 1 : -1;
                    if (s != trendDir)
                    {
                        state = 3;
                        Print(ny.Date.ToShortDateString() + " no trade: first breakout against the trend");
                    }
                    else
                    {
                        double range = orHigh - orLow;
                        double stop = Instrument.MasterInstrument.RoundToTickSize(Close[0] - s * range);
                        double target = Instrument.MasterInstrument.RoundToTickSize(Close[0] + s * 2 * range);
                        SetStopLoss("A", CalculationMode.Price, stop, false);
                        SetProfitTarget("A", CalculationMode.Price, target);
                        if (s > 0) EnterLong(Contracts, "A"); else EnterShort(Contracts, "A");
                        state = 2;
                        Print(ny.Date.ToShortDateString() + (s > 0 ? " LONG " : " SHORT ") + Contracts + " near " + Close[0] + " stop " + stop + " target " + target);
                    }
                }
                else if (hm >= 660)
                {
                    state = 3;
                }
            }

            // ---- 4:00 PM: flat
            if (state == 2 && hm >= 960)
            {
                if (Position.MarketPosition == MarketPosition.Long) ExitLong("4pm exit", "A");
                else if (Position.MarketPosition == MarketPosition.Short) ExitShort("4pm exit", "A");
                state = 3;
            }
        }

        #region Properties
        [NinjaScriptProperty]
        [Range(1, 20)]
        [Display(Name = "Contracts", Order = 1, GroupName = "Parameters")]
        public int Contracts { get; set; }

        [NinjaScriptProperty]
        [Range(1.0, 5.0)]
        [Display(Name = "Wild day multiple", Description = "Skip the day after a session whose range was above this many times its 20-day average", Order = 2, GroupName = "Parameters")]
        public double WildMultiple { get; set; }

        [NinjaScriptProperty]
        [Display(Name = "Require 9:30-9:45 candle with the trend", Order = 3, GroupName = "Parameters")]
        public bool UseCandleFilter { get; set; }

        [NinjaScriptProperty]
        [Range(0.0, 2000.0)]
        [Display(Name = "Max range (points, 0 = no limit)", Description = "Skip the day if the 9:30-9:45 range is wider than this. 150 points = $300 risk on 1 MNQ", Order = 4, GroupName = "Parameters")]
        public double MaxRangePoints { get; set; }
        #endregion
    }
}
