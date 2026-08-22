# eqbot — regime-gated intraday bot for SPY/QQQ

Lives on **Chester** at `/home/cam/projects/equities-bot`. Alpaca **paper** only;
`ALPACA_ENV=live` refuses to start without `LIVE_CONFIRMED=i-understand`.

## Shape

```
src/eqbot/
  config.py            RiskLimits (never learnable) vs TunableParams (bounded)
  bot.py               session loop: flatten -> regime -> strategy -> risk -> execute
  __main__.py          check | probe | run | tune
  data/                historical.py (IEX bars), stream.py (live)
  features/core.py     VWAP, VWAP z-score, relative volume, ATR, ADX, opening range
  regimes/classifier.py  TREND | MEAN_REVERSION | NO_TRADE, decided once per session
  strategies/          base.py (contract), momentum.py (A), mean_reversion.py (B)
  risk/                manager.py (owns the word "no"), calendar.py (event blackout)
  execution/           broker.py (Approval-only), costs.py (spread + slippage)
  journal/store.py     SQLite: every entry, exit and refusal
  adaptive_tuner/      bounds.py (closed set), tuner.py (champion/challenger)
```

## Run

```bash
cd /home/cam/projects/equities-bot
.venv/bin/python -m eqbot check     # credentials, account, bars, calendar
.venv/bin/python -m eqbot probe     # one pass, places nothing
systemctl --user start eqbot        # session loop
```

## Design rules that are not negotiable

- **Strategies propose, they never size.** A signal without a stop cannot trade,
  because the risk manager sizes from stop distance.
- **`execution.Broker.place()` takes an `Approval`, not a side and a quantity.**
  There is no overload that skips the risk manager.
- **The tuner cannot see `RiskLimits`.** It may write only the eight names in
  `adaptive_tuner/bounds.py`, clamped to range and to a max step per run.
- **A challenger needs 30 trades and a 10% margin** before it replaces the champion.
- **`run` never tunes and `tune` never trades** — separate processes, so parameters
  cannot move under a live position.
- **A stale event calendar halts trading.** Unknown is not treated as clear.
- **Regime is decided once per session** and cached. Re-classifying intraday lets a
  losing strategy argue itself back into the ring.

## Account reality check

Paper account is **$10,000**. At `MAX_POSITION_PCT=0.25` that is $2,500 a name, so
roughly 5 shares of SPY. The notional cap binds long before the 0.5% risk budget
does — see `test_position_cap_binds_before_risk_budget_can_lever_up`.

## Where this actually stands

**The machine works. The strategies do not — yet.** `run` is observe-only by
default (`ENABLE_TRADING=no`); it evaluates, journals `would_enter`, and places
nothing.

Backtested over 30 sessions of SPY/QQQ minute bars, split 26 fit / 18 holdout,
with 3 bp round-trip costs charged on every fill:

| | fit | holdout |
|---|---|---|
| momentum_orb | −$6.59/trade (22) | −$14.86/trade (3) |
| mean_reversion | +$1.32/trade (10) | −$3.72/trade (22) |

Neither survives out-of-sample. An earlier 20-session window showed ORB at
+$3.88/trade and mean-reversion positive at `min_reward_r` 2.0-2.5; both
evaporated on 30 sessions. That is what the walk-forward split is for, and it
is why `ENABLE_TRADING` defaults to off.

### Five bugs the backtest found, each of which alone made trading pointless

1. **Stops inside the spread.** Stops were 1.2x *1-minute* ATR — 1.4 bp on QQQ
   against a 3 bp round trip. Every trade risked less than it cost. Stops are
   now sized off 5-minute ATR, and `RiskManager` refuses any stop under 4x the
   round-trip cost.
2. **Extended-hours bars.** IEX returns 08:00-16:10, so the "opening range" was
   08:00-08:30, session drift was measured from a pre-market print, and the
   regime was decided an hour before the open. Now filtered to 09:30-16:00.
3. **A classifier that did not classify.** ADX on 30 one-minute bars saturates;
   it read 20+ on 26 of 38 sessions, so nearly every day was TREND and the
   mean-reversion strategy ran roughly once a month. Replaced with Kaufman
   efficiency ratio: now 29% trend / 39% mean-rev / 32% no-trade.
4. **No thesis expiry.** An "opening range breakout" was being held 281 bars —
   4.7 hours. There is now a time stop and ORB only fires within 90 minutes of
   the open.
5. **A leg that was 0 for 11.** `momentum_close` lost every single trade
   (p about 0.0005). It is off by default via `enable_close_leg`; the code and
   the evidence both stay.

### Remaining gaps

1. Bracket orders at the broker — stops are currently managed bot-side, so a
   crash between polls leaves a position unprotected until restart.
2. `risk/calendar.py` is hand-maintained and expires 2026-12-31; the bot halts
   rather than trading blind after that.
3. The live stream is wired but unused; `run` polls cached historical bars.
4. Only 30 sessions of history. Nothing here is settled by 30 sessions.
