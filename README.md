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

## Known gaps (the agreed build order)

1. Position management: bracket orders, trailing stops, MAE/MFE capture, exits.
2. `strategies/momentum.py` folds two legs into one signal; the journal cannot
   score the opening-range break separately from the close-continuation.
3. `risk/calendar.py` is hand-maintained and expires 2026-12-31.
4. `adaptive_tuner.Tuner._score` is mean net P&L — replace with a risk-adjusted
   measure once there is enough history.
5. The live stream is wired but unused; `run` polls historical bars.
