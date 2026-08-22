"""CLI. Subcommands are deliberately separate processes.

`run` never tunes and `tune` never trades: the learning loop must not be able
to change parameters underneath a live position.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace

from eqbot.bot import Bot
from eqbot.config import load_settings


def _logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def main() -> int:
    ap = argparse.ArgumentParser(prog="eqbot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="verify credentials, account and data access")
    sub.add_parser("probe", help="one evaluation pass, place nothing")
    sub.add_parser("run", help="session loop (paper)")
    sp = sub.add_parser("sweep", help="score every in-bounds value of one parameter")
    sp.add_argument("param", nargs="?", help="omit to sweep all of them")
    sp.add_argument("--days", type=int, default=20)
    sp.add_argument("--stride", type=int, default=3,
                    help="evaluate every Nth bar; 3 is ~3x faster with little "
                         "fidelity loss on minute bars (default 3)")
    sp.add_argument("--steps", type=int, default=6)
    tp = sub.add_parser("tune", help="after-hours champion/challenger review")
    tp.add_argument("--days", type=int, default=20,
                    help="calendar days of history to replay (default 20)")
    args = ap.parse_args()

    settings = load_settings()
    _logging(settings.log_level)
    log = logging.getLogger("eqbot")

    if not settings.api_key or not settings.api_secret:
        print("ALPACA_API_KEY_ID / ALPACA_API_SECRET are empty in .env", file=sys.stderr)
        print("Paper keys: https://app.alpaca.markets/paper/dashboard/overview", file=sys.stderr)
        return 2

    bot = Bot(settings)

    if args.cmd == "check":
        ok, msg = bot.broker.account_ok()
        print(f"account : {'OK' if ok else 'BLOCKED'} — {msg}")
        print(f"mode    : {'paper' if settings.paper else 'LIVE'}")
        print(f"symbols : {', '.join(settings.symbols)}")
        df = bot.bars.minute_bars(list(settings.symbols), lookback_days=2)
        print(f"bars    : {len(df)} rows")
        print(f"calendar: {'STALE — bot will refuse to trade' if bot.calendar.stale(bot.now_et().date()) else 'current'}")
        print(f"alerts  : {'on' if bot.alerts.enabled else 'off'}")
        print(f"trading : {'ARMED - will place orders' if settings.trading_enabled else 'OBSERVE ONLY (set ENABLE_TRADING=yes to arm)'}")
        return 0 if ok else 1

    if args.cmd == "probe":
        print(bot.step())
        return 0

    if args.cmd == "run":
        log.info("eqbot starting — %s — %s — %s",
                 "paper" if settings.paper else "LIVE",
                 "ARMED" if settings.trading_enabled else "observe only",
                 ", ".join(settings.symbols))
        bot.alerts.send(f"eqbot up ({'paper' if settings.paper else 'LIVE'})")
        backoff = 0.0
        while True:
            try:
                log.info(bot.step())
                backoff = 0.0
            except Exception as exc:
                backoff = min(120.0, max(5.0, backoff * 2))
                log.exception("step failed, backing off %.0fs", backoff)
            time.sleep(settings.poll_sec + backoff)

    if args.cmd == "sweep":
        import numpy as np

        from eqbot.adaptive_tuner.bounds import BOUNDS
        sessions = bot.load_sessions(days=args.days)
        n_days = sum(len(v) for v in sessions.values())
        if n_days < 5:
            print(f"only {n_days} sessions; need 5")
            return 0
        print(f"replaying {n_days} sessions per setting\n")
        names = [args.param] if args.param else list(BOUNDS)
        base = bot.tuner.load()
        for name in names:
            if name not in BOUNDS:
                print(f"{name} is not tunable"); continue
            b = BOUNDS[name]
            print(f"{name}  (bounds {b.lo}..{b.hi}, current {getattr(base, name)})")
            print(f"  {'value':>8} {'trades':>7} {'net':>10} {'per':>9} {'win':>6} {'score':>9}")
            for v in np.linspace(b.lo, b.hi, args.steps):
                trial = replace(base, **{name: float(v)})
                bot.tuner.assert_safe(trial)
                trades = bot.tuner.evaluate(trial, sessions, bot.costs,
                                            stride=args.stride)
                sc, n = bot.tuner._score(trades)
                net = sum(t["pnl"] for t in trades)
                wins = sum(1 for t in trades if t["pnl"] > 0)
                wr = wins / n if n else 0
                print(f"  {v:>8.2f} {n:>7} {net:>+10.2f} "
                      f"{(net/n if n else 0):>+9.3f} {wr:>5.0%} {sc:>+9.4f}")
            print()
        return 0

    if args.cmd == "tune":
        # Live trades suggest WHERE to look; the decision is made by replaying
        # both parameter sets over the same held-out sessions. Scoring a
        # challenger on trades the champion happened to take is circular.
        live = bot.journal.recent_trades(500)
        champ = bot.tuner.load()
        chall = bot.tuner.propose(champ, live)

        sessions = bot.load_sessions(days=args.days)
        n_days = sum(len(v) for v in sessions.values())
        if n_days < 5:
            print(f"only {n_days} sessions of history; need 5 to judge anything")
            return 0

        # Fit on the older half, judge on the newer. A challenger that only
        # wins on the days it was derived from has learnt those days, not the
        # market.
        fit, hold = bot.tuner.split(sessions)
        n_hold = sum(len(v) for v in hold.values())
        champ_trades = bot.tuner.evaluate(champ, hold, bot.costs)
        chall_trades = bot.tuner.evaluate(chall, hold, bot.costs)
        winner, why = bot.tuner.promote(champ, chall, champ_trades, chall_trades)
        bot.tuner.assert_safe(winner)

        cs, cn = bot.tuner._score(champ_trades)
        hs, hn = bot.tuner._score(chall_trades)
        print(f"live trades seen : {len(live)}")
        print(f"replay sessions  : {n_days} ({n_hold} held out for judging)")
        print(f"champion         : {cn} trades, score {cs:+.4f}")
        print(f"challenger       : {hn} trades, score {hs:+.4f}")
        print(f"decision         : {why}")
        if winner.as_dict() != champ.as_dict():
            bot.tuner.save(winner, why)
            bot.alerts.send(f"eqbot tuner promoted a challenger: {why}")
            print("champion UPDATED")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
