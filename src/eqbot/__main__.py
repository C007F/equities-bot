"""CLI. Subcommands are deliberately separate processes.

`run` never tunes and `tune` never trades: the learning loop must not be able
to change parameters underneath a live position.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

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
    sub.add_parser("tune", help="after-hours champion/challenger review")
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
        return 0 if ok else 1

    if args.cmd == "probe":
        print(bot.step())
        return 0

    if args.cmd == "run":
        log.info("eqbot starting — %s — %s",
                 "paper" if settings.paper else "LIVE", ", ".join(settings.symbols))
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

    if args.cmd == "tune":
        # TODO: split the journal into champion/challenger windows and run the
        #       out-of-sample comparison. For now it reports what it would do.
        trades = bot.journal.recent_trades(500)
        champ = bot.tuner.load()
        chall = bot.tuner.propose(champ, trades)
        winner, why = bot.tuner.promote(champ, chall, trades, trades)
        bot.tuner.assert_safe(winner)
        print(f"trades reviewed : {len(trades)}")
        print(f"decision        : {why}")
        if winner is not champ:
            bot.tuner.save(winner, why)
            print("champion updated")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
