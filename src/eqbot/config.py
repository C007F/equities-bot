"""Configuration. Loaded once at startup, immutable afterwards.

Two classes of setting live here and they are deliberately separated:

`RiskLimits` is the hard floor. The adaptive tuner cannot see or modify it.
`TunableParams` is the small set of thresholds the tuner may move, and every
one of them carries its own bounds in `adaptive_tuner.bounds`.

Mixing the two in one object is how a learning loop eventually talks itself
into a bigger position, so they never share a namespace.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import time
from decimal import Decimal
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


def _dec(name: str, default: str) -> Decimal:
    return Decimal(os.getenv(name, default))


def _int(name: str, default: str) -> int:
    return int(os.getenv(name, default))


def _flt(name: str, default: str) -> float:
    return float(os.getenv(name, default))


def _et(name: str, default: str) -> time:
    raw = os.getenv(name, default)
    hh, mm = raw.split(":")
    return time(int(hh), int(mm))


@dataclass(frozen=True)
class RiskLimits:
    """Never learnable. Every field is a refusal, not a preference."""

    equity_floor_usd: Decimal
    max_risk_per_trade_pct: Decimal
    max_daily_loss_pct: Decimal
    max_open_positions: int
    max_position_pct: Decimal
    force_flat_et: time
    cooldown_losses: int
    cooldown_minutes: int
    event_blackout_min_before: int
    event_blackout_min_after: int


@dataclass
class TunableParams:
    """The only values the tuner may touch. Bounds enforced on write.

    Defaults are intentionally conservative; the tuner earns its way off them
    by beating the incumbent out-of-sample, not by drifting.
    """

    # Strategy A - momentum / continuation
    momentum_threshold_bps: float = 25.0     # move needed to call continuation
    or_breakout_buffer_bps: float = 5.0      # beyond the opening range
    momentum_min_rvol: float = 1.2           # relative volume gate

    # Strategy B - liquidity-shock mean reversion
    zscore_entry: float = 2.2                # VWAP z-score to fade
    zscore_exit: float = 0.5
    reversion_min_rvol: float = 1.5

    # Regime classifier
    trend_adx_min: float = 20.0
    chop_atr_pct_max: float = 0.35           # above this the day is No-Trade

    def as_dict(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.__dict__.items()}


@dataclass(frozen=True)
class Settings:
    api_key: str
    api_secret: str
    env: str
    live_confirmed: bool
    symbols: tuple[str, ...]
    risk: RiskLimits
    params: TunableParams
    regime_decision_et: time
    opening_range_min: int
    closing_window_et: time
    spread_bps: float
    slippage_bps: float
    poll_sec: float
    log_level: str
    data_dir: Path
    telegram_token: str
    telegram_chat: str

    @property
    def paper(self) -> bool:
        return self.env != "live"

    @property
    def journal_path(self) -> Path:
        return self.data_dir / "journal.sqlite3"

    @property
    def state_path(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def params_path(self) -> Path:
        return self.data_dir / "params.json"


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    env = os.getenv("ALPACA_ENV", "paper").strip().lower()
    live_ok = os.getenv("LIVE_CONFIRMED", "").strip() == "i-understand"
    if env == "live" and not live_ok:
        raise SystemExit(
            "ALPACA_ENV=live requires LIVE_CONFIRMED=i-understand. Refusing to start."
        )
    data_dir = ROOT / os.getenv("DATA_DIR", "data")
    data_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        api_key=os.getenv("ALPACA_API_KEY_ID", "").strip(),
        api_secret=os.getenv("ALPACA_API_SECRET", "").strip(),
        env=env,
        live_confirmed=live_ok,
        symbols=tuple(s.strip().upper() for s in
                      os.getenv("SYMBOLS", "SPY,QQQ").split(",") if s.strip()),
        risk=RiskLimits(
            equity_floor_usd=_dec("EQUITY_FLOOR_USD", "25000"),
            max_risk_per_trade_pct=_dec("MAX_RISK_PER_TRADE_PCT", "0.005"),
            max_daily_loss_pct=_dec("MAX_DAILY_LOSS_PCT", "0.02"),
            max_open_positions=_int("MAX_OPEN_POSITIONS", "2"),
            max_position_pct=_dec("MAX_POSITION_PCT", "0.25"),
            force_flat_et=_et("FORCE_FLAT_ET", "15:55"),
            cooldown_losses=_int("COOLDOWN_LOSSES", "2"),
            cooldown_minutes=_int("COOLDOWN_MINUTES", "45"),
            event_blackout_min_before=_int("EVENT_BLACKOUT_MIN_BEFORE", "15"),
            event_blackout_min_after=_int("EVENT_BLACKOUT_MIN_AFTER", "30"),
        ),
        params=TunableParams(),
        regime_decision_et=_et("REGIME_DECISION_ET", "10:00"),
        opening_range_min=_int("OPENING_RANGE_MIN", "30"),
        closing_window_et=_et("CLOSING_WINDOW_ET", "15:20"),
        spread_bps=_flt("SPREAD_BPS", "1.0"),
        slippage_bps=_flt("SLIPPAGE_BPS", "0.5"),
        poll_sec=_flt("POLL_SEC", "5"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        data_dir=data_dir,
        telegram_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
    )
