"""Alpaca wrapper. The only module that may place an order.

`place()` requires an Approval object, not a Signal - there is deliberately no
overload that takes a raw side and quantity, so no future caller can skip the
risk manager by accident.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import GetOrdersRequest, LimitOrderRequest
from alpaca.trading.requests import MarketOrderRequest

from eqbot.execution.costs import CostModel
from eqbot.risk.manager import Approval

log = logging.getLogger(__name__)


@dataclass
class Broker:
    api_key: str
    api_secret: str
    paper: bool
    costs: CostModel

    def __post_init__(self) -> None:
        self._client = TradingClient(self.api_key, self.api_secret, paper=self.paper)

    # ------------------------------------------------------------------ state
    def equity(self) -> Decimal:
        return Decimal(str(self._client.get_account().equity))

    def positions(self) -> list:
        return list(self._client.get_all_positions())

    def position_symbols(self) -> set[str]:
        return {p.symbol for p in self.positions()}

    def last_price(self, symbol: str) -> float | None:
        """Broker's own mark. Cheaper than a bar fetch for stop checks."""
        for p in self.positions():
            if p.symbol == symbol and p.current_price:
                return float(p.current_price)
        return None

    def account_ok(self) -> tuple[bool, str]:
        a = self._client.get_account()
        if a.trading_blocked:
            return False, "account trading_blocked"
        if a.account_blocked:
            return False, "account blocked"
        return True, f"equity ${a.equity} buying power ${a.buying_power}"

    # ----------------------------------------------------------------- orders
    def place(self, approval: Approval) -> object:
        """Market order. Approval-only by design - see module docstring."""
        req = MarketOrderRequest(
            symbol=approval.symbol,
            qty=approval.qty,
            side=OrderSide.BUY if approval.side == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
        )
        log.info("ORDER %s %s x%d (%s)", approval.side.upper(), approval.symbol,
                 approval.qty, approval.reason)
        return self._client.submit_order(req)

    def close_position(self, symbol: str, why: str) -> object | None:
        """Exit one symbol at market. Used for stop, target and time exits."""
        log.info("EXIT %s (%s)", symbol, why)
        try:
            return self._client.close_position(symbol)
        except Exception:
            log.exception("close_position failed for %s", symbol)
            return None

    def cancel_open_orders(self, symbol: str | None = None) -> None:
        try:
            req = GetOrdersRequest(status=QueryOrderStatus.OPEN,
                                   symbols=[symbol] if symbol else None)
            for o in self._client.get_orders(req):
                self._client.cancel_order_by_id(o.id)
        except Exception:
            log.warning("cancel_open_orders failed", exc_info=True)

    def flatten_all(self, why: str) -> None:
        log.warning("FLATTEN ALL: %s", why)
        self._client.close_all_positions(cancel_orders=True)
