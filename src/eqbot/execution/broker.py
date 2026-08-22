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
from alpaca.trading.enums import OrderSide, TimeInForce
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

    def flatten_all(self, why: str) -> None:
        log.warning("FLATTEN ALL: %s", why)
        self._client.close_all_positions(cancel_orders=True)
