"""FX pip value conventions, position sizing, and daily drawdown risk guardrails."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime

from fxguard.types import ensure_utc, pip_size, split_symbol


def pip_value_per_unit(
    symbol: str,
    current_price: float,
    *,
    account_currency: str = "USD",
    quote_to_account_rate: float | None = None,
) -> float:
    """Compute the value of 1 pip per 1 base currency unit in `account_currency`.

    Examples (for account_currency='USD'):
    - EURUSD: quote == USD -> 0.0001 USD per unit ($10/pip per 100k standard lot).
    - USDJPY at 150.00: base == USD -> 0.01 / 150.00 USD per unit.
    - EURGBP: cross pair -> 0.0001 * quote_to_account_rate (GBPUSD).
    """
    if current_price <= 0:
        raise ValueError(f"current_price must be positive, got {current_price}")

    acct = account_currency.strip().upper()
    base, quote = split_symbol(symbol)
    pip = pip_size(symbol)

    if quote == acct:
        return pip
    if base == acct:
        return pip / current_price
    if quote_to_account_rate is None or quote_to_account_rate <= 0:
        raise ValueError(
            f"quote_to_account_rate (> 0) is required for cross pair {symbol} "
            f"with account currency {acct}"
        )
    return pip * quote_to_account_rate


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Configuration for position sizing and daily/portfolio risk limits."""

    account_currency: str = "USD"
    risk_per_trade_percent: float | None = 1.0
    fixed_risk_amount: float | None = None
    max_daily_loss_percent: float | None = 3.0
    max_daily_loss_amount: float | None = None
    max_open_positions: int = 3
    lot_size_units: int = 100_000
    min_lots: float = 0.01
    max_lots: float = 50.0
    lot_step: float = 0.01

    def __post_init__(self) -> None:
        if self.fixed_risk_amount is None and self.risk_per_trade_percent is None:
            raise ValueError("Either risk_per_trade_percent or fixed_risk_amount must be set")
        if self.risk_per_trade_percent is not None and self.risk_per_trade_percent <= 0:
            raise ValueError("risk_per_trade_percent must be > 0")
        if self.fixed_risk_amount is not None and self.fixed_risk_amount <= 0:
            raise ValueError("fixed_risk_amount must be > 0")
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions must be >= 1")
        if self.lot_size_units < 1 or self.lot_step <= 0:
            raise ValueError("lot_size_units must be >= 1 and lot_step > 0")


@dataclass(frozen=True, slots=True)
class PositionSizeResult:
    """Calculated position size and actual risk metrics after lot rounding."""

    lots: float
    units: int
    risk_amount: float
    risk_percent: float
    pip_value_per_unit: float


class RiskManager:
    """Tracks account balance, daily realized/unrealized P&L, and enforces risk limits."""

    def __init__(self, initial_balance: float, config: RiskConfig | None = None) -> None:
        if initial_balance <= 0:
            raise ValueError("initial_balance must be > 0")
        self.config = config or RiskConfig()
        self.balance: float = initial_balance
        self.daily_start_balance: float = initial_balance
        self.realized_pnl_today: float = 0.0
        self.unrealized_pnl: float = 0.0
        self.open_positions_count: int = 0
        self._current_day: date | None = None

    @property
    def equity(self) -> float:
        """Current account equity (balance + unrealized P&L)."""
        return self.balance + self.unrealized_pnl

    @property
    def daily_total_pnl(self) -> float:
        """Combined realized today + current unrealized P&L."""
        return self.realized_pnl_today + self.unrealized_pnl

    def sync_day(self, timestamp: datetime) -> None:
        """Reset daily realized P&L tracking when the UTC date rolls over."""
        day = ensure_utc(timestamp).date()
        if self._current_day is None:
            self._current_day = day
        elif day > self._current_day:
            self._current_day = day
            self.realized_pnl_today = 0.0
            self.daily_start_balance = self.balance

    def record_realized_pnl(self, pnl: float, timestamp: datetime) -> None:
        """Record realized P&L from a closed position."""
        self.sync_day(timestamp)
        self.balance += pnl
        self.realized_pnl_today += pnl

    def update_portfolio_state(
        self,
        *,
        open_positions_count: int,
        unrealized_pnl: float,
        timestamp: datetime,
    ) -> None:
        """Synchronize open position count and unrealized P&L from the broker."""
        self.sync_day(timestamp)
        self.open_positions_count = open_positions_count
        self.unrealized_pnl = unrealized_pnl

    def check_trade_allowed(self, timestamp: datetime) -> tuple[bool, tuple[str, ...]]:
        """Verify whether opening a new position is permitted under risk caps."""
        self.sync_day(timestamp)
        reasons: list[str] = []

        if self.open_positions_count >= self.config.max_open_positions:
            reasons.append(
                f"Max open positions reached ({self.open_positions_count}/{self.config.max_open_positions})"
            )

        daily_loss = -self.daily_total_pnl
        if self.config.max_daily_loss_amount is not None and daily_loss >= self.config.max_daily_loss_amount:
            reasons.append(
                f"Daily loss limit reached ({daily_loss:.2f} >= {self.config.max_daily_loss_amount:.2f})"
            )

        if self.config.max_daily_loss_percent is not None and self.daily_start_balance > 0:
            loss_pct = (daily_loss / self.daily_start_balance) * 100.0
            if loss_pct >= self.config.max_daily_loss_percent:
                reasons.append(
                    f"Daily drawdown limit reached ({loss_pct:.2f}% >= {self.config.max_daily_loss_percent:.2f}%)"
                )

        return (not reasons, tuple(reasons))

    def calculate_position_size(
        self,
        symbol: str,
        *,
        stop_loss_pips: float,
        current_price: float,
        quote_to_account_rate: float | None = None,
    ) -> PositionSizeResult:
        """Calculate risk-adjusted position size in lots and base currency units."""
        if stop_loss_pips <= 0:
            raise ValueError(f"stop_loss_pips must be > 0, got {stop_loss_pips}")

        if self.config.fixed_risk_amount is not None:
            target_risk = self.config.fixed_risk_amount
        else:
            assert self.config.risk_per_trade_percent is not None
            target_risk = self.balance * (self.config.risk_per_trade_percent / 100.0)

        pv_unit = pip_value_per_unit(
            symbol,
            current_price,
            account_currency=self.config.account_currency,
            quote_to_account_rate=quote_to_account_rate,
        )

        raw_units = target_risk / (stop_loss_pips * pv_unit)
        raw_lots = raw_units / self.config.lot_size_units

        # Round down to lot_step so we never exceed intended risk (with float epsilon).
        steps = math.floor((raw_lots / self.config.lot_step) + 1e-9)
        rounded_lots = round(steps * self.config.lot_step, 8)
        clamped_lots = min(self.config.max_lots, rounded_lots)

        if clamped_lots < self.config.min_lots:
            return PositionSizeResult(
                lots=0.0,
                units=0,
                risk_amount=0.0,
                risk_percent=0.0,
                pip_value_per_unit=pv_unit,
            )

        units = int(round(clamped_lots * self.config.lot_size_units))
        actual_risk = units * stop_loss_pips * pv_unit
        actual_risk_pct = (actual_risk / self.balance) * 100.0 if self.balance > 0 else 0.0

        return PositionSizeResult(
            lots=clamped_lots,
            units=units,
            risk_amount=round(actual_risk, 4),
            risk_percent=round(actual_risk_pct, 4),
            pip_value_per_unit=pv_unit,
        )
