"""Core data types, enums, and FX symbol/pip utilities for fxguard."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def ensure_utc(dt: datetime) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def normalize_symbol(symbol: str) -> str:
    """Normalize an FX symbol such as 'EUR/USD' or 'eur_usd' to 'EURUSD'."""
    cleaned = symbol.strip().upper().replace("/", "").replace("_", "").replace("-", "")
    if len(cleaned) != 6 or not cleaned.isalpha():
        raise ValueError(f"Invalid FX symbol: {symbol!r}. Expected 6-letter pair like 'EURUSD'.")
    return cleaned


def split_symbol(symbol: str) -> tuple[str, str]:
    """Split a normalized or formatted FX symbol into (base_currency, quote_currency)."""
    norm = normalize_symbol(symbol)
    return norm[:3], norm[3:]


def pip_size(symbol: str) -> float:
    """Return the standard pip size for an FX pair (0.01 for JPY quote pairs, else 0.0001)."""
    _, quote = split_symbol(symbol)
    return 0.01 if quote == "JPY" else 0.0001


def price_to_pips(symbol: str, price_diff: float) -> float:
    """Convert a raw price difference into pips for the given FX symbol."""
    return price_diff / pip_size(symbol)


def pips_to_price(symbol: str, pips: float) -> float:
    """Convert a pip distance into a raw price difference for the given FX symbol."""
    return pips * pip_size(symbol)


class Timeframe(str, Enum):
    """Supported candle aggregation timeframes."""

    S15 = "15s"
    S30 = "30s"
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    M30 = "30m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

    @property
    def seconds(self) -> int:
        """Return the duration of the timeframe in seconds."""
        mapping = {
            Timeframe.S15: 15,
            Timeframe.S30: 30,
            Timeframe.M1: 60,
            Timeframe.M5: 300,
            Timeframe.M15: 900,
            Timeframe.M30: 1800,
            Timeframe.H1: 3600,
            Timeframe.H4: 14400,
            Timeframe.D1: 86400,
        }
        return mapping[self]


class PriceSource(str, Enum):
    """Price quote side used to construct OHLC candles."""

    MID = "mid"
    BID = "bid"
    ASK = "ask"


@dataclass(frozen=True, slots=True)
class Tick:
    """Normalized FX market tick with bid/ask quotes."""

    symbol: str
    timestamp: datetime
    bid: float
    ask: float
    volume: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        object.__setattr__(self, "timestamp", ensure_utc(self.timestamp))
        if self.bid <= 0 or self.ask <= 0:
            raise ValueError(f"Bid and ask must be positive, got bid={self.bid}, ask={self.ask}")
        if self.ask < self.bid:
            raise ValueError(f"Ask ({self.ask}) cannot be less than bid ({self.bid})")
        if self.volume < 0:
            raise ValueError(f"Volume cannot be negative, got {self.volume}")

    @property
    def mid(self) -> float:
        """Midpoint price."""
        return (self.bid + self.ask) * 0.5

    @property
    def spread(self) -> float:
        """Raw bid-ask spread."""
        return self.ask - self.bid

    @property
    def spread_pips(self) -> float:
        """Bid-ask spread expressed in pips."""
        return price_to_pips(self.symbol, self.spread)

    def price_for(self, source: PriceSource) -> float:
        """Return bid, ask, or mid price according to source."""
        if source == PriceSource.BID:
            return self.bid
        if source == PriceSource.ASK:
            return self.ask
        return self.mid


@dataclass(frozen=True, slots=True)
class Candle:
    """Time-aligned OHLC bar with explicit forming vs. closed state."""

    symbol: str
    timeframe: Timeframe
    start_time: datetime
    end_time: datetime
    open: float
    high: float
    low: float
    close: float
    tick_volume: int
    volume: float
    min_spread_pips: float
    max_spread_pips: float
    avg_spread_pips: float
    is_closed: bool
    bar_index: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        object.__setattr__(self, "start_time", ensure_utc(self.start_time))
        object.__setattr__(self, "end_time", ensure_utc(self.end_time))


class LiquiditySide(str, Enum):
    """Side of resting market liquidity."""

    BUY_SIDE = "BUY_SIDE"  # Resting stops above highs (BSL)
    SELL_SIDE = "SELL_SIDE"  # Resting stops below lows (SSL)


class LiquidityKind(str, Enum):
    """Classification of a liquidity pool."""

    SWING_HIGH = "SWING_HIGH"
    SWING_LOW = "SWING_LOW"
    EQH = "EQH"
    EQL = "EQL"
    PDH = "PDH"
    PDL = "PDL"
    SESSION_HIGH = "SESSION_HIGH"
    SESSION_LOW = "SESSION_LOW"


class LiquidityStatus(str, Enum):
    """Lifecycle status of a confirmed liquidity level."""

    ACTIVE = "ACTIVE"
    SWEPT = "SWEPT"
    BROKEN = "BROKEN"
    EXPIRED = "EXPIRED"


class SweepDirection(str, Enum):
    """Directional bias of a liquidity sweep."""

    BULLISH = "BULLISH"  # Swept sell-side liquidity (low) and reclaimed above
    BEARISH = "BEARISH"  # Swept buy-side liquidity (high) and reclaimed below


@dataclass(frozen=True, slots=True)
class LiquidityLevel:
    """A confirmed, non-repainting resting liquidity level."""

    level_id: str
    symbol: str
    side: LiquiditySide
    kind: LiquidityKind
    price: float
    pivot_time: datetime
    pivot_index: int
    confirmed_time: datetime
    confirmed_index: int
    status: LiquidityStatus = LiquidityStatus.ACTIVE
    touch_count: int = 1
    label: str = ""


@dataclass(frozen=True, slots=True)
class LiquiditySweepEvent:
    """Alert emitted when price sweeps an already-confirmed liquidity level."""

    symbol: str
    level: LiquidityLevel
    direction: SweepDirection
    sweep_price: float
    close_price: float
    wick_beyond_pips: float
    detected_at: datetime
    bar_index: int
    bars_to_reclaim: int = 1


@dataclass(frozen=True, slots=True)
class LiquidityHealth:
    """Real-time execution liquidity health score based on tick rate and spread."""

    symbol: str
    timestamp: datetime
    score: float
    ticks_per_minute: float
    current_spread_pips: float
    baseline_spread_pips: float
    spread_ratio: float
    is_thin: bool
    reason: str | None = None


class FXSession(str, Enum):
    """Major FX trading sessions in UTC."""

    SYDNEY = "SYDNEY"
    TOKYO = "TOKYO"
    LONDON = "LONDON"
    NEW_YORK = "NEW_YORK"
    OFF_HOURS = "OFF_HOURS"


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Result of evaluating market condition and session filters."""

    passed: bool
    reasons: tuple[str, ...] = ()
    active_sessions: tuple[FXSession, ...] = ()
    in_rollover: bool = False


class SignalAction(str, Enum):
    """Supported strategy signal actions."""

    BUY = "BUY"
    SELL = "SELL"
    CLOSE = "CLOSE"


@dataclass(frozen=True, slots=True)
class TradeSignal:
    """Incoming strategy signal submitted to the execution engine."""

    symbol: str
    action: SignalAction
    timestamp: datetime
    stop_loss_pips: float | None = None
    take_profit_pips: float | None = None
    stop_loss_price: float | None = None
    take_profit_price: float | None = None
    strategy_id: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "symbol", normalize_symbol(self.symbol))
        object.__setattr__(self, "timestamp", ensure_utc(self.timestamp))


@dataclass(frozen=True, slots=True)
class ApprovedOrder:
    """Order approved by all liquidity, session, spread, and risk guards."""

    order_id: str
    signal: TradeSignal
    units: int
    lots: float
    entry_price: float
    stop_loss: float | None
    take_profit: float | None
    risk_amount: float
    risk_percent: float
    supporting_sweep: LiquiditySweepEvent | None = None


@dataclass(frozen=True, slots=True)
class RejectedSignal:
    """Signal rejected by one or more guards with explicit reasons."""

    signal: TradeSignal
    reasons: tuple[str, ...]
    timestamp: datetime
