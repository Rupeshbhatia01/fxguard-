"""FX session detection (UTC) and market condition filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

from fxguard.types import (
    Candle,
    FilterResult,
    FXSession,
    LiquidityHealth,
    SignalAction,
    Tick,
    ensure_utc,
    normalize_symbol,
    price_to_pips,
)


@dataclass(frozen=True, slots=True)
class SessionWindow:
    """UTC time window for an FX trading session."""

    session: FXSession
    start_utc: time
    end_utc: time

    def contains(self, utc_time: time) -> bool:
        """Return True if `utc_time` falls inside [start_utc, end_utc)."""
        if self.start_utc <= self.end_utc:
            return self.start_utc <= utc_time < self.end_utc
        # Overnight wrap (e.g. Sydney 21:00 - 06:00 UTC)
        return utc_time >= self.start_utc or utc_time < self.end_utc


DEFAULT_SESSION_WINDOWS: tuple[SessionWindow, ...] = (
    SessionWindow(FXSession.SYDNEY, time(21, 0), time(6, 0)),
    SessionWindow(FXSession.TOKYO, time(0, 0), time(9, 0)),
    SessionWindow(FXSession.LONDON, time(7, 0), time(16, 0)),
    SessionWindow(FXSession.NEW_YORK, time(12, 0), time(21, 0)),
)


def active_sessions_at(
    ts: datetime,
    windows: tuple[SessionWindow, ...] = DEFAULT_SESSION_WINDOWS,
) -> tuple[FXSession, ...]:
    """Return all active FX sessions at the given timestamp (UTC)."""
    utc_dt = ensure_utc(ts)
    t = utc_dt.timetz().replace(tzinfo=None)
    active = tuple(w.session for w in windows if w.contains(t))
    return active if active else (FXSession.OFF_HOURS,)


def is_overlap_session(
    ts: datetime,
    windows: tuple[SessionWindow, ...] = DEFAULT_SESSION_WINDOWS,
) -> bool:
    """Return True if two or more major FX sessions overlap at `ts`."""
    active = active_sessions_at(ts, windows)
    return len([s for s in active if s != FXSession.OFF_HOURS]) >= 2


def is_rollover_window(
    ts: datetime,
    *,
    start_utc: time = time(21, 55),
    end_utc: time = time(22, 10),
) -> bool:
    """Return True if `ts` falls inside the daily FX rollover/illiquid window."""
    utc_dt = ensure_utc(ts)
    t = utc_dt.timetz().replace(tzinfo=None)
    if start_utc <= end_utc:
        return start_utc <= t < end_utc
    return t >= start_utc or t < end_utc


@dataclass(frozen=True, slots=True)
class NewsBlackoutWindow:
    """UTC time window around a scheduled high-impact news event (e.g. CPI, FOMC)."""

    start_utc: datetime
    end_utc: datetime
    label: str = "High-Impact News"

    def __post_init__(self) -> None:
        object.__setattr__(self, "start_utc", ensure_utc(self.start_utc))
        object.__setattr__(self, "end_utc", ensure_utc(self.end_utc))
        if self.end_utc <= self.start_utc:
            raise ValueError("NewsBlackoutWindow end_utc must be after start_utc")

    def contains(self, ts: datetime) -> bool:
        utc_ts = ensure_utc(ts)
        return self.start_utc <= utc_ts < self.end_utc


class TrendFilter:
    """Causal, closed-bar dual-EMA trend bias filter (zero lookahead)."""

    def __init__(self, *, fast_period: int = 20, slow_period: int = 50) -> None:
        if fast_period < 1 or slow_period <= fast_period:
            raise ValueError("Require 1 <= fast_period < slow_period")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self._fast_k = 2.0 / (fast_period + 1)
        self._slow_k = 2.0 / (slow_period + 1)
        self._fast_ema: dict[str, float] = {}
        self._slow_ema: dict[str, float] = {}
        self._bar_count: dict[str, int] = {}

    def on_bar_close(self, bar: Candle) -> None:
        """Update EMAs strictly from a closed candle."""
        if not bar.is_closed:
            raise ValueError("TrendFilter.on_bar_close requires a closed candle")
        sym = bar.symbol
        count = self._bar_count.get(sym, 0) + 1
        self._bar_count[sym] = count
        if sym not in self._fast_ema:
            self._fast_ema[sym] = bar.close
            self._slow_ema[sym] = bar.close
        else:
            self._fast_ema[sym] = bar.close * self._fast_k + self._fast_ema[sym] * (1.0 - self._fast_k)
            self._slow_ema[sym] = bar.close * self._slow_k + self._slow_ema[sym] * (1.0 - self._slow_k)

    def is_ready(self, symbol: str) -> bool:
        """Return True once at least `slow_period` closed bars have been processed."""
        return self._bar_count.get(normalize_symbol(symbol), 0) >= self.slow_period

    def allows(self, symbol: str, action: SignalAction) -> bool:
        """Return True if `action` aligns with the current closed-bar EMA trend (or not yet ready)."""
        sym = normalize_symbol(symbol)
        if not self.is_ready(sym):
            return True
        fast = self._fast_ema[sym]
        slow = self._slow_ema[sym]
        if action == SignalAction.BUY:
            return fast > slow
        if action == SignalAction.SELL:
            return fast < slow
        return True


class MarketConditionFilter:
    """Configurable guardrails for sessions, rollover, news, spread, spikes, and liquidity."""

    def __init__(
        self,
        *,
        allowed_sessions: tuple[FXSession, ...] | None = None,
        require_overlap: bool = False,
        block_rollover: bool = True,
        rollover_start_utc: time = time(21, 55),
        rollover_end_utc: time = time(22, 10),
        max_spread_pips: float | None = 3.0,
        max_tick_jump_pips: float | None = 25.0,
        block_thin_liquidity: bool = True,
        news_blackouts: tuple[NewsBlackoutWindow, ...] = (),
        session_windows: tuple[SessionWindow, ...] = DEFAULT_SESSION_WINDOWS,
    ) -> None:
        self.allowed_sessions = allowed_sessions
        self.require_overlap = require_overlap
        self.block_rollover = block_rollover
        self.rollover_start_utc = rollover_start_utc
        self.rollover_end_utc = rollover_end_utc
        self.max_spread_pips = max_spread_pips
        self.max_tick_jump_pips = max_tick_jump_pips
        self.block_thin_liquidity = block_thin_liquidity
        self.news_blackouts = news_blackouts
        self.session_windows = session_windows

    def evaluate(
        self,
        tick: Tick,
        *,
        prev_tick: Tick | None = None,
        liquidity_health: LiquidityHealth | None = None,
    ) -> FilterResult:
        """Evaluate all configured market condition guards for a tick."""
        reasons: list[str] = []
        active = active_sessions_at(tick.timestamp, self.session_windows)
        in_rollover = is_rollover_window(
            tick.timestamp,
            start_utc=self.rollover_start_utc,
            end_utc=self.rollover_end_utc,
        )

        if self.block_rollover and in_rollover:
            reasons.append("Market is in daily FX rollover window")

        for nb in self.news_blackouts:
            if nb.contains(tick.timestamp):
                reasons.append(f"News blackout active: {nb.label}")
                break

        if self.allowed_sessions is not None:
            if not any(s in self.allowed_sessions for s in active):
                allowed_str = ", ".join(s.value for s in self.allowed_sessions)
                active_str = ", ".join(s.value for s in active)
                reasons.append(f"Session [{active_str}] not in allowed [{allowed_str}]")

        if self.require_overlap and not is_overlap_session(tick.timestamp, self.session_windows):
            reasons.append("No major FX session overlap active")

        if self.max_spread_pips is not None and tick.spread_pips > self.max_spread_pips:
            reasons.append(
                f"Spread {tick.spread_pips:.2f} pips exceeds max {self.max_spread_pips:.2f} pips"
            )

        if (
            self.max_tick_jump_pips is not None
            and prev_tick is not None
            and prev_tick.symbol == tick.symbol
        ):
            jump_pips = abs(price_to_pips(tick.symbol, tick.mid - prev_tick.mid))
            if jump_pips > self.max_tick_jump_pips:
                reasons.append(
                    f"Abnormal tick jump {jump_pips:.2f} pips > max {self.max_tick_jump_pips:.2f} pips"
                )

        if self.block_thin_liquidity and liquidity_health is not None and liquidity_health.is_thin:
            detail = liquidity_health.reason or "Thin execution liquidity"
            reasons.append(f"Thin liquidity: {detail}")

        return FilterResult(
            passed=not reasons,
            reasons=tuple(reasons),
            active_sessions=active,
            in_rollover=in_rollover,
        )
