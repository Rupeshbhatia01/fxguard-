"""Tick ingestion, mock/replay streams, and async WebSocket stream interfaces."""

from __future__ import annotations

import asyncio
import random
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from fxguard.types import Tick, ensure_utc, normalize_symbol, pip_size


@dataclass(slots=True)
class StreamStats:
    """Operational counters for tick ingestion and stream health."""

    accepted: int = 0
    dropped_out_of_order: int = 0
    dropped_stale: int = 0
    reconnects: int = 0
    last_tick_time: datetime | None = None


class TickIngestor:
    """Validates, normalizes, and filters live or replayed ticks per symbol."""

    def __init__(
        self,
        *,
        max_staleness_seconds: float | None = None,
        allow_out_of_order_seconds: float = 0.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if allow_out_of_order_seconds < 0:
            raise ValueError("allow_out_of_order_seconds must be >= 0")
        self.max_staleness_seconds = max_staleness_seconds
        self.allow_out_of_order_seconds = allow_out_of_order_seconds
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._last_timestamp: dict[str, datetime] = {}
        self._stats: dict[str, StreamStats] = {}

    def stats(self, symbol: str) -> StreamStats:
        """Return ingestion statistics for a symbol."""
        norm = normalize_symbol(symbol)
        return self._stats.setdefault(norm, StreamStats())

    def record_reconnect(self, symbol: str) -> None:
        """Increment reconnect counter for a symbol."""
        self.stats(symbol).reconnects += 1

    def ingest(self, tick: Tick) -> Tick | None:
        """Validate a tick against staleness and ordering rules.

        Returns the tick if accepted, or None if dropped.
        """
        st = self.stats(tick.symbol)
        now = ensure_utc(self._clock())

        if self.max_staleness_seconds is not None:
            age = (now - tick.timestamp).total_seconds()
            if age > self.max_staleness_seconds:
                st.dropped_stale += 1
                return None

        last_ts = self._last_timestamp.get(tick.symbol)
        if last_ts is not None:
            lag = (last_ts - tick.timestamp).total_seconds()
            if lag > self.allow_out_of_order_seconds:
                st.dropped_out_of_order += 1
                return None

        if last_ts is None or tick.timestamp > last_ts:
            self._last_timestamp[tick.symbol] = tick.timestamp

        st.accepted += 1
        st.last_tick_time = self._last_timestamp[tick.symbol]
        return tick


class TickStream(ABC):
    """Abstract interface for synchronous and asynchronous FX tick streams."""

    @abstractmethod
    def __iter__(self) -> Iterator[Tick]:
        """Iterate over ticks synchronously."""

    async def stream_async(self) -> AsyncIterator[Tick]:
        """Iterate over ticks asynchronously."""
        for tick in self:
            yield tick
            await asyncio.sleep(0)


class ReplayTickStream(TickStream):
    """Deterministic tick stream replaying an in-memory sequence or iterable."""

    def __init__(self, ticks: Iterable[Tick]) -> None:
        self._ticks = list(ticks)

    def __iter__(self) -> Iterator[Tick]:
        return iter(self._ticks)


class MockTickStream(TickStream):
    """Synthetic FX tick generator for offline testing and dry-run simulation."""

    def __init__(
        self,
        symbol: str = "EURUSD",
        *,
        start_time: datetime | None = None,
        initial_mid: float = 1.1000,
        count: int = 200,
        interval_seconds: float = 1.0,
        spread_pips: float = 1.2,
        volatility_pips: float = 0.8,
        seed: int | None = 42,
    ) -> None:
        self.symbol = normalize_symbol(symbol)
        self.start_time = ensure_utc(start_time or datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc))
        self.initial_mid = initial_mid
        self.count = count
        self.interval_seconds = interval_seconds
        self.spread_pips = spread_pips
        self.volatility_pips = volatility_pips
        self.seed = seed

    def __iter__(self) -> Iterator[Tick]:
        rng = random.Random(self.seed)
        pip = pip_size(self.symbol)
        mid = self.initial_mid
        current_time = self.start_time
        half_spread = (self.spread_pips * pip) * 0.5

        for _ in range(self.count):
            step_pips = rng.gauss(0.0, self.volatility_pips)
            mid = max(pip * 10, mid + step_pips * pip)
            bid = round(mid - half_spread, 6)
            ask = round(mid + half_spread, 6)
            yield Tick(
                symbol=self.symbol,
                timestamp=current_time,
                bid=bid,
                ask=ask,
                volume=round(rng.uniform(0.5, 5.0), 2),
            )
            current_time = current_time + timedelta(seconds=self.interval_seconds)


@dataclass(slots=True)
class ReconnectPolicy:
    """Exponential backoff configuration for WebSocket tick streams."""

    initial_delay_seconds: float = 0.5
    max_delay_seconds: float = 30.0
    backoff_multiplier: float = 2.0
    max_retries: int | None = 5


class WebSocketTickStream(ABC):
    """Async WebSocket tick stream base class with automatic reconnect & backoff.

    Subclasses implement `_connect_and_read()` to yield raw messages and
    `parse_message(raw)` to convert them into `Tick` instances.
    """

    def __init__(
        self,
        *,
        reconnect_policy: ReconnectPolicy | None = None,
        ingestor: TickIngestor | None = None,
    ) -> None:
        self.reconnect_policy = reconnect_policy or ReconnectPolicy()
        self.ingestor = ingestor or TickIngestor()
        self.reconnect_attempts: int = 0
        self.is_connected: bool = False

    @abstractmethod
    async def _connect_and_read(self) -> AsyncIterator[object]:
        """Connect to the WebSocket endpoint and yield raw messages."""
        if False:  # pragma: no cover
            yield None

    @abstractmethod
    def parse_message(self, raw: object) -> Tick | None:
        """Parse a raw WebSocket payload into a Tick, or None for heartbeats."""

    async def stream(self) -> AsyncIterator[Tick]:
        """Yield validated ticks with automatic reconnect on connection errors."""
        delay = self.reconnect_policy.initial_delay_seconds
        retries = 0

        while True:
            try:
                self.is_connected = True
                async for raw in self._connect_and_read():
                    tick = self.parse_message(raw)
                    if tick is None:
                        continue
                    accepted = self.ingestor.ingest(tick)
                    if accepted is not None:
                        yield accepted
                self.is_connected = False
                return
            except asyncio.CancelledError:
                self.is_connected = False
                raise
            except Exception:
                self.is_connected = False
                retries += 1
                self.reconnect_attempts += 1
                if (
                    self.reconnect_policy.max_retries is not None
                    and retries > self.reconnect_policy.max_retries
                ):
                    raise
                await asyncio.sleep(delay)
                delay = min(
                    delay * self.reconnect_policy.backoff_multiplier,
                    self.reconnect_policy.max_delay_seconds,
                )
