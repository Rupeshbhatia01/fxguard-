"""Time-aligned OHLC candle aggregation with explicit forming vs. closed state."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from fxguard.types import (
    Candle,
    PriceSource,
    Tick,
    Timeframe,
    ensure_utc,
    normalize_symbol,
)


def align_timestamp(ts: datetime, timeframe: Timeframe) -> datetime:
    """Align a UTC timestamp down to the start of its timeframe bucket."""
    utc_ts = ensure_utc(ts)
    sec = timeframe.seconds
    epoch_sec = int(utc_ts.timestamp())
    aligned_sec = (epoch_sec // sec) * sec
    return datetime.fromtimestamp(aligned_sec, tz=timezone.utc)


@dataclass(slots=True)
class _FormingBarState:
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
    spread_sum_pips: float
    bar_index: int

    def update(self, price: float, spread_pips: float, volume: float) -> None:
        if price > self.high:
            self.high = price
        if price < self.low:
            self.low = price
        self.close = price
        self.tick_volume += 1
        self.volume += volume
        if spread_pips < self.min_spread_pips:
            self.min_spread_pips = spread_pips
        if spread_pips > self.max_spread_pips:
            self.max_spread_pips = spread_pips
        self.spread_sum_pips += spread_pips

    def to_candle(self, *, is_closed: bool) -> Candle:
        avg_spread = self.spread_sum_pips / self.tick_volume if self.tick_volume > 0 else 0.0
        return Candle(
            symbol=self.symbol,
            timeframe=self.timeframe,
            start_time=self.start_time,
            end_time=self.end_time,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            tick_volume=self.tick_volume,
            volume=self.volume,
            min_spread_pips=self.min_spread_pips,
            max_spread_pips=self.max_spread_pips,
            avg_spread_pips=avg_spread,
            is_closed=is_closed,
            bar_index=self.bar_index,
        )


class CandleAggregator:
    """Aggregates normalized ticks into time-aligned OHLC candles.

    Downstream modules should only consume closed candles (`is_closed=True`)
    returned by `on_tick` / `flush` for structural or swing decisions.
    """

    def __init__(
        self,
        timeframe: Timeframe = Timeframe.M5,
        *,
        price_source: PriceSource = PriceSource.MID,
    ) -> None:
        self.timeframe = timeframe
        self.price_source = price_source
        self._forming: dict[str, _FormingBarState] = {}
        self._next_index: dict[str, int] = {}
        self._closed_history: dict[str, list[Candle]] = {}

    def forming_bar(self, symbol: str) -> Candle | None:
        """Return the current in-progress forming bar (`is_closed=False`), if any."""
        norm = normalize_symbol(symbol)
        state = self._forming.get(norm)
        return state.to_candle(is_closed=False) if state is not None else None

    def closed_bars(self, symbol: str) -> tuple[Candle, ...]:
        """Return all closed bars observed so far for the given symbol."""
        norm = normalize_symbol(symbol)
        return tuple(self._closed_history.get(norm, ()))

    def on_tick(self, tick: Tick) -> Candle | None:
        """Process a tick and return a newly closed Candle if a bar rollover occurred."""
        symbol = tick.symbol
        bucket_start = align_timestamp(tick.timestamp, self.timeframe)
        bucket_end = bucket_start + timedelta(seconds=self.timeframe.seconds)
        price = tick.price_for(self.price_source)
        spread_pips = tick.spread_pips

        state = self._forming.get(symbol)
        closed_candle: Candle | None = None

        if state is None:
            idx = self._next_index.get(symbol, 0)
            self._forming[symbol] = self._new_state(
                symbol, bucket_start, bucket_end, price, spread_pips, tick.volume, idx
            )
            return None

        if tick.timestamp < state.start_time:
            # Out-of-order tick belonging to an already-closed historical bar; ignore.
            return None

        if bucket_start > state.start_time:
            closed_candle = state.to_candle(is_closed=True)
            self._closed_history.setdefault(symbol, []).append(closed_candle)
            next_idx = state.bar_index + 1
            self._next_index[symbol] = next_idx
            self._forming[symbol] = self._new_state(
                symbol, bucket_start, bucket_end, price, spread_pips, tick.volume, next_idx
            )
            return closed_candle

        state.update(price, spread_pips, tick.volume)
        return None

    def flush(self, symbol: str | None = None) -> list[Candle]:
        """Force-close and emit any in-progress forming bars (e.g. at end of replay)."""
        symbols = [normalize_symbol(symbol)] if symbol is not None else list(self._forming.keys())
        flushed: list[Candle] = []
        for sym in symbols:
            state = self._forming.pop(sym, None)
            if state is not None:
                closed = state.to_candle(is_closed=True)
                self._closed_history.setdefault(sym, []).append(closed)
                self._next_index[sym] = state.bar_index + 1
                flushed.append(closed)
        return flushed

    def _new_state(
        self,
        symbol: str,
        start_time: datetime,
        end_time: datetime,
        price: float,
        spread_pips: float,
        volume: float,
        bar_index: int,
    ) -> _FormingBarState:
        return _FormingBarState(
            symbol=symbol,
            timeframe=self.timeframe,
            start_time=start_time,
            end_time=end_time,
            open=price,
            high=price,
            low=price,
            close=price,
            tick_volume=1,
            volume=volume,
            min_spread_pips=spread_pips,
            max_spread_pips=spread_pips,
            spread_sum_pips=spread_pips,
            bar_index=bar_index,
        )
