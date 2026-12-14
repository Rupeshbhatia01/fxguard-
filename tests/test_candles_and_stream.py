"""Tests for tick ingestion, mock/replay/WebSocket streams, and candle aggregation."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from fxguard import (
    CandleAggregator,
    MockTickStream,
    PriceSource,
    ReconnectPolicy,
    ReplayTickStream,
    Tick,
    TickIngestor,
    Timeframe,
    WebSocketTickStream,
)


def test_mock_tick_stream_deterministic() -> None:
    s1 = list(MockTickStream("EUR/USD", count=20, seed=123))
    s2 = list(MockTickStream("EURUSD", count=20, seed=123))
    assert len(s1) == 20
    assert s1 == s2
    assert all(t.symbol == "EURUSD" and t.ask > t.bid for t in s1)


def test_tick_ingestor_filters_stale_and_out_of_order() -> None:
    base = datetime(2026, 1, 5, 10, 0, 0, tzinfo=timezone.utc)
    now = base + timedelta(seconds=10)
    ingestor = TickIngestor(
        max_staleness_seconds=15.0,
        allow_out_of_order_seconds=1.0,
        clock=lambda: now,
    )

    t_valid = Tick("EURUSD", base + timedelta(seconds=5), 1.1000, 1.1001)
    t_stale = Tick("EURUSD", base - timedelta(seconds=10), 1.1000, 1.1001)
    t_ooo = Tick("EURUSD", base + timedelta(seconds=2), 1.1000, 1.1001)

    assert ingestor.ingest(t_valid) is not None
    assert ingestor.ingest(t_stale) is None
    assert ingestor.ingest(t_ooo) is None

    stats = ingestor.stats("EURUSD")
    assert stats.accepted == 1
    assert stats.dropped_stale == 1
    assert stats.dropped_out_of_order == 1


def test_candle_aggregator_forming_vs_closed_and_rollover() -> None:
    agg = CandleAggregator(Timeframe.M1, price_source=PriceSource.MID)
    t0 = datetime(2026, 1, 5, 10, 0, 5, tzinfo=timezone.utc)

    assert agg.on_tick(Tick("EURUSD", t0, 1.1000, 1.1002, volume=2.0)) is None
    forming = agg.forming_bar("EURUSD")
    assert forming is not None
    assert forming.is_closed is False
    assert forming.open == pytest.approx(1.1001)

    # Second tick in same minute updates forming bar
    assert agg.on_tick(Tick("EURUSD", t0 + timedelta(seconds=20), 1.1010, 1.1014, volume=3.0)) is None
    forming = agg.forming_bar("EURUSD")
    assert forming is not None
    assert forming.high == pytest.approx(1.1012)
    assert forming.tick_volume == 2
    assert forming.volume == pytest.approx(5.0)
    assert forming.min_spread_pips == pytest.approx(2.0)
    assert forming.max_spread_pips == pytest.approx(4.0)

    # Tick in next minute closes bar 0 and opens bar 1
    closed = agg.on_tick(Tick("EURUSD", t0 + timedelta(seconds=60), 1.0995, 1.0997, volume=1.0))
    assert closed is not None
    assert closed.is_closed is True
    assert closed.bar_index == 0
    assert closed.open == pytest.approx(1.1001)
    assert closed.high == pytest.approx(1.1012)
    assert closed.close == pytest.approx(1.1012)
    assert closed.tick_volume == 2

    new_forming = agg.forming_bar("EURUSD")
    assert new_forming is not None
    assert new_forming.is_closed is False
    assert new_forming.bar_index == 1

    flushed = agg.flush("EURUSD")
    assert len(flushed) == 1
    assert flushed[0].is_closed is True
    assert agg.forming_bar("EURUSD") is None


def test_replay_and_websocket_reconnect_async() -> None:
    class _FlakyWS(WebSocketTickStream):
        def __init__(self) -> None:
            super().__init__(
                reconnect_policy=ReconnectPolicy(
                    initial_delay_seconds=0.001,
                    max_delay_seconds=0.002,
                    max_retries=2,
                )
            )
            self._attempts = 0

        async def _connect_and_read(self):
            self._attempts += 1
            if self._attempts == 1:
                raise ConnectionError("Simulated drop")
            yield {"s": "EURUSD", "b": 1.1000, "a": 1.1002}

        def parse_message(self, raw: object) -> Tick | None:
            d = raw  # type: ignore[assignment]
            return Tick(
                symbol=d["s"],
                timestamp=datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc),
                bid=d["b"],
                ask=d["a"],
            )

    async def _run() -> list[Tick]:
        ws = _FlakyWS()
        out = [t async for t in ws.stream()]
        assert ws.reconnect_attempts == 1
        return out

    ticks = asyncio.run(_run())
    assert len(ticks) == 1

    # Also verify ReplayTickStream async iteration
    replay = ReplayTickStream(ticks)

    async def _collect_replay() -> list[Tick]:
        return [t async for t in replay.stream_async()]

    assert asyncio.run(_collect_replay()) == ticks
