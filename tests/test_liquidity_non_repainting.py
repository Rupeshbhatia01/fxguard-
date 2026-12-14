"""Tests for non-repainting swing confirmation, EQH/EQL, PDH/PDL, sweeps, and zero lookahead."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from fxguard import (
    Candle,
    ExecutionLiquidityMonitor,
    LiquidityEngine,
    LiquidityKind,
    LiquidityStatus,
    SweepDirection,
    Tick,
    Timeframe,
)


def _make_bar(
    idx: int,
    high: float,
    low: float,
    close: float | None = None,
    *,
    start: datetime | None = None,
    symbol: str = "EURUSD",
    tf: Timeframe = Timeframe.M5,
    is_closed: bool = True,
) -> Candle:
    base = start or datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc) + timedelta(
        seconds=idx * tf.seconds
    )
    mid = (high + low) * 0.5
    return Candle(
        symbol=symbol,
        timeframe=tf,
        start_time=base,
        end_time=base + timedelta(seconds=tf.seconds),
        open=mid,
        high=high,
        low=low,
        close=close if close is not None else mid,
        tick_volume=10,
        volume=10.0,
        min_spread_pips=1.0,
        max_spread_pips=1.5,
        avg_spread_pips=1.2,
        is_closed=is_closed,
        bar_index=idx,
    )


def test_rejects_unclosed_forming_candle() -> None:
    engine = LiquidityEngine(left_bars=2, right_bars=2)
    forming = _make_bar(0, 1.1050, 1.1000, is_closed=False)
    with pytest.raises(ValueError, match="closed candle"):
        engine.on_bar_close(forming)


def test_swing_confirmation_delay_n_closed_bars() -> None:
    # N = 2 right bars required to confirm a pivot at index p=2.
    engine = LiquidityEngine(
        left_bars=2, right_bars=2, track_pdh_pdl=False, track_session_levels=False
    )
    highs = [1.1010, 1.1020, 1.1050, 1.1030, 1.1025]
    lows = [1.0990, 1.1000, 1.1010, 1.1005, 1.1000]

    updates = []
    for i, (h, l) in enumerate(zip(highs, lows)):
        updates.append(engine.on_bar_close(_make_bar(i, h, l)))

    # Bars 0, 1, 2 (pivot), and 3 (only 1 bar after pivot) must NOT emit the swing high.
    for i in range(4):
        assert updates[i].new_levels == ()

    # Bar 4 (p + 2) closes -> pivot at index 2 is now confirmed!
    assert len(updates[4].new_levels) == 1
    lvl = updates[4].new_levels[0]
    assert lvl.kind == LiquidityKind.SWING_HIGH
    assert lvl.price == pytest.approx(1.1050)
    assert lvl.pivot_index == 2
    assert lvl.confirmed_index == 4


def test_zero_lookahead_streaming_vs_batch_prefix_equivalence() -> None:
    """Prove zero lookahead: prefix [0..k] produces identical events to full stream [0..M] up to k."""
    bars = [
        _make_bar(0, 1.1010, 1.0990, 1.1000),
        _make_bar(1, 1.1020, 1.1000, 1.1015),
        _make_bar(2, 1.1050, 1.1010, 1.1020),  # Swing high candidate
        _make_bar(3, 1.1030, 1.1005, 1.1015),
        _make_bar(4, 1.1025, 1.1000, 1.1010),  # Confirms swing high at 2
        _make_bar(5, 1.1020, 1.0980, 1.0990),  # Swing low candidate
        _make_bar(6, 1.1015, 1.0990, 1.1005),
        _make_bar(7, 1.1030, 1.0995, 1.1025),  # Confirms swing low at 5
        _make_bar(8, 1.1058, 1.1020, 1.1040),  # Sweeps swing high 1.1050 and closes below!
        _make_bar(9, 1.1045, 1.1010, 1.1020),
    ]

    full_engine = LiquidityEngine(left_bars=2, right_bars=2)
    full_updates = [full_engine.on_bar_close(b) for b in bars]

    # For every prefix k, running a fresh engine on bars[:k+1] must match full_updates[:k+1].
    for k in range(len(bars)):
        prefix_engine = LiquidityEngine(left_bars=2, right_bars=2)
        prefix_updates = [prefix_engine.on_bar_close(b) for b in bars[: k + 1]]
        assert prefix_updates == full_updates[: k + 1]


def test_eqh_clustering_and_sweep_detection() -> None:
    engine = LiquidityEngine(
        left_bars=1,
        right_bars=1,
        eq_tolerance_pips=2.0,
        sweep_reclaim_bars=1,
        track_pdh_pdl=False,
        track_session_levels=False,
    )
    bars = [
        _make_bar(0, 1.1010, 1.0990, 1.1000),
        _make_bar(1, 1.1050, 1.1000, 1.1020),  # High 1 = 1.1050
        _make_bar(2, 1.1020, 1.0995, 1.1005),  # Confirms High 1
        _make_bar(3, 1.1049, 1.1000, 1.1020),  # High 2 = 1.1049 (within 1 pip -> EQH, unswept)
        _make_bar(4, 1.1025, 1.1000, 1.1010),  # Confirms High 2 -> triggers EQH at 1.1050
        _make_bar(5, 1.1060, 1.1015, 1.1040),  # Wicks above 1.1050 and closes below -> BEARISH sweep
    ]

    updates = [engine.on_bar_close(b) for b in bars]
    eqh_levels = [lvl for lvl in updates[4].new_levels if lvl.kind == LiquidityKind.EQH]
    assert len(eqh_levels) == 1
    assert eqh_levels[0].price == pytest.approx(1.1050)
    assert eqh_levels[0].touch_count == 2

    sweeps = updates[5].sweeps
    assert len(sweeps) == 1
    assert sweeps[0].direction == SweepDirection.BEARISH
    assert sweeps[0].level.kind == LiquidityKind.EQH
    assert sweeps[0].wick_beyond_pips == pytest.approx(10.0, abs=0.01)


def test_multi_bar_sweep_and_break_status() -> None:
    engine = LiquidityEngine(
        left_bars=1,
        right_bars=1,
        sweep_reclaim_bars=2,
        track_pdh_pdl=False,
        track_session_levels=False,
    )
    bars = [
        _make_bar(0, 1.1010, 1.0990, 1.1000),
        _make_bar(1, 1.1020, 1.0960, 1.0980),  # Swing low = 1.0960
        _make_bar(2, 1.1010, 1.0975, 1.0995),  # Confirms swing low at 1
        _make_bar(3, 1.0980, 1.0950, 1.0955),  # Breaches 1.0960 and closes below (bar 1 of 2)
        _make_bar(4, 1.0990, 1.0952, 1.0970),  # Reclaims above 1.0960 on bar 2 -> BULLISH sweep!
    ]
    updates = [engine.on_bar_close(b) for b in bars]
    assert updates[3].sweeps == ()
    assert len(updates[4].sweeps) == 1
    sw = updates[4].sweeps[0]
    assert sw.direction == SweepDirection.BULLISH
    assert sw.bars_to_reclaim == 2
    assert sw.level.status == LiquidityStatus.SWEPT


def test_pdh_pdl_and_session_levels_on_rollover() -> None:
    engine = LiquidityEngine(left_bars=2, right_bars=2, track_pdh_pdl=True, track_session_levels=True)

    # Bar in Tokyo session on Jan 5
    b0 = _make_bar(0, 1.1050, 1.0990, 1.1010, start=datetime(2026, 1, 5, 4, 0, tzinfo=timezone.utc))
    # Bar after Tokyo ends (10:00 UTC is London only) -> finalizes TOKYO_HIGH / TOKYO_LOW
    b1 = _make_bar(1, 1.1060, 1.1000, 1.1030, start=datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc))
    # Bar on Jan 6 -> finalizes PDH / PDL for Jan 5
    b2 = _make_bar(2, 1.1040, 1.1010, 1.1025, start=datetime(2026, 1, 6, 8, 0, tzinfo=timezone.utc))

    u0 = engine.on_bar_close(b0)
    assert u0.new_levels == ()

    u1 = engine.on_bar_close(b1)
    kinds1 = {lvl.kind for lvl in u1.new_levels}
    assert {LiquidityKind.SESSION_HIGH, LiquidityKind.SESSION_LOW} <= kinds1

    u2 = engine.on_bar_close(b2)
    pd_levels = {lvl.kind: lvl.price for lvl in u2.new_levels if lvl.kind in {LiquidityKind.PDH, LiquidityKind.PDL}}
    assert pd_levels[LiquidityKind.PDH] == pytest.approx(1.1060)
    assert pd_levels[LiquidityKind.PDL] == pytest.approx(1.0990)


def test_execution_liquidity_monitor_flags_thin_market() -> None:
    monitor = ExecutionLiquidityMonitor(
        rate_window_seconds=60.0,
        min_ticks_per_minute=5.0,
        max_spread_ratio=2.0,
    )
    t0 = datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc)
    # Feed 6 normal ticks with 1.0 pip spread inside 10s -> healthy
    health = None
    for i in range(6):
        health = monitor.on_tick(Tick("EURUSD", t0 + timedelta(seconds=i), 1.1000, 1.1001))
    assert health is not None
    assert health.is_thin is False

    # Wide spread spike (4.0 pips vs 1.0 pip baseline) -> thin
    spike_health = monitor.on_tick(Tick("EURUSD", t0 + timedelta(seconds=10), 1.1000, 1.1004))
    assert spike_health.is_thin is True
    assert spike_health.spread_ratio >= 2.0
