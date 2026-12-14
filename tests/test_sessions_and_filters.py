"""Tests for UTC FX session detection, rollover windows, and market condition filters."""

from __future__ import annotations

from datetime import datetime, timezone

from fxguard import (
    FXSession,
    LiquidityHealth,
    MarketConditionFilter,
    Tick,
    active_sessions_at,
    is_overlap_session,
    is_rollover_window,
)


def test_session_detection_and_overlaps() -> None:
    tokyo_only = datetime(2026, 1, 5, 6, 30, tzinfo=timezone.utc)
    assert active_sessions_at(tokyo_only) == (FXSession.TOKYO,)
    assert is_overlap_session(tokyo_only) is False

    london_ny_overlap = datetime(2026, 1, 5, 13, 30, tzinfo=timezone.utc)
    sessions = active_sessions_at(london_ny_overlap)
    assert FXSession.LONDON in sessions
    assert FXSession.NEW_YORK in sessions
    assert is_overlap_session(london_ny_overlap) is True


def test_rollover_window() -> None:
    assert is_rollover_window(datetime(2026, 1, 5, 22, 0, tzinfo=timezone.utc)) is True
    assert is_rollover_window(datetime(2026, 1, 5, 14, 0, tzinfo=timezone.utc)) is False


def test_market_condition_filter_rejections() -> None:
    filt = MarketConditionFilter(
        allowed_sessions=(FXSession.LONDON, FXSession.NEW_YORK),
        block_rollover=True,
        max_spread_pips=2.0,
        max_tick_jump_pips=15.0,
        block_thin_liquidity=True,
    )

    # Valid London tick
    t_ok = Tick("EURUSD", datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc), 1.1000, 1.1001)
    res_ok = filt.evaluate(t_ok)
    assert res_ok.passed is True

    # Rollover + disallowed session + wide spread + tick jump + thin liquidity
    t_bad = Tick("EURUSD", datetime(2026, 1, 5, 22, 0, tzinfo=timezone.utc), 1.1050, 1.1055)
    thin = LiquidityHealth(
        symbol="EURUSD",
        timestamp=t_bad.timestamp,
        score=0.2,
        ticks_per_minute=2.0,
        current_spread_pips=5.0,
        baseline_spread_pips=1.0,
        spread_ratio=5.0,
        is_thin=True,
        reason="Low tick rate",
    )
    res_bad = filt.evaluate(t_bad, prev_tick=t_ok, liquidity_health=thin)
    assert res_bad.passed is False
    assert len(res_bad.reasons) >= 4
