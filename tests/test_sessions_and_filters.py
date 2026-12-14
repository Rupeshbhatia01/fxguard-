"""Tests for UTC FX session detection, rollover windows, and market condition filters."""

from __future__ import annotations

from datetime import datetime, timezone

from fxguard import (
    Candle,
    FXSession,
    LiquidityHealth,
    MarketConditionFilter,
    NewsBlackoutWindow,
    SignalAction,
    Tick,
    Timeframe,
    TrendFilter,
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


def test_news_blackout_and_trend_filter() -> None:
    news_start = datetime(2026, 1, 5, 13, 25, tzinfo=timezone.utc)
    news_end = datetime(2026, 1, 5, 13, 40, tzinfo=timezone.utc)
    filt = MarketConditionFilter(
        allowed_sessions=(FXSession.LONDON, FXSession.NEW_YORK),
        news_blackouts=(NewsBlackoutWindow(news_start, news_end, label="US CPI"),),
    )
    t_news = Tick("EURUSD", datetime(2026, 1, 5, 13, 30, tzinfo=timezone.utc), 1.1000, 1.1001)
    res_news = filt.evaluate(t_news)
    assert res_news.passed is False
    assert any("US CPI" in r for r in res_news.reasons)

    tf = TrendFilter(fast_period=2, slow_period=4)
    for i, price in enumerate([1.1050, 1.1040, 1.1020, 1.1000, 1.0980]):
        tf.on_bar_close(
            Candle(
                symbol="EURUSD",
                timeframe=Timeframe.M5,
                start_time=datetime(2026, 1, 5, 8, i * 5, tzinfo=timezone.utc),
                end_time=datetime(2026, 1, 5, 8, (i + 1) * 5, tzinfo=timezone.utc),
                open=price,
                high=price,
                low=price,
                close=price,
                tick_volume=1,
                volume=1.0,
                min_spread_pips=1.0,
                max_spread_pips=1.0,
                avg_spread_pips=1.0,
                is_closed=True,
                bar_index=i,
            )
        )
    assert tf.is_ready("EURUSD") is True
    assert tf.allows("EURUSD", SignalAction.SELL) is True
    assert tf.allows("EURUSD", SignalAction.BUY) is False
