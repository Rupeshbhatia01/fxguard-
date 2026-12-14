"""Integration tests for ExecutionEngine, liquidity sweep gating, and DryRunBroker."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from fxguard import (
    ApprovedOrder,
    CandleAggregator,
    DryRunBroker,
    ExecutionEngine,
    ExecutionLiquidityMonitor,
    FXSession,
    LiquidityEngine,
    MarketConditionFilter,
    RejectedSignal,
    RiskConfig,
    RiskManager,
    SignalAction,
    Tick,
    Timeframe,
    TradeSignal,
)


def _feed_bar_ticks(
    engine: ExecutionEngine,
    start: datetime,
    high: float,
    low: float,
    close: float,
    *,
    spread: float = 0.0001,
) -> None:
    """Feed ticks inside a 1-minute bar so the bar captures high, low, and close."""
    prices = [(high + low) * 0.5, high, low, close]
    for idx, p in enumerate(prices):
        ts = start + timedelta(seconds=idx * 10)
        engine.on_tick(Tick("EURUSD", ts, round(p - spread * 0.5, 6), round(p + spread * 0.5, 6)))


def test_execution_engine_sweep_gating_and_dry_run_tp_hit() -> None:
    monitor = ExecutionLiquidityMonitor(min_ticks_per_minute=2.0, max_spread_ratio=3.0)
    liq = LiquidityEngine(
        left_bars=1,
        right_bars=1,
        track_pdh_pdl=False,
        track_session_levels=False,
        execution_monitor=monitor,
    )
    engine = ExecutionEngine(
        aggregator=CandleAggregator(Timeframe.M1),
        liquidity=liq,
        market_filter=MarketConditionFilter(
            allowed_sessions=(FXSession.LONDON, FXSession.NEW_YORK),
            max_spread_pips=2.0,
        ),
        risk_manager=RiskManager(10_000.0, RiskConfig(risk_per_trade_percent=1.0)),
        broker=DryRunBroker(account_currency="USD"),
        require_sweep=True,
        sweep_max_age_seconds=300.0,
    )

    t0 = datetime(2026, 1, 5, 9, 0, 0, tzinfo=timezone.utc)
    # Bar 0, Bar 1 (swing low 1.0960), Bar 2 (confirms swing low at bar 1)
    _feed_bar_ticks(engine, t0, 1.1010, 1.0990, 1.1000)
    _feed_bar_ticks(engine, t0 + timedelta(minutes=1), 1.1005, 1.0960, 1.0980)
    _feed_bar_ticks(engine, t0 + timedelta(minutes=2), 1.1000, 1.0975, 1.0990)

    # Before sweep: BUY signal must be rejected
    sig_early = TradeSignal(
        symbol="EURUSD",
        action=SignalAction.BUY,
        timestamp=t0 + timedelta(minutes=2, seconds=50),
        stop_loss_pips=15.0,
        take_profit_pips=30.0,
    )
    rej = engine.submit_signal(sig_early)
    assert isinstance(rej, RejectedSignal)
    assert any("sweep" in r.lower() for r in rej.reasons)

    # Bar 3 sweeps 1.0960 (low=1.0952) and closes above (1.0975); Bar 4 open closes Bar 3!
    _feed_bar_ticks(engine, t0 + timedelta(minutes=3), 1.0985, 1.0952, 1.0975)
    t_bar4 = t0 + timedelta(minutes=4, seconds=5)
    res = engine.on_tick(Tick("EURUSD", t_bar4, 1.0975, 1.0976))
    assert res.closed_bar_update is not None
    assert len(res.closed_bar_update.sweeps) == 1

    # Now BUY signal is approved and executed in DryRunBroker
    sig_ok = TradeSignal(
        symbol="EURUSD",
        action=SignalAction.BUY,
        timestamp=t_bar4,
        stop_loss_pips=20.0,
        take_profit_pips=40.0,
        strategy_id="sweep_reversal",
    )
    approved = engine.submit_signal(sig_ok)
    assert isinstance(approved, ApprovedOrder)
    assert approved.supporting_sweep is not None
    assert approved.lots == pytest.approx(0.50)
    assert len(engine.broker.open_positions) == 1

    # Price rallies 40+ pips -> hits Take Profit (+$200)
    tp_tick = Tick("EURUSD", t_bar4 + timedelta(seconds=30), 1.1020, 1.1021)
    tp_res = engine.on_tick(tp_tick)
    assert len(tp_res.closed_positions) == 1
    closed = tp_res.closed_positions[0]
    assert closed.close_reason == "TAKE_PROFIT"
    assert closed.realized_pnl == pytest.approx(200.0)
    assert engine.risk_manager.balance == pytest.approx(10_200.0)
    assert len(engine.broker.trade_logs) == 2


def test_execution_engine_rejects_thin_liquidity_and_close_signal() -> None:
    monitor = ExecutionLiquidityMonitor(min_ticks_per_minute=30.0)
    engine = ExecutionEngine(
        liquidity=LiquidityEngine(execution_monitor=monitor),
        market_filter=MarketConditionFilter(allowed_sessions=None, block_thin_liquidity=True),
        require_sweep=False,
    )
    t0 = datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc)
    # Only 1 tick -> ticks_per_minute = 1.0 < 30.0 -> thin liquidity
    engine.on_tick(Tick("EURUSD", t0, 1.1000, 1.1001))

    rej = engine.submit_signal(
        TradeSignal("EURUSD", SignalAction.BUY, t0, stop_loss_pips=10.0)
    )
    assert isinstance(rej, RejectedSignal)
    assert any("thin liquidity" in r.lower() for r in rej.reasons)

    # CLOSE with no open positions is also rejected cleanly
    rej_close = engine.submit_signal(TradeSignal("EURUSD", SignalAction.CLOSE, t0))
    assert isinstance(rej_close, RejectedSignal)


def test_break_even_protection_and_anti_hedging() -> None:
    broker = DryRunBroker(
        account_currency="USD",
        break_even_trigger_pips=10.0,
        break_even_offset_pips=1.0,
    )
    engine = ExecutionEngine(
        market_filter=MarketConditionFilter(allowed_sessions=None, block_thin_liquidity=False),
        broker=broker,
        require_sweep=False,
        allow_hedging=False,
    )
    t0 = datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc)
    engine.on_tick(Tick("EURUSD", t0, 1.1000, 1.1001))

    order = engine.submit_signal(
        TradeSignal("EURUSD", SignalAction.BUY, t0, stop_loss_pips=10.0, take_profit_pips=30.0)
    )
    assert isinstance(order, ApprovedOrder)

    # Opposite SELL signal while BUY is open is rejected when allow_hedging=False
    rej_hedge = engine.submit_signal(
        TradeSignal("EURUSD", SignalAction.SELL, t0, stop_loss_pips=10.0)
    )
    assert isinstance(rej_hedge, RejectedSignal)
    assert any("opposite" in r.lower() for r in rej_hedge.reasons)

    # Price moves +12 pips -> SL moves to break-even + 1 pip (1.1002)
    engine.on_tick(Tick("EURUSD", t0 + timedelta(seconds=10), 1.1013, 1.1014))
    pos = engine.broker.open_positions[0]
    assert pos.stop_loss == pytest.approx(1.1002)

    # Price pulls back to 1.1001 -> closes at +1 pip profit instead of -10 pip loss
    res_be = engine.on_tick(Tick("EURUSD", t0 + timedelta(seconds=20), 1.1001, 1.1002))
    assert len(res_be.closed_positions) == 1
    assert res_be.closed_positions[0].realized_pnl > 0
