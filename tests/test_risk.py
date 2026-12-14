"""Tests for pip conventions, position sizing, and daily drawdown / position limits."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from fxguard import RiskConfig, RiskManager, pip_size, pip_value_per_unit


def test_pip_size_and_pip_value_conventions() -> None:
    assert pip_size("EURUSD") == 0.0001
    assert pip_size("USDJPY") == 0.01

    assert pip_value_per_unit("EURUSD", 1.1000, account_currency="USD") == pytest.approx(0.0001)
    assert pip_value_per_unit("USDJPY", 150.00, account_currency="USD") == pytest.approx(0.01 / 150.0)
    assert pip_value_per_unit(
        "EURGBP", 0.8500, account_currency="USD", quote_to_account_rate=1.2500
    ) == pytest.approx(0.0001 * 1.25)


def test_position_sizing_eurusd_and_usdjpy() -> None:
    rm = RiskManager(
        initial_balance=10_000.0,
        config=RiskConfig(risk_per_trade_percent=1.0),
    )

    # $100 risk / (20 pips * $0.0001) = 50,000 units = 0.50 lots
    res_eur = rm.calculate_position_size("EURUSD", stop_loss_pips=20.0, current_price=1.1000)
    assert res_eur.lots == pytest.approx(0.50)
    assert res_eur.units == 50_000
    assert res_eur.risk_amount == pytest.approx(100.0)

    # USDJPY at 150.00: pip value = 0.01/150 -> $100 / (20 * 0.01/150) = 75,000 units = 0.75 lots
    res_jpy = rm.calculate_position_size("USDJPY", stop_loss_pips=20.0, current_price=150.00)
    assert res_jpy.lots == pytest.approx(0.75)
    assert res_jpy.units == 75_000
    assert res_jpy.risk_amount == pytest.approx(100.0)


def test_daily_drawdown_cap_and_utc_day_reset() -> None:
    rm = RiskManager(
        initial_balance=10_000.0,
        config=RiskConfig(max_daily_loss_percent=2.0, max_open_positions=2),
    )
    day1 = datetime(2026, 1, 5, 10, 0, tzinfo=timezone.utc)
    ok, _ = rm.check_trade_allowed(day1)
    assert ok is True

    # Lose $200 (2% of 10,000) -> blocked
    rm.record_realized_pnl(-200.0, day1)
    ok, reasons = rm.check_trade_allowed(day1 + timedelta(hours=1))
    assert ok is False
    assert any("drawdown" in r.lower() for r in reasons)

    # Next UTC day -> resets daily realized P&L
    day2 = datetime(2026, 1, 6, 8, 0, tzinfo=timezone.utc)
    ok, _ = rm.check_trade_allowed(day2)
    assert ok is True

    # Max open positions check
    rm.update_portfolio_state(open_positions_count=2, unrealized_pnl=0.0, timestamp=day2)
    ok, reasons = rm.check_trade_allowed(day2)
    assert ok is False
    assert any("positions" in r.lower() for r in reasons)
