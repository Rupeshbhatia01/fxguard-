"""Tests for Vercel serverless API simulation helper."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.index import run_simulation


def test_vercel_mock_simulation_returns_summary() -> None:
    res = run_simulation(
        {
            "symbol": "EURUSD",
            "source": "mock",
            "timeframe": "5m",
            "sl_pips": 15,
            "tp_pips": 30,
        }
    )
    assert res["symbol"] == "EURUSD"
    assert res["source"] == "mock"
    assert res["closed_bars"] > 0
    assert "final_balance" in res
