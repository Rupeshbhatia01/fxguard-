# `fxguard`

A clean, modular, strictly typed Python library for real-time Foreign Exchange (FX) market data normalization, **non-repainting** liquidity & sweep detection, session/spread guardrails, risk/position sizing, and dry-run execution.

---

## Core Design Principles

### Strict Non-Repainting / Zero-Lookahead Guarantee
Many backtesting and trading tools suffer from lookahead bias when detecting swing highs/lows (`high[i] > high[i+1]`), causing historical signals to repaint or appear earlier than they could ever be known in live trading.

`fxguard` enforces zero lookahead at both the API and algorithmic levels:
- **Closed-Bar Boundary:** `LiquidityEngine.on_bar_close(bar)` rejects any in-progress/forming candle (`is_closed=False`).
- **Delayed Pivot Confirmation (`N` Closed Bars):** A candidate swing high or swing low at bar index `p` is **only** evaluated and emitted once `N` (`right_bars`) subsequent **closed** bars (`p + 1` through `p + N`) have completed.
- **Causal Sweeps & Clustering:** Equal Highs/Lows (`EQH`/`EQL`) cluster *only* already-confirmed swings, and `LiquiditySweepEvent` alerts only trigger against levels confirmed strictly *before* the evaluated bar.

---

## Architecture Overview

```text
TickStream (Mock / Replay / WebSocket)
   │
   ▼
TickIngestor (staleness + out-of-order filtering)
   │
   ├──► ExecutionLiquidityMonitor (ticks/min + rolling spread ratio)
   │
   ├──► CandleAggregator (time-aligned OHLC; forming vs. closed bars)
   │         │ (on bar close)
   │         ▼
   │    LiquidityEngine (N-bar swings, EQH/EQL, PDH/PDL, Session H/L, Sweeps)
   │
   └──► DryRunBroker (SL/TP monitoring, unrealized/realized P&L, trade logs)
             ▲
             │
        ExecutionEngine ◄── TradeSignal (BUY / SELL / CLOSE)
          ├── MarketConditionFilter (UTC sessions, rollover, spread, spikes)
          ├── Sweep Alignment Guard (optional)
          └── RiskManager (pip values, lot sizing, daily drawdown & position caps)
```

---

## Liquidity Concepts Explained

- **Buy-Side Liquidity (BSL):** Resting buy-stop orders above Swing Highs, Equal Highs (`EQH`), Previous Day High (`PDH`), and completed Session Highs.
- **Sell-Side Liquidity (SSL):** Resting sell-stop orders below Swing Lows, Equal Lows (`EQL`), Previous Day Low (`PDL`), and completed Session Lows.
- **Equal Highs / Lows (`EQH` / `EQL`):** Clusters of already-confirmed swing points within `eq_tolerance_pips` (e.g. `2.0` pips) where retail stops tend to concentrate.
- **Liquidity Sweep (`LiquiditySweepEvent`):** Occurs when price wicks beyond a confirmed liquidity level and closes back inside within `sweep_reclaim_bars` (`M` closed bars), signaling a potential stop-run reversal (`BULLISH` on SSL sweep, `BEARISH` on BSL sweep).
- **Execution Liquidity Health (`LiquidityHealth`):** Scores market depth/activity using tick arrival rate (`ticks_per_minute`) and live spread relative to a rolling baseline spread, flagging thin or illiquid conditions.

---

## Quickstart

```python
from datetime import datetime, timezone
from fxguard import (
    CandleAggregator,
    ExecutionEngine,
    FXSession,
    LiquidityEngine,
    MarketConditionFilter,
    MockTickStream,
    RiskConfig,
    RiskManager,
    SignalAction,
    Timeframe,
    TradeSignal,
)

engine = ExecutionEngine(
    aggregator=CandleAggregator(Timeframe.M1),
    liquidity=LiquidityEngine(left_bars=2, right_bars=2, eq_tolerance_pips=2.0),
    market_filter=MarketConditionFilter(
        allowed_sessions=(FXSession.LONDON, FXSession.NEW_YORK),
        max_spread_pips=2.0,
        block_rollover=True,
    ),
    risk_manager=RiskManager(
        initial_balance=10_000.0,
        config=RiskConfig(
            risk_per_trade_percent=1.0,
            max_daily_loss_percent=3.0,
            max_open_positions=3,
        ),
    ),
    require_sweep=False,
)

stream = MockTickStream(
    "EURUSD",
    start_time=datetime(2026, 1, 5, 13, 0, tzinfo=timezone.utc),  # London/NY overlap
    count=120,
    interval_seconds=1.0,
)

for tick in stream:
    result = engine.on_tick(tick)
    if result.closed_bar_update and result.closed_bar_update.sweeps:
        print("Sweep detected:", result.closed_bar_update.sweeps)

signal = TradeSignal(
    symbol="EURUSD",
    action=SignalAction.BUY,
    timestamp=datetime(2026, 1, 5, 13, 2, tzinfo=timezone.utc),
    stop_loss_pips=15.0,
    take_profit_pips=30.0,
)
decision = engine.submit_signal(signal)
print(decision)
```

---

## Configuration Options

- **`LiquidityEngine`**:
  - `left_bars` / `right_bars` (`N`): Closed bars required before/after a pivot to confirm a swing.
  - `eq_tolerance_pips`: Max pip distance to cluster confirmed swings into `EQH`/`EQL`.
  - `sweep_reclaim_bars` (`M`): Max closed bars allowed for price to reclaim inside a swept level before marking it `BROKEN`.
  - `track_pdh_pdl`, `track_session_levels`: Enable UTC Previous Day and Session High/Low tracking.
- **`MarketConditionFilter`**:
  - `allowed_sessions`: Tuple of allowed `FXSession` values (`SYDNEY`, `TOKYO`, `LONDON`, `NEW_YORK`).
  - `block_rollover`, `rollover_start_utc`, `rollover_end_utc`: Daily rollover blackout window (default `21:55`–`22:10` UTC).
  - `max_spread_pips`, `max_tick_jump_pips`, `block_thin_liquidity`: Execution quality guards.
- **`RiskConfig`**:
  - `risk_per_trade_percent` or `fixed_risk_amount`: Per-trade risk budget.
  - `max_daily_loss_percent` / `max_daily_loss_amount`: Daily drawdown halt threshold (tracks realized + unrealized P&L).
  - `max_open_positions`: Concurrent position cap.
  - `lot_size_units`, `min_lots`, `max_lots`, `lot_step`: Broker lot rounding constraints.

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest -v
```
