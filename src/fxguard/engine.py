"""Signal guardrails and dry-run simulated broker execution layer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from fxguard.candles import CandleAggregator
from fxguard.liquidity import LiquidityEngine, LiquidityUpdate
from fxguard.risk import RiskManager, pip_value_per_unit
from fxguard.sessions import MarketConditionFilter, TrendFilter
from fxguard.types import (
    ApprovedOrder,
    LiquidityHealth,
    LiquiditySweepEvent,
    RejectedSignal,
    SignalAction,
    SweepDirection,
    Tick,
    TradeSignal,
    normalize_symbol,
    pips_to_price,
    price_to_pips,
)


@dataclass(slots=True)
class Position:
    """Simulated open or closed FX position tracked by DryRunBroker."""

    position_id: str
    symbol: str
    side: SignalAction
    units: int
    lots: float
    entry_price: float
    entry_time: datetime
    stop_loss: float | None = None
    take_profit: float | None = None
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    close_price: float | None = None
    close_time: datetime | None = None
    close_reason: str | None = None
    strategy_id: str = "default"

    @property
    def is_open(self) -> bool:
        return self.close_time is None


@dataclass(frozen=True, slots=True)
class TradeLogEntry:
    """Immutable audit log entry for dry-run broker events."""

    timestamp: datetime
    event: str
    position_id: str
    symbol: str
    side: SignalAction
    lots: float
    price: float
    pnl: float = 0.0
    reason: str = ""


class DryRunBroker:
    """Simulated FX broker tracking positions, SL/TP hits, P&L, and trade logs."""

    def __init__(
        self,
        *,
        account_currency: str = "USD",
        break_even_trigger_pips: float | None = None,
        break_even_offset_pips: float = 0.0,
        trailing_stop_pips: float | None = None,
    ) -> None:
        self.account_currency = account_currency.strip().upper()
        self.break_even_trigger_pips = break_even_trigger_pips
        self.break_even_offset_pips = break_even_offset_pips
        self.trailing_stop_pips = trailing_stop_pips
        self._positions: dict[str, Position] = {}
        self._closed: list[Position] = []
        self._logs: list[TradeLogEntry] = []
        self._seq: int = 0

    @property
    def open_positions(self) -> tuple[Position, ...]:
        """Return all currently open positions."""
        return tuple(self._positions.values())

    @property
    def closed_positions(self) -> tuple[Position, ...]:
        """Return all closed positions."""
        return tuple(self._closed)

    @property
    def trade_logs(self) -> tuple[TradeLogEntry, ...]:
        """Return full chronological trade log."""
        return tuple(self._logs)

    @property
    def total_unrealized_pnl(self) -> float:
        """Sum of unrealized P&L across all open positions."""
        return sum(p.unrealized_pnl for p in self._positions.values())

    def open_position(self, order: ApprovedOrder, timestamp: datetime) -> Position:
        """Open a simulated position from an ApprovedOrder."""
        self._seq += 1
        pos_id = f"POS-{self._seq}"
        pos = Position(
            position_id=pos_id,
            symbol=order.signal.symbol,
            side=order.signal.action,
            units=order.units,
            lots=order.lots,
            entry_price=order.entry_price,
            entry_time=timestamp,
            stop_loss=order.stop_loss,
            take_profit=order.take_profit,
            strategy_id=order.signal.strategy_id,
        )
        self._positions[pos_id] = pos
        self._logs.append(
            TradeLogEntry(
                timestamp=timestamp,
                event="OPEN",
                position_id=pos_id,
                symbol=pos.symbol,
                side=pos.side,
                lots=pos.lots,
                price=pos.entry_price,
                reason=order.signal.strategy_id,
            )
        )
        return pos

    def on_tick(
        self,
        tick: Tick,
        *,
        quote_to_account_rate: float | None = None,
    ) -> list[Position]:
        """Update unrealized P&L and evaluate stop-loss / take-profit triggers."""
        closed_now: list[Position] = []
        for pos_id in list(self._positions.keys()):
            pos = self._positions[pos_id]
            if pos.symbol != tick.symbol:
                continue

            exit_price = tick.bid if pos.side == SignalAction.BUY else tick.ask
            hit_reason: str | None = None
            fill_price = exit_price

            if pos.side == SignalAction.BUY:
                if pos.stop_loss is not None and tick.bid <= pos.stop_loss:
                    hit_reason = "STOP_LOSS"
                    fill_price = pos.stop_loss
                elif pos.take_profit is not None and tick.bid >= pos.take_profit:
                    hit_reason = "TAKE_PROFIT"
                    fill_price = pos.take_profit
            else:
                if pos.stop_loss is not None and tick.ask >= pos.stop_loss:
                    hit_reason = "STOP_LOSS"
                    fill_price = pos.stop_loss
                elif pos.take_profit is not None and tick.ask <= pos.take_profit:
                    hit_reason = "TAKE_PROFIT"
                    fill_price = pos.take_profit

            if hit_reason is not None:
                self._close_position(
                    pos,
                    close_price=fill_price,
                    close_time=tick.timestamp,
                    reason=hit_reason,
                    quote_to_account_rate=quote_to_account_rate,
                )
                closed_now.append(pos)
            else:
                self._manage_dynamic_stop(pos, exit_price)
                pos.unrealized_pnl = self._compute_pnl(
                    pos, exit_price, quote_to_account_rate=quote_to_account_rate
                )

        return closed_now

    def _manage_dynamic_stop(self, pos: Position, mark_price: float) -> None:
        """Apply optional break-even and trailing stop protection strictly on live ticks."""
        favorable_pips = price_to_pips(
            pos.symbol,
            (mark_price - pos.entry_price)
            if pos.side == SignalAction.BUY
            else (pos.entry_price - mark_price),
        )
        if (
            self.break_even_trigger_pips is not None
            and favorable_pips >= self.break_even_trigger_pips
        ):
            offset = pips_to_price(pos.symbol, self.break_even_offset_pips)
            be_stop = (
                pos.entry_price + offset
                if pos.side == SignalAction.BUY
                else pos.entry_price - offset
            )
            if pos.side == SignalAction.BUY and (pos.stop_loss is None or be_stop > pos.stop_loss):
                pos.stop_loss = be_stop
            elif pos.side == SignalAction.SELL and (pos.stop_loss is None or be_stop < pos.stop_loss):
                pos.stop_loss = be_stop

        if self.trailing_stop_pips is not None and favorable_pips > 0:
            trail_dist = pips_to_price(pos.symbol, self.trailing_stop_pips)
            trail_stop = (
                mark_price - trail_dist
                if pos.side == SignalAction.BUY
                else mark_price + trail_dist
            )
            if pos.side == SignalAction.BUY and (pos.stop_loss is None or trail_stop > pos.stop_loss):
                pos.stop_loss = trail_stop
            elif pos.side == SignalAction.SELL and (
                pos.stop_loss is None or trail_stop < pos.stop_loss
            ):
                pos.stop_loss = trail_stop

    def close_symbol_positions(
        self,
        symbol: str,
        tick: Tick,
        *,
        reason: str = "SIGNAL_CLOSE",
        quote_to_account_rate: float | None = None,
    ) -> list[Position]:
        """Close all open positions for `symbol` at the current tick's exit price."""
        norm = normalize_symbol(symbol)
        closed_now: list[Position] = []
        for pos_id in list(self._positions.keys()):
            pos = self._positions[pos_id]
            if pos.symbol != norm:
                continue
            exit_price = tick.bid if pos.side == SignalAction.BUY else tick.ask
            self._close_position(
                pos,
                close_price=exit_price,
                close_time=tick.timestamp,
                reason=reason,
                quote_to_account_rate=quote_to_account_rate,
            )
            closed_now.append(pos)
        return closed_now

    def _close_position(
        self,
        pos: Position,
        *,
        close_price: float,
        close_time: datetime,
        reason: str,
        quote_to_account_rate: float | None = None,
    ) -> None:
        pnl = self._compute_pnl(pos, close_price, quote_to_account_rate=quote_to_account_rate)
        pos.unrealized_pnl = 0.0
        pos.realized_pnl = pnl
        pos.close_price = close_price
        pos.close_time = close_time
        pos.close_reason = reason
        self._positions.pop(pos.position_id, None)
        self._closed.append(pos)
        self._logs.append(
            TradeLogEntry(
                timestamp=close_time,
                event="CLOSE",
                position_id=pos.position_id,
                symbol=pos.symbol,
                side=pos.side,
                lots=pos.lots,
                price=close_price,
                pnl=pnl,
                reason=reason,
            )
        )

    def _compute_pnl(
        self,
        pos: Position,
        mark_price: float,
        *,
        quote_to_account_rate: float | None = None,
    ) -> float:
        diff = (
            (mark_price - pos.entry_price)
            if pos.side == SignalAction.BUY
            else (pos.entry_price - mark_price)
        )
        pips = price_to_pips(pos.symbol, diff)
        pv_unit = pip_value_per_unit(
            pos.symbol,
            mark_price,
            account_currency=self.account_currency,
            quote_to_account_rate=quote_to_account_rate,
        )
        return round(pips * pos.units * pv_unit, 4)


@dataclass(frozen=True, slots=True)
class TickProcessResult:
    """Summary of state updates produced by processing a single tick."""

    tick: Tick
    liquidity_health: LiquidityHealth
    closed_bar_update: LiquidityUpdate | None
    closed_positions: tuple[Position, ...]


class ExecutionEngine:
    """End-to-end signal guard, liquidity/risk gatekeeper, and dry-run executor."""

    def __init__(
        self,
        *,
        aggregator: CandleAggregator | None = None,
        liquidity: LiquidityEngine | None = None,
        market_filter: MarketConditionFilter | None = None,
        trend_filter: TrendFilter | None = None,
        risk_manager: RiskManager | None = None,
        broker: DryRunBroker | None = None,
        require_sweep: bool = False,
        sweep_max_age_seconds: float = 900.0,
        consume_sweeps: bool = True,
        allow_hedging: bool = False,
        auto_execute: bool = True,
    ) -> None:
        self.aggregator = aggregator or CandleAggregator()
        self.liquidity = liquidity or LiquidityEngine()
        self.market_filter = market_filter or MarketConditionFilter()
        self.trend_filter = trend_filter
        self.risk_manager = risk_manager or RiskManager(initial_balance=10_000.0)
        self.broker = broker or DryRunBroker(
            account_currency=self.risk_manager.config.account_currency
        )
        self.require_sweep = require_sweep
        self.sweep_max_age_seconds = sweep_max_age_seconds
        self.consume_sweeps = consume_sweeps
        self.allow_hedging = allow_hedging
        self.auto_execute = auto_execute

        self._last_tick: dict[str, Tick] = {}
        self._prev_tick: dict[str, Tick] = {}
        self._consumed_sweep_ids: set[str] = set()
        self._order_seq: int = 0

    def on_tick(
        self,
        tick: Tick,
        *,
        quote_to_account_rate: float | None = None,
    ) -> TickProcessResult:
        """Process a live or replayed tick through liquidity, candles, broker, and risk."""
        sym = tick.symbol
        if sym in self._last_tick:
            self._prev_tick[sym] = self._last_tick[sym]
        self._last_tick[sym] = tick

        health = self.liquidity.on_tick(tick)
        closed_bar = self.aggregator.on_tick(tick)
        if closed_bar is not None and self.trend_filter is not None:
            self.trend_filter.on_bar_close(closed_bar)
        bar_update = self.liquidity.on_bar_close(closed_bar) if closed_bar is not None else None

        closed_positions = self.broker.on_tick(
            tick, quote_to_account_rate=quote_to_account_rate
        )
        for pos in closed_positions:
            self.risk_manager.record_realized_pnl(pos.realized_pnl, tick.timestamp)

        self.risk_manager.update_portfolio_state(
            open_positions_count=len(self.broker.open_positions),
            unrealized_pnl=self.broker.total_unrealized_pnl,
            timestamp=tick.timestamp,
        )

        return TickProcessResult(
            tick=tick,
            liquidity_health=health,
            closed_bar_update=bar_update,
            closed_positions=tuple(closed_positions),
        )

    def submit_signal(
        self,
        signal: TradeSignal,
        *,
        quote_to_account_rate: float | None = None,
    ) -> ApprovedOrder | RejectedSignal:
        """Validate a strategy signal against all guards and execute in dry-run mode."""
        sym = signal.symbol
        last_tick = self._last_tick.get(sym)
        if last_tick is None:
            return RejectedSignal(
                signal=signal,
                reasons=(f"No market tick data available for {sym}",),
                timestamp=signal.timestamp,
            )

        if signal.action == SignalAction.CLOSE:
            closed = self.broker.close_symbol_positions(
                sym, last_tick, quote_to_account_rate=quote_to_account_rate
            )
            if not closed:
                return RejectedSignal(
                    signal=signal,
                    reasons=(f"No open positions to close for {sym}",),
                    timestamp=signal.timestamp,
                )
            for pos in closed:
                self.risk_manager.record_realized_pnl(pos.realized_pnl, signal.timestamp)
            self.risk_manager.update_portfolio_state(
                open_positions_count=len(self.broker.open_positions),
                unrealized_pnl=self.broker.total_unrealized_pnl,
                timestamp=signal.timestamp,
            )
            self._order_seq += 1
            return ApprovedOrder(
                order_id=f"ORD-{self._order_seq}",
                signal=signal,
                units=sum(p.units for p in closed),
                lots=round(sum(p.lots for p in closed), 8),
                entry_price=last_tick.bid if closed[0].side == SignalAction.BUY else last_tick.ask,
                stop_loss=None,
                take_profit=None,
                risk_amount=0.0,
                risk_percent=0.0,
            )

        reasons: list[str] = []

        # 1. Session, rollover, spread, spike, and execution liquidity guards
        health = self.liquidity.execution_monitor.current_health(sym)
        filter_res = self.market_filter.evaluate(
            last_tick,
            prev_tick=self._prev_tick.get(sym),
            liquidity_health=health,
        )
        if not filter_res.passed:
            reasons.extend(filter_res.reasons)

        # 1b. Optional closed-bar trend alignment guard
        if self.trend_filter is not None and not self.trend_filter.allows(sym, signal.action):
            reasons.append(f"Signal {signal.action.value} opposes closed-bar EMA trend")

        # 1c. Optional anti-hedging guard
        if not self.allow_hedging:
            opposite = SignalAction.SELL if signal.action == SignalAction.BUY else SignalAction.BUY
            if any(p.symbol == sym and p.side == opposite for p in self.broker.open_positions):
                reasons.append(f"Opposite {opposite.value} position already open for {sym}")

        # 2. Optional confirmed liquidity sweep requirement
        supporting_sweep: LiquiditySweepEvent | None = None
        if self.require_sweep:
            supporting_sweep = self._find_supporting_sweep(signal)
            if supporting_sweep is None:
                reasons.append(
                    f"No confirmed {'BULLISH' if signal.action == SignalAction.BUY else 'BEARISH'} "
                    f"liquidity sweep within {self.sweep_max_age_seconds:.0f}s"
                )

        # 3. Daily drawdown & open position caps
        risk_ok, risk_reasons = self.risk_manager.check_trade_allowed(signal.timestamp)
        if not risk_ok:
            reasons.extend(risk_reasons)

        # 4. Resolve entry, SL, and TP
        entry_price = last_tick.ask if signal.action == SignalAction.BUY else last_tick.bid
        sl_price, sl_pips, sl_err = self._resolve_stop_loss(signal, entry_price)
        if sl_err is not None:
            reasons.append(sl_err)

        tp_price = self._resolve_take_profit(signal, entry_price)

        if reasons:
            return RejectedSignal(
                signal=signal,
                reasons=tuple(reasons),
                timestamp=signal.timestamp,
            )

        assert sl_pips is not None
        sizing = self.risk_manager.calculate_position_size(
            sym,
            stop_loss_pips=sl_pips,
            current_price=entry_price,
            quote_to_account_rate=quote_to_account_rate,
        )
        if sizing.units <= 0:
            return RejectedSignal(
                signal=signal,
                reasons=("Calculated position size is below minimum lot size",),
                timestamp=signal.timestamp,
            )

        self._order_seq += 1
        order = ApprovedOrder(
            order_id=f"ORD-{self._order_seq}",
            signal=signal,
            units=sizing.units,
            lots=sizing.lots,
            entry_price=entry_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            risk_amount=sizing.risk_amount,
            risk_percent=sizing.risk_percent,
            supporting_sweep=supporting_sweep,
        )

        if self.auto_execute:
            if self.consume_sweeps and supporting_sweep is not None:
                self._consumed_sweep_ids.add(supporting_sweep.level.level_id)
            self.broker.open_position(order, signal.timestamp)
            self.risk_manager.update_portfolio_state(
                open_positions_count=len(self.broker.open_positions),
                unrealized_pnl=self.broker.total_unrealized_pnl,
                timestamp=signal.timestamp,
            )

        return order

    def _find_supporting_sweep(self, signal: TradeSignal) -> LiquiditySweepEvent | None:
        required_dir = (
            SweepDirection.BULLISH if signal.action == SignalAction.BUY else SweepDirection.BEARISH
        )
        sweeps = self.liquidity.recent_sweeps(signal.symbol)
        for sw in reversed(sweeps):
            if sw.direction != required_dir:
                continue
            if self.consume_sweeps and sw.level.level_id in self._consumed_sweep_ids:
                continue
            age = (signal.timestamp - sw.detected_at).total_seconds()
            if 0 <= age <= self.sweep_max_age_seconds:
                return sw
        return None

    def _resolve_stop_loss(
        self, signal: TradeSignal, entry_price: float
    ) -> tuple[float | None, float | None, str | None]:
        if signal.stop_loss_pips is not None:
            if signal.stop_loss_pips <= 0:
                return None, None, "stop_loss_pips must be > 0"
            dist = pips_to_price(signal.symbol, signal.stop_loss_pips)
            sl_price = entry_price - dist if signal.action == SignalAction.BUY else entry_price + dist
            return sl_price, signal.stop_loss_pips, None

        if signal.stop_loss_price is not None:
            if signal.action == SignalAction.BUY and signal.stop_loss_price >= entry_price:
                return None, None, "BUY stop_loss_price must be below entry price"
            if signal.action == SignalAction.SELL and signal.stop_loss_price <= entry_price:
                return None, None, "SELL stop_loss_price must be above entry price"
            sl_pips = abs(price_to_pips(signal.symbol, entry_price - signal.stop_loss_price))
            return signal.stop_loss_price, sl_pips, None

        return None, None, "Stop loss (stop_loss_pips or stop_loss_price) is required for sizing"

    def _resolve_take_profit(self, signal: TradeSignal, entry_price: float) -> float | None:
        if signal.take_profit_price is not None:
            return signal.take_profit_price
        if signal.take_profit_pips is not None and signal.take_profit_pips > 0:
            dist = pips_to_price(signal.symbol, signal.take_profit_pips)
            return entry_price + dist if signal.action == SignalAction.BUY else entry_price - dist
        return None
