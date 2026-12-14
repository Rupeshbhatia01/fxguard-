"""Non-repainting liquidity identification, sweep detection, and execution liquidity health."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime

from fxguard.sessions import active_sessions_at
from fxguard.types import (
    Candle,
    FXSession,
    LiquidityHealth,
    LiquidityKind,
    LiquidityLevel,
    LiquiditySide,
    LiquidityStatus,
    LiquiditySweepEvent,
    SweepDirection,
    Tick,
    normalize_symbol,
    pips_to_price,
    price_to_pips,
)


@dataclass(frozen=True, slots=True)
class LiquidityUpdate:
    """Events emitted on a single closed bar without lookahead."""

    symbol: str
    bar: Candle
    new_levels: tuple[LiquidityLevel, ...] = ()
    sweeps: tuple[LiquiditySweepEvent, ...] = ()
    broken_levels: tuple[LiquidityLevel, ...] = ()


@dataclass(slots=True)
class _PendingBreach:
    level_id: str
    breach_bar_index: int
    extreme_price: float


@dataclass(slots=True)
class _DayAccumulator:
    day: date
    high: float
    low: float
    last_bar_time: datetime
    last_bar_index: int


@dataclass(slots=True)
class _SessionAccumulator:
    session: FXSession
    high: float
    low: float
    last_bar_time: datetime
    last_bar_index: int


@dataclass(slots=True)
class _SymbolLiquidityState:
    bars: list[Candle] = field(default_factory=list)
    levels: dict[str, LiquidityLevel] = field(default_factory=dict)
    pending_breaches: dict[str, _PendingBreach] = field(default_factory=dict)
    day_acc: _DayAccumulator | None = None
    session_accs: dict[FXSession, _SessionAccumulator] = field(default_factory=dict)
    level_seq: int = 0
    recent_sweeps: list[LiquiditySweepEvent] = field(default_factory=list)


class ExecutionLiquidityMonitor:
    """Scores real-time execution liquidity from tick arrival rate and spread vs. baseline."""

    def __init__(
        self,
        *,
        rate_window_seconds: float = 60.0,
        baseline_window_ticks: int = 100,
        min_ticks_per_minute: float = 10.0,
        max_spread_ratio: float = 2.5,
        max_absolute_spread_pips: float | None = None,
    ) -> None:
        self.rate_window_seconds = rate_window_seconds
        self.baseline_window_ticks = baseline_window_ticks
        self.min_ticks_per_minute = min_ticks_per_minute
        self.max_spread_ratio = max_spread_ratio
        self.max_absolute_spread_pips = max_absolute_spread_pips
        self._timestamps: dict[str, deque[datetime]] = {}
        self._spreads: dict[str, deque[float]] = {}
        self._last_health: dict[str, LiquidityHealth] = {}

    def on_tick(self, tick: Tick) -> LiquidityHealth:
        """Update execution liquidity metrics with a newly arrived tick."""
        sym = tick.symbol
        ts_queue = self._timestamps.setdefault(sym, deque())
        sp_queue = self._spreads.setdefault(sym, deque(maxlen=self.baseline_window_ticks))

        ts_queue.append(tick.timestamp)
        cutoff = tick.timestamp.timestamp() - self.rate_window_seconds
        while ts_queue and ts_queue[0].timestamp() < cutoff:
            ts_queue.popleft()

        current_spread = tick.spread_pips
        baseline_spread = sum(sp_queue) / len(sp_queue) if sp_queue else current_spread
        sp_queue.append(current_spread)

        ticks_per_min = len(ts_queue) * (60.0 / self.rate_window_seconds)
        spread_ratio = (current_spread / baseline_spread) if baseline_spread > 1e-9 else 1.0

        reasons: list[str] = []
        if ticks_per_min < self.min_ticks_per_minute:
            reasons.append(
                f"Low tick rate ({ticks_per_min:.1f}/min < {self.min_ticks_per_minute:.1f}/min)"
            )
        if spread_ratio > self.max_spread_ratio:
            reasons.append(
                f"Elevated spread ratio ({spread_ratio:.2f}x > {self.max_spread_ratio:.2f}x)"
            )
        if (
            self.max_absolute_spread_pips is not None
            and current_spread > self.max_absolute_spread_pips
        ):
            reasons.append(
                f"Spread {current_spread:.2f} pips > max {self.max_absolute_spread_pips:.2f} pips"
            )

        rate_score = min(1.0, ticks_per_min / max(self.min_ticks_per_minute * 2.0, 1e-9))
        spread_score = min(1.0, 1.0 / max(spread_ratio, 1.0))
        score = round(0.5 * rate_score + 0.5 * spread_score, 4)

        health = LiquidityHealth(
            symbol=sym,
            timestamp=tick.timestamp,
            score=score,
            ticks_per_minute=ticks_per_min,
            current_spread_pips=current_spread,
            baseline_spread_pips=baseline_spread,
            spread_ratio=spread_ratio,
            is_thin=bool(reasons),
            reason="; ".join(reasons) if reasons else None,
        )
        self._last_health[sym] = health
        return health

    def current_health(self, symbol: str) -> LiquidityHealth | None:
        """Return the most recent LiquidityHealth snapshot for a symbol."""
        return self._last_health.get(normalize_symbol(symbol))


class LiquidityEngine:
    """Strict non-repainting liquidity pool & sweep detection engine.

    Swing highs/lows at index `p` are confirmed ONLY after `right_bars` (`N`)
    subsequent closed candles have completed. Unclosed/forming bars are rejected.
    """

    def __init__(
        self,
        *,
        left_bars: int = 3,
        right_bars: int = 3,
        eq_tolerance_pips: float = 2.0,
        eq_max_age_bars: int = 100,
        sweep_reclaim_bars: int = 1,
        min_sweep_wick_pips: float = 0.0,
        track_pdh_pdl: bool = True,
        track_session_levels: bool = True,
        tracked_sessions: tuple[FXSession, ...] = (
            FXSession.TOKYO,
            FXSession.LONDON,
            FXSession.NEW_YORK,
        ),
        execution_monitor: ExecutionLiquidityMonitor | None = None,
    ) -> None:
        if left_bars < 1 or right_bars < 1:
            raise ValueError("left_bars and right_bars must be >= 1")
        if eq_tolerance_pips < 0:
            raise ValueError("eq_tolerance_pips must be >= 0")
        if sweep_reclaim_bars < 1:
            raise ValueError("sweep_reclaim_bars must be >= 1")
        if min_sweep_wick_pips < 0:
            raise ValueError("min_sweep_wick_pips must be >= 0")

        self.left_bars = left_bars
        self.right_bars = right_bars
        self.eq_tolerance_pips = eq_tolerance_pips
        self.eq_max_age_bars = eq_max_age_bars
        self.sweep_reclaim_bars = sweep_reclaim_bars
        self.min_sweep_wick_pips = min_sweep_wick_pips
        self.track_pdh_pdl = track_pdh_pdl
        self.track_session_levels = track_session_levels
        self.tracked_sessions = tracked_sessions
        self.execution_monitor = execution_monitor or ExecutionLiquidityMonitor()
        self._states: dict[str, _SymbolLiquidityState] = {}

    def on_tick(self, tick: Tick) -> LiquidityHealth:
        """Update execution liquidity health from a live tick (never mutates swings)."""
        return self.execution_monitor.on_tick(tick)

    def active_levels(self, symbol: str) -> tuple[LiquidityLevel, ...]:
        """Return all currently ACTIVE confirmed liquidity levels for a symbol."""
        st = self._states.get(normalize_symbol(symbol))
        if st is None:
            return ()
        return tuple(
            lvl for lvl in st.levels.values() if lvl.status == LiquidityStatus.ACTIVE
        )

    def all_levels(self, symbol: str) -> tuple[LiquidityLevel, ...]:
        """Return all confirmed liquidity levels (active, swept, broken, expired)."""
        st = self._states.get(normalize_symbol(symbol))
        if st is None:
            return ()
        return tuple(st.levels.values())

    def recent_sweeps(self, symbol: str) -> tuple[LiquiditySweepEvent, ...]:
        """Return all sweep events detected so far for a symbol."""
        st = self._states.get(normalize_symbol(symbol))
        if st is None:
            return ()
        return tuple(st.recent_sweeps)

    def on_bar_close(self, bar: Candle) -> LiquidityUpdate:
        """Process a single closed candle in strict chronological order.

        Raises ValueError if `bar.is_closed` is False.
        """
        if not bar.is_closed:
            raise ValueError(
                "LiquidityEngine.on_bar_close requires a closed candle (is_closed=True)."
            )

        sym = bar.symbol
        st = self._states.setdefault(sym, _SymbolLiquidityState())
        st.bars.append(bar)

        new_levels: list[LiquidityLevel] = []
        sweeps: list[LiquiditySweepEvent] = []
        broken: list[LiquidityLevel] = []

        # 1. Evaluate sweeps/breaks ONLY against levels already confirmed BEFORE this bar.
        self._evaluate_sweeps(st, bar, sweeps, broken)

        # 2. Confirm any swing pivot at p = c - right_bars (strictly non-repainting).
        self._confirm_swings(st, bar, new_levels)

        # 3. Update time-based liquidity (PDH/PDL and Session High/Low) on period completion.
        if self.track_pdh_pdl:
            self._update_pdh_pdl(st, bar, new_levels)
        if self.track_session_levels:
            self._update_sessions(st, bar, new_levels)

        st.recent_sweeps.extend(sweeps)
        return LiquidityUpdate(
            symbol=sym,
            bar=bar,
            new_levels=tuple(new_levels),
            sweeps=tuple(sweeps),
            broken_levels=tuple(broken),
        )

    def _next_level_id(self, st: _SymbolLiquidityState, sym: str, kind: LiquidityKind) -> str:
        st.level_seq += 1
        return f"{sym}-{kind.value}-{st.level_seq}"

    def _evaluate_sweeps(
        self,
        st: _SymbolLiquidityState,
        bar: Candle,
        sweeps: list[LiquiditySweepEvent],
        broken: list[LiquidityLevel],
    ) -> None:
        active_ids = [
            lid for lid, lvl in st.levels.items() if lvl.status == LiquidityStatus.ACTIVE
        ]

        for lid in active_ids:
            lvl = st.levels[lid]
            # Strict causality guard: never evaluate a level confirmed on or after this bar.
            if lvl.confirmed_index >= bar.bar_index and lvl.confirmed_time >= bar.end_time:
                continue

            pending = st.pending_breaches.get(lid)

            if lvl.side == LiquiditySide.BUY_SIDE:
                breached = bar.high > lvl.price
                reclaimed = bar.close < lvl.price
                if pending is None:
                    if not breached:
                        continue
                    if reclaimed:
                        wick_pips = price_to_pips(bar.symbol, bar.high - lvl.price)
                        swept_lvl = self._set_status(st, lid, LiquidityStatus.SWEPT)
                        if wick_pips >= self.min_sweep_wick_pips:
                            sweeps.append(
                                LiquiditySweepEvent(
                                    symbol=bar.symbol,
                                    level=swept_lvl,
                                    direction=SweepDirection.BEARISH,
                                    sweep_price=bar.high,
                                    close_price=bar.close,
                                    wick_beyond_pips=wick_pips,
                                    detected_at=bar.end_time,
                                    bar_index=bar.bar_index,
                                    bars_to_reclaim=1,
                                )
                            )
                    elif self.sweep_reclaim_bars > 1:
                        st.pending_breaches[lid] = _PendingBreach(
                            level_id=lid,
                            breach_bar_index=bar.bar_index,
                            extreme_price=bar.high,
                        )
                    else:
                        broken_lvl = self._set_status(st, lid, LiquidityStatus.BROKEN)
                        broken.append(broken_lvl)
                else:
                    pending.extreme_price = max(pending.extreme_price, bar.high)
                    elapsed = bar.bar_index - pending.breach_bar_index + 1
                    if reclaimed and elapsed <= self.sweep_reclaim_bars:
                        st.pending_breaches.pop(lid, None)
                        wick_pips = price_to_pips(bar.symbol, pending.extreme_price - lvl.price)
                        swept_lvl = self._set_status(st, lid, LiquidityStatus.SWEPT)
                        if wick_pips >= self.min_sweep_wick_pips:
                            sweeps.append(
                                LiquiditySweepEvent(
                                    symbol=bar.symbol,
                                    level=swept_lvl,
                                    direction=SweepDirection.BEARISH,
                                    sweep_price=pending.extreme_price,
                                    close_price=bar.close,
                                    wick_beyond_pips=wick_pips,
                                    detected_at=bar.end_time,
                                    bar_index=bar.bar_index,
                                    bars_to_reclaim=elapsed,
                                )
                            )
                    elif elapsed >= self.sweep_reclaim_bars:
                        st.pending_breaches.pop(lid, None)
                        broken_lvl = self._set_status(st, lid, LiquidityStatus.BROKEN)
                        broken.append(broken_lvl)

            else:  # SELL_SIDE
                breached = bar.low < lvl.price
                reclaimed = bar.close > lvl.price
                if pending is None:
                    if not breached:
                        continue
                    if reclaimed:
                        wick_pips = price_to_pips(bar.symbol, lvl.price - bar.low)
                        swept_lvl = self._set_status(st, lid, LiquidityStatus.SWEPT)
                        if wick_pips >= self.min_sweep_wick_pips:
                            sweeps.append(
                                LiquiditySweepEvent(
                                    symbol=bar.symbol,
                                    level=swept_lvl,
                                    direction=SweepDirection.BULLISH,
                                    sweep_price=bar.low,
                                    close_price=bar.close,
                                    wick_beyond_pips=wick_pips,
                                    detected_at=bar.end_time,
                                    bar_index=bar.bar_index,
                                    bars_to_reclaim=1,
                                )
                            )
                    elif self.sweep_reclaim_bars > 1:
                        st.pending_breaches[lid] = _PendingBreach(
                            level_id=lid,
                            breach_bar_index=bar.bar_index,
                            extreme_price=bar.low,
                        )
                    else:
                        broken_lvl = self._set_status(st, lid, LiquidityStatus.BROKEN)
                        broken.append(broken_lvl)
                else:
                    pending.extreme_price = min(pending.extreme_price, bar.low)
                    elapsed = bar.bar_index - pending.breach_bar_index + 1
                    if reclaimed and elapsed <= self.sweep_reclaim_bars:
                        st.pending_breaches.pop(lid, None)
                        wick_pips = price_to_pips(bar.symbol, lvl.price - pending.extreme_price)
                        swept_lvl = self._set_status(st, lid, LiquidityStatus.SWEPT)
                        if wick_pips >= self.min_sweep_wick_pips:
                            sweeps.append(
                                LiquiditySweepEvent(
                                    symbol=bar.symbol,
                                    level=swept_lvl,
                                    direction=SweepDirection.BULLISH,
                                    sweep_price=pending.extreme_price,
                                    close_price=bar.close,
                                    wick_beyond_pips=wick_pips,
                                    detected_at=bar.end_time,
                                    bar_index=bar.bar_index,
                                    bars_to_reclaim=elapsed,
                                )
                            )
                    elif elapsed >= self.sweep_reclaim_bars:
                        st.pending_breaches.pop(lid, None)
                        broken_lvl = self._set_status(st, lid, LiquidityStatus.BROKEN)
                        broken.append(broken_lvl)

    def _confirm_swings(
        self,
        st: _SymbolLiquidityState,
        current_bar: Candle,
        new_levels: list[LiquidityLevel],
    ) -> None:
        c_idx = len(st.bars) - 1
        p_idx = c_idx - self.right_bars
        if p_idx < self.left_bars:
            return

        candidate = st.bars[p_idx]
        left_window = st.bars[p_idx - self.left_bars : p_idx]
        right_window = st.bars[p_idx + 1 : p_idx + self.right_bars + 1]

        is_swing_high = all(candidate.high > b.high for b in left_window) and all(
            candidate.high > b.high for b in right_window
        )
        is_swing_low = all(candidate.low < b.low for b in left_window) and all(
            candidate.low < b.low for b in right_window
        )

        if is_swing_high:
            sh = LiquidityLevel(
                level_id=self._next_level_id(st, current_bar.symbol, LiquidityKind.SWING_HIGH),
                symbol=current_bar.symbol,
                side=LiquiditySide.BUY_SIDE,
                kind=LiquidityKind.SWING_HIGH,
                price=candidate.high,
                pivot_time=candidate.start_time,
                pivot_index=candidate.bar_index,
                confirmed_time=current_bar.end_time,
                confirmed_index=current_bar.bar_index,
                status=LiquidityStatus.ACTIVE,
                touch_count=1,
            )
            st.levels[sh.level_id] = sh
            new_levels.append(sh)
            self._cluster_equal_level(st, sh, current_bar, new_levels)

        if is_swing_low:
            sl = LiquidityLevel(
                level_id=self._next_level_id(st, current_bar.symbol, LiquidityKind.SWING_LOW),
                symbol=current_bar.symbol,
                side=LiquiditySide.SELL_SIDE,
                kind=LiquidityKind.SWING_LOW,
                price=candidate.low,
                pivot_time=candidate.start_time,
                pivot_index=candidate.bar_index,
                confirmed_time=current_bar.end_time,
                confirmed_index=current_bar.bar_index,
                status=LiquidityStatus.ACTIVE,
                touch_count=1,
            )
            st.levels[sl.level_id] = sl
            new_levels.append(sl)
            self._cluster_equal_level(st, sl, current_bar, new_levels)

    def _cluster_equal_level(
        self,
        st: _SymbolLiquidityState,
        new_swing: LiquidityLevel,
        current_bar: Candle,
        new_levels: list[LiquidityLevel],
    ) -> None:
        tol_price = pips_to_price(current_bar.symbol, self.eq_tolerance_pips)
        if new_swing.side == LiquiditySide.BUY_SIDE:
            target_kinds = {LiquidityKind.SWING_HIGH, LiquidityKind.EQH}
            eq_kind = LiquidityKind.EQH
        else:
            target_kinds = {LiquidityKind.SWING_LOW, LiquidityKind.EQL}
            eq_kind = LiquidityKind.EQL

        matches = [
            lvl
            for lvl in st.levels.values()
            if lvl.level_id != new_swing.level_id
            and lvl.status == LiquidityStatus.ACTIVE
            and lvl.kind in target_kinds
            and (current_bar.bar_index - lvl.pivot_index) <= self.eq_max_age_bars
            and abs(lvl.price - new_swing.price) <= tol_price
        ]
        if not matches:
            return

        # Use the outer extreme of the cluster so a sweep genuinely clears all highs/lows.
        all_prices = [m.price for m in matches] + [new_swing.price]
        cluster_price = (
            max(all_prices) if new_swing.side == LiquiditySide.BUY_SIDE else min(all_prices)
        )
        total_touches = sum(m.touch_count for m in matches) + 1

        for m in matches:
            self._set_status(st, m.level_id, LiquidityStatus.EXPIRED)
        self._set_status(st, new_swing.level_id, LiquidityStatus.EXPIRED)

        eq_lvl = LiquidityLevel(
            level_id=self._next_level_id(st, current_bar.symbol, eq_kind),
            symbol=current_bar.symbol,
            side=new_swing.side,
            kind=eq_kind,
            price=cluster_price,
            pivot_time=new_swing.pivot_time,
            pivot_index=new_swing.pivot_index,
            confirmed_time=current_bar.end_time,
            confirmed_index=current_bar.bar_index,
            status=LiquidityStatus.ACTIVE,
            touch_count=total_touches,
            label=f"{eq_kind.value}({total_touches})",
        )
        st.levels[eq_lvl.level_id] = eq_lvl
        new_levels.append(eq_lvl)

    def _update_pdh_pdl(
        self,
        st: _SymbolLiquidityState,
        bar: Candle,
        new_levels: list[LiquidityLevel],
    ) -> None:
        bar_day = bar.start_time.date()
        if st.day_acc is None:
            st.day_acc = _DayAccumulator(
                day=bar_day,
                high=bar.high,
                low=bar.low,
                last_bar_time=bar.end_time,
                last_bar_index=bar.bar_index,
            )
            return

        if bar_day > st.day_acc.day:
            # Expire previous PDH/PDL levels
            for lid, lvl in list(st.levels.items()):
                if lvl.status == LiquidityStatus.ACTIVE and lvl.kind in {
                    LiquidityKind.PDH,
                    LiquidityKind.PDL,
                }:
                    self._set_status(st, lid, LiquidityStatus.EXPIRED)

            pdh = LiquidityLevel(
                level_id=self._next_level_id(st, bar.symbol, LiquidityKind.PDH),
                symbol=bar.symbol,
                side=LiquiditySide.BUY_SIDE,
                kind=LiquidityKind.PDH,
                price=st.day_acc.high,
                pivot_time=st.day_acc.last_bar_time,
                pivot_index=st.day_acc.last_bar_index,
                confirmed_time=bar.start_time,
                confirmed_index=bar.bar_index,
                status=LiquidityStatus.ACTIVE,
                label=f"PDH({st.day_acc.day.isoformat()})",
            )
            pdl = LiquidityLevel(
                level_id=self._next_level_id(st, bar.symbol, LiquidityKind.PDL),
                symbol=bar.symbol,
                side=LiquiditySide.SELL_SIDE,
                kind=LiquidityKind.PDL,
                price=st.day_acc.low,
                pivot_time=st.day_acc.last_bar_time,
                pivot_index=st.day_acc.last_bar_index,
                confirmed_time=bar.start_time,
                confirmed_index=bar.bar_index,
                status=LiquidityStatus.ACTIVE,
                label=f"PDL({st.day_acc.day.isoformat()})",
            )
            st.levels[pdh.level_id] = pdh
            st.levels[pdl.level_id] = pdl
            new_levels.extend((pdh, pdl))

            st.day_acc = _DayAccumulator(
                day=bar_day,
                high=bar.high,
                low=bar.low,
                last_bar_time=bar.end_time,
                last_bar_index=bar.bar_index,
            )
        else:
            st.day_acc.high = max(st.day_acc.high, bar.high)
            st.day_acc.low = min(st.day_acc.low, bar.low)
            st.day_acc.last_bar_time = bar.end_time
            st.day_acc.last_bar_index = bar.bar_index

    def _update_sessions(
        self,
        st: _SymbolLiquidityState,
        bar: Candle,
        new_levels: list[LiquidityLevel],
    ) -> None:
        current_sessions = set(active_sessions_at(bar.start_time)) & set(self.tracked_sessions)

        # Finalize any tracked session that has now ended.
        ended = [sess for sess in list(st.session_accs.keys()) if sess not in current_sessions]
        for sess in ended:
            acc = st.session_accs.pop(sess)
            for lid, lvl in list(st.levels.items()):
                if (
                    lvl.status == LiquidityStatus.ACTIVE
                    and lvl.kind in {LiquidityKind.SESSION_HIGH, LiquidityKind.SESSION_LOW}
                    and lvl.label.startswith(sess.value)
                ):
                    self._set_status(st, lid, LiquidityStatus.EXPIRED)

            sh = LiquidityLevel(
                level_id=self._next_level_id(st, bar.symbol, LiquidityKind.SESSION_HIGH),
                symbol=bar.symbol,
                side=LiquiditySide.BUY_SIDE,
                kind=LiquidityKind.SESSION_HIGH,
                price=acc.high,
                pivot_time=acc.last_bar_time,
                pivot_index=acc.last_bar_index,
                confirmed_time=bar.start_time,
                confirmed_index=bar.bar_index,
                status=LiquidityStatus.ACTIVE,
                label=f"{sess.value}_HIGH",
            )
            sl = LiquidityLevel(
                level_id=self._next_level_id(st, bar.symbol, LiquidityKind.SESSION_LOW),
                symbol=bar.symbol,
                side=LiquiditySide.SELL_SIDE,
                kind=LiquidityKind.SESSION_LOW,
                price=acc.low,
                pivot_time=acc.last_bar_time,
                pivot_index=acc.last_bar_index,
                confirmed_time=bar.start_time,
                confirmed_index=bar.bar_index,
                status=LiquidityStatus.ACTIVE,
                label=f"{sess.value}_LOW",
            )
            st.levels[sh.level_id] = sh
            st.levels[sl.level_id] = sl
            new_levels.extend((sh, sl))

        # Accumulate active sessions from this closed bar.
        for sess in current_sessions:
            acc = st.session_accs.get(sess)
            if acc is None:
                st.session_accs[sess] = _SessionAccumulator(
                    session=sess,
                    high=bar.high,
                    low=bar.low,
                    last_bar_time=bar.end_time,
                    last_bar_index=bar.bar_index,
                )
            else:
                acc.high = max(acc.high, bar.high)
                acc.low = min(acc.low, bar.low)
                acc.last_bar_time = bar.end_time
                acc.last_bar_index = bar.bar_index

    def _set_status(
        self, st: _SymbolLiquidityState, level_id: str, status: LiquidityStatus
    ) -> LiquidityLevel:
        old = st.levels[level_id]
        updated = LiquidityLevel(
            level_id=old.level_id,
            symbol=old.symbol,
            side=old.side,
            kind=old.kind,
            price=old.price,
            pivot_time=old.pivot_time,
            pivot_index=old.pivot_index,
            confirmed_time=old.confirmed_time,
            confirmed_index=old.confirmed_index,
            status=status,
            touch_count=old.touch_count,
            label=old.label,
        )
        st.levels[level_id] = updated
        return updated
