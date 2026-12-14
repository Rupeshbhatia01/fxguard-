"""Vercel Python serverless entrypoint & interactive dashboard for fxguard."""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

# Ensure `src/` is importable on Vercel without requiring editable install.
_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from fxguard import (  # noqa: E402
    ApprovedOrder,
    CandleAggregator,
    DryRunBroker,
    ExecutionEngine,
    FXSession,
    LiquidityEngine,
    MarketConditionFilter,
    MockTickStream,
    RiskConfig,
    RiskManager,
    SignalAction,
    SweepDirection,
    Tick,
    Timeframe,
    TradeSignal,
)

_YAHOO_SYMBOLS = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "AUDUSD": "AUDUSD=X",
}

_TIMEFRAMES = {
    "5m": Timeframe.M5,
    "15m": Timeframe.M15,
    "1h": Timeframe.H1,
}


def _fetch_yahoo_bars(symbol: str, range_str: str = "5d", interval: str = "15m") -> list[dict[str, Any]]:
    ticker = _YAHOO_SYMBOLS.get(symbol, f"{symbol}=X")
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={range_str}&interval={interval}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    result = data["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    bars: list[dict[str, Any]] = []
    for ts, o, h, l, c in zip(
        timestamps, quote["open"], quote["high"], quote["low"], quote["close"]
    ):
        if None in (o, h, l, c):
            continue
        bars.append(
            {
                "ts": datetime.fromtimestamp(ts, tz=timezone.utc),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
            }
        )
    return bars


def run_simulation(params: dict[str, Any]) -> dict[str, Any]:
    """Run fxguard ExecutionEngine on live Yahoo Finance data or MockTickStream."""
    symbol = str(params.get("symbol", "EURUSD")).upper().replace("/", "")
    source = str(params.get("source", "yahoo")).lower()
    tf_key = str(params.get("timeframe", "15m")).lower()
    tf = _TIMEFRAMES.get(tf_key, Timeframe.M15)
    range_str = str(params.get("range", "5d"))
    sl_pips = float(params.get("sl_pips", 15.0))
    tp_pips = float(params.get("tp_pips", 30.0))
    risk_pct = float(params.get("risk_pct", 1.0))

    engine = ExecutionEngine(
        aggregator=CandleAggregator(tf),
        liquidity=LiquidityEngine(
            left_bars=2,
            right_bars=2,
            eq_tolerance_pips=2.0,
            sweep_reclaim_bars=2,
            min_sweep_wick_pips=0.5,
        ),
        market_filter=MarketConditionFilter(
            allowed_sessions=(FXSession.LONDON, FXSession.NEW_YORK),
            max_spread_pips=2.5,
            block_rollover=True,
            block_thin_liquidity=False,
        ),
        risk_manager=RiskManager(
            initial_balance=10_000.0,
            config=RiskConfig(
                risk_per_trade_percent=risk_pct,
                max_daily_loss_percent=3.0,
                max_open_positions=2,
            ),
        ),
        broker=DryRunBroker(account_currency="USD"),
        require_sweep=True,
        sweep_max_age_seconds=float(tf.seconds),
        allow_hedging=False,
    )

    spread = 0.01 if symbol.endswith("JPY") else 0.0001
    sweeps_total = 0
    approved = 0
    rejected = 0

    if source == "mock":
        ticks = list(
            MockTickStream(
                symbol=symbol,
                start_time=datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc),
                initial_mid=150.0 if symbol.endswith("JPY") else 1.0800,
                count=3000,
                interval_seconds=2.0,
                spread_pips=1.0,
                volatility_pips=1.2,
                seed=42,
            )
        )
    else:
        bars = _fetch_yahoo_bars(symbol, range_str=range_str, interval=tf_key)
        ticks = []
        step_sec = max(1, tf.seconds // 5)
        for b in bars:
            path = (
                [b["open"], b["low"], b["high"], b["close"]]
                if b["close"] >= b["open"]
                else [b["open"], b["high"], b["low"], b["close"]]
            )
            for idx, price in enumerate(path):
                ticks.append(
                    Tick(
                        symbol=symbol,
                        timestamp=b["ts"] + timedelta(seconds=idx * step_sec),
                        bid=round(price - spread * 0.5, 6),
                        ask=round(price + spread * 0.5, 6),
                    )
                )

    for tick in ticks:
        res = engine.on_tick(tick)
        if res.closed_bar_update and res.closed_bar_update.sweeps:
            for sw in res.closed_bar_update.sweeps:
                sweeps_total += 1
                action = (
                    SignalAction.BUY
                    if sw.direction == SweepDirection.BULLISH
                    else SignalAction.SELL
                )
                sig = TradeSignal(
                    symbol=symbol,
                    action=action,
                    timestamp=tick.timestamp,
                    stop_loss_pips=sl_pips,
                    take_profit_pips=tp_pips,
                    strategy_id="fxguard_web",
                )
                decision = engine.submit_signal(sig)
                if isinstance(decision, ApprovedOrder):
                    approved += 1
                else:
                    rejected += 1

    closed = engine.broker.closed_positions
    wins = [p for p in closed if p.realized_pnl > 0]
    losses = [p for p in closed if p.realized_pnl <= 0]
    gross_profit = sum(p.realized_pnl for p in wins)
    gross_loss = abs(sum(p.realized_pnl for p in losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else None

    return {
        "symbol": symbol,
        "source": source,
        "timeframe": tf_key,
        "range": range_str,
        "closed_bars": len(engine.aggregator.closed_bars(symbol)),
        "active_levels": len(engine.liquidity.active_levels(symbol)),
        "sweeps_detected": sweeps_total,
        "approved_orders": approved,
        "rejected_signals": rejected,
        "closed_trades": len(closed),
        "open_trades": len(engine.broker.open_positions),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round((len(wins) / len(closed) * 100.0), 2) if closed else 0.0,
        "starting_balance": 10000.0,
        "final_balance": round(engine.risk_manager.balance, 2),
        "net_realized_pnl": round(engine.risk_manager.balance - 10000.0, 2),
        "unrealized_pnl": round(engine.broker.total_unrealized_pnl, 2),
        "profit_factor": profit_factor,
        "recent_trades": [
            {
                "id": p.position_id,
                "side": p.side.value,
                "lots": p.lots,
                "entry": p.entry_price,
                "close": p.close_price,
                "reason": p.close_reason,
                "pnl": p.realized_pnl,
                "closed_at": p.close_time.isoformat() if p.close_time else None,
            }
            for p in closed[-15:]
        ],
    }


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>fxguard — Real-Time FX Liquidity & Risk Dashboard</title>
  <style>
    :root { color-scheme: dark; --bg: #0b0f17; --card: #131a26; --border: #243044; --text: #e6edf3; --muted: #8b9bb4; --accent: #3b82f6; --green: #22c55e; --red: #ef4444; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 24px; }
    .wrap { max-width: 1020px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 1.6rem; }
    p.sub { margin: 0 0 20px; color: var(--muted); font-size: 0.95rem; }
    .controls { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 20px; }
    label { display: flex; flex-direction: column; gap: 6px; font-size: 0.8rem; color: var(--muted); }
    select, input { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 0.9rem; }
    button { align-self: end; background: var(--accent); color: #fff; border: 0; border-radius: 6px; padding: 10px 16px; font-weight: 600; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: wait; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 20px; }
    .stat { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .stat .k { font-size: 0.78rem; color: var(--muted); }
    .stat .v { font-size: 1.3rem; font-weight: 700; margin-top: 4px; }
    .pos { color: var(--green); } .neg { color: var(--red); }
    table { width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; font-size: 0.88rem; }
    th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; background: #0f1520; }
    .err { color: var(--red); margin-bottom: 12px; }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>fxguard</h1>
    <p class="sub">Non-repainting FX liquidity detection, session/spread guardrails, and dry-run execution.</p>
    <div class="controls">
      <label>Pair
        <select id="symbol"><option>EURUSD</option><option>GBPUSD</option><option>USDJPY</option><option>AUDUSD</option></select>
      </label>
      <label>Data Source
        <select id="source"><option value="yahoo">Live Yahoo Finance</option><option value="mock">MockTickStream</option></select>
      </label>
      <label>Timeframe
        <select id="timeframe"><option value="15m">15m</option><option value="5m">5m</option><option value="1h">1h</option></select>
      </label>
      <label>Range
        <select id="range"><option value="5d">5 Days</option><option value="60d">60 Days (2M)</option><option value="1d">Today</option></select>
      </label>
      <label>SL (pips)<input id="sl" type="number" value="15" min="1" /></label>
      <label>TP (pips)<input id="tp" type="number" value="30" min="1" /></label>
      <button id="runBtn" onclick="runTest()">Run Backtest</button>
    </div>
    <div id="err" class="err"></div>
    <div class="grid" id="stats"></div>
    <table>
      <thead><tr><th>ID</th><th>Side</th><th>Lots</th><th>Entry</th><th>Close</th><th>Reason</th><th>PnL</th></tr></thead>
      <tbody id="trades"><tr><td colspan="7" style="color:var(--muted)">Click "Run Backtest" to evaluate market data.</td></tr></tbody>
    </table>
  </div>
  <script>
    async function runTest() {
      const btn = document.getElementById('runBtn');
      const err = document.getElementById('err');
      btn.disabled = true; btn.textContent = 'Running...'; err.textContent = '';
      const q = new URLSearchParams({
        symbol: document.getElementById('symbol').value,
        source: document.getElementById('source').value,
        timeframe: document.getElementById('timeframe').value,
        range: document.getElementById('range').value,
        sl_pips: document.getElementById('sl').value,
        tp_pips: document.getElementById('tp').value,
      });
      try {
        const res = await fetch('/api/backtest?' + q.toString());
        const d = await res.json();
        if (!res.ok) throw new Error(d.error || 'Request failed');
        const pnlCls = d.net_realized_pnl >= 0 ? 'pos' : 'neg';
        document.getElementById('stats').innerHTML = [
          ['Closed Bars', d.closed_bars],
          ['Sweeps Detected', d.sweeps_detected],
          ['Closed Trades', `${d.closed_trades} (${d.wins}W / ${d.losses}L)`],
          ['Win Rate', `${d.win_rate_pct}%`],
          ['Final Balance', `$${d.final_balance.toLocaleString()}`],
          ['Net Realized PnL', `<span class="${pnlCls}">$${d.net_realized_pnl >= 0 ? '+' : ''}${d.net_realized_pnl}</span>`],
          ['Profit Factor', d.profit_factor ?? 'N/A'],
        ].map(([k, v]) => `<div class="stat"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
        const rows = d.recent_trades.map(t =>
          `<tr><td>${t.id}</td><td>${t.side}</td><td>${t.lots}</td><td>${t.entry}</td><td>${t.close ?? '-'}</td><td>${t.reason ?? '-'}</td><td class="${t.pnl >= 0 ? 'pos' : 'neg'}">$${t.pnl >= 0 ? '+' : ''}${t.pnl}</td></tr>`
        ).join('');
        document.getElementById('trades').innerHTML = rows || '<tr><td colspan="7" style="color:var(--muted)">No closed trades in this window.</td></tr>';
      } catch (e) {
        err.textContent = e.message;
      } finally {
        btn.disabled = false; btn.textContent = 'Run Backtest';
      }
    }
  </script>
</body>
</html>"""


class handler(BaseHTTPRequestHandler):
    """Vercel serverless HTTP handler."""

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {"status": "ok", "library": "fxguard", "version": "0.1.0"})
            return

        if parsed.path == "/api/backtest":
            qs = parse_qs(parsed.query)
            params = {k: v[0] for k, v in qs.items() if v}
            try:
                out = run_simulation(params)
                self._send_json(200, out)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_html(200, _DASHBOARD_HTML)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/backtest":
            self._send_json(404, {"error": "Not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            params = json.loads(body.decode("utf-8"))
            out = run_simulation(params)
            self._send_json(200, out)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, status: int, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
