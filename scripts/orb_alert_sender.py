#!/usr/bin/env python3
"""
ORB Alert Sender - Full lifecycle cron job for SPX Opening Range Breakout.
Runs every 5 min 10 AM–12 PM ET (14:00–16:00 UTC), weekdays.
- 10:30 AM run: captures 60-min opening range (9:30–10:30) via yfinance
- 10:35–11:55 runs: evaluates completed five-minute bars for confirmed direction
- Alerts with a continuation entry trigger and opening-range invalidation
- Keeps monitoring after a signal and alerts if the breakout fails
- 12:00 PM run: logs "NONE" if no confirmed setup occurred
"""
import sys
import sqlite3
import os
import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import yfinance as yf
import pandas as pd
from orb_learning import (MODEL_VERSION, append_candidate, append_final_decision,
                          calibrated_confidence, first_crossing_time,
                          init_learning_db)

DB_PATH = "/home/dlun/.openclaw/workspace-manager/market_data.db"
TICKER = "^GSPC"
RANGE_MINUTES = 60
CONFIRM_BAR_MINUTES = 5
BREAK_BUFFER_ATR = 0.02
MIN_BREAK_BUFFER_POINTS = 1.0
ENTRY_BUFFER_POINTS = 0.50
LEVEL_APPROACH_POINTS = 15.0  # alert when SPX is within this of prior-day H/L
LEVEL_WINDOW_END_HOUR = 12    # level alerts active until 12:00 ET
EST = ZoneInfo("America/New_York")
LAST_SENT_FILE = "/home/dlun/.local/state/orb-monitor/last_alert_id"
DONE_FILE = "/home/dlun/.local/state/orb-monitor/done_today"


def log_status(message):
    print(message, file=sys.stderr)


def get_today():
    return datetime.now(EST).date().isoformat()


def capture_opening_range(ticker, range_minutes):
    """Fetch 1-min bars for 9:30 - 9:30+range_minutes, return (high, low)"""
    now = datetime.now(EST)
    market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
    range_end = market_open + timedelta(minutes=range_minutes)

    try:
        data = yf.download(ticker, period='1d', interval="1m", progress=False)
        if data.empty:
            return None, None

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        data.index = data.index.tz_convert(EST)

        range_data = data[(data.index >= market_open) & (data.index < range_end)]
        if range_data.empty:
            return None, None

        return range_data['High'].max(), range_data['Low'].min()
    except Exception as e:
        log_status(f"Error capturing range: {e}")
        return None, None


def fetch_prior_daily_levels(ticker, n=3):
    """Return the last n completed sessions' daily H/L, newest first:
    [{"date": "YYYY-MM-DD", "high": float, "low": float}, ...].
    Never raises — returns [] on any failure so the ORB flow is unaffected."""
    try:
        data = yf.download(ticker, period='10d', interval='1d', progress=False)
        if data.empty:
            return []

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        today = datetime.now(EST).date()
        levels = []
        for ts, row in data.iterrows():
            day = ts.date()
            if day >= today:  # exclude today's live partial bar
                continue
            high, low = row.get('High'), row.get('Low')
            if pd.isna(high) or pd.isna(low):
                continue
            levels.append({'date': day.isoformat(), 'high': float(high), 'low': float(low)})
        levels.sort(key=lambda lv: lv['date'], reverse=True)
        return levels[:n]
    except Exception as e:
        log_status(f"Error fetching prior daily levels: {e}")
        return []


def format_levels_block(levels_json, ref_price=None):
    """Render the prior-levels lines for an alert. Empty string if no data
    (backward compatible with rows captured before this feature)."""
    try:
        levels = json.loads(levels_json) if levels_json else []
    except (TypeError, ValueError):
        levels = []
    if not levels:
        return ""

    def mark(value):
        if ref_price is None:
            return ""
        return " ▲" if value > ref_price else " ▼"

    lines = ["Prior levels:"]
    for lv in levels:
        day = datetime.strptime(lv['date'], '%Y-%m-%d').strftime('%b %d')
        lines.append(f"  {day}  H {lv['high']:.2f}{mark(lv['high'])} / L {lv['low']:.2f}{mark(lv['low'])}")
    return "\n" + "\n".join(lines)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS orb_state (
            date TEXT PRIMARY KEY,
            ticker TEXT,
            range_high REAL,
            range_low REAL,
            captured_at TEXT,
            breakout_logged INTEGER DEFAULT 0,
            breakout_direction TEXT,
            breakout_price REAL,
            breakout_time TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS orb_breakouts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            ticker TEXT,
            price REAL,
            range_high REAL,
            range_low REAL,
            direction TEXT,
            event_description TEXT
        )
    ''')
    for table in ('orb_state', 'orb_breakouts'):
        cols = [r[1] for r in cursor.execute(f"PRAGMA table_info({table})").fetchall()]
        if 'prior_levels' not in cols:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN prior_levels TEXT")
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS level_state (
            date TEXT PRIMARY KEY,
            levels_json TEXT,
            captured_at TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS level_alerts (
            date TEXT,
            level_key TEXT,
            alerted_at TEXT,
            PRIMARY KEY (date, level_key)
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS orb_signal_state (
            date TEXT PRIMARY KEY,
            raw_direction TEXT,
            raw_time TEXT,
            signal_direction TEXT,
            signal_time TEXT,
            failed_at TEXT,
            pending_direction TEXT,
            pending_entry REAL,
            pending_invalidation REAL,
            pending_data TEXT
        )
    ''')
    signal_cols = [r[1] for r in cursor.execute("PRAGMA table_info(orb_signal_state)").fetchall()]
    for name, kind in (('pending_direction', 'TEXT'), ('pending_entry', 'REAL'),
                       ('pending_invalidation', 'REAL'), ('pending_data', 'TEXT'),
                       ('pending_candidate_id', 'INTEGER')):
        if name not in signal_cols:
            cursor.execute(f"ALTER TABLE orb_signal_state ADD COLUMN {name} {kind}")
    cols = [r[1] for r in cursor.execute("PRAGMA table_info(orb_breakouts)").fetchall()]
    if 'signal_data' not in cols:
        cursor.execute("ALTER TABLE orb_breakouts ADD COLUMN signal_data TEXT")
    conn.commit()
    conn.close()
    init_learning_db(DB_PATH)


def save_orb_state(date, ticker, high, low, prior_levels_json=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT OR REPLACE INTO orb_state (date, ticker, range_high, range_low, captured_at, breakout_logged, prior_levels)
        VALUES (?, ?, ?, ?, ?, 0, ?)
    ''', (date, ticker, high, low, datetime.now(EST).isoformat(), prior_levels_json))
    conn.commit()
    conn.close()


def load_orb_state(date):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('SELECT range_high, range_low, breakout_logged, breakout_direction, prior_levels FROM orb_state WHERE date = ?', (date,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {'high': row[0], 'low': row[1], 'breakout_logged': bool(row[2]), 'direction': row[3], 'prior_levels': row[4]}
    return None


def mark_breakout(date, direction, price):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE orb_state SET breakout_logged = 1, breakout_direction = ?, breakout_price = ?, breakout_time = ?
        WHERE date = ?
    ''', (direction, price, datetime.now(EST).isoformat(), date))
    conn.commit()
    conn.close()


def log_breakout(ticker, price, high, low, direction, prior_levels_json=None, signal_data=None):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    if direction == 'NONE':
        desc = f"At {datetime.now(EST).strftime('%Y-%m-%d %H:%M:%S')}, {ticker} had no ORB breakout by noon. Range: {low:.2f}-{high:.2f}."
    else:
        desc = f"At {datetime.now(EST).strftime('%Y-%m-%d %H:%M:%S')}, {ticker} triggered ORB breakout {direction} at {price:.2f}. Range: {low:.2f}-{high:.2f}."
    cursor.execute('''
        INSERT INTO orb_breakouts (ticker, price, range_high, range_low, direction, event_description, prior_levels, signal_data)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (ticker, price, high, low, direction, desc, prior_levels_json,
          json.dumps(signal_data) if signal_data else None))
    conn.commit()
    conn.close()


def _get_day_levels(today):
    """Prior sessions' levels for level-approach alerts, cached per day in
    level_state (independent of the ORB range capture, which happens at 10:30)."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    row = cursor.execute('SELECT levels_json FROM level_state WHERE date = ?', (today,)).fetchone()
    if row:
        conn.close()
        try:
            return json.loads(row[0]) if row[0] else []
        except (TypeError, ValueError):
            return []
    levels = fetch_prior_daily_levels(TICKER)
    if levels:
        cursor.execute('INSERT OR REPLACE INTO level_state (date, levels_json, captured_at) VALUES (?, ?, ?)',
                       (today, json.dumps(levels), datetime.now(EST).isoformat()))
        conn.commit()
    conn.close()
    return levels


def check_level_alerts(now, today):
    """Alert once per day per prior-day level (H and L) when SPX comes within
    LEVEL_APPROACH_POINTS of it. Runs independently of ORB breakout state so
    it stays live after the ORB signal fires. Fails soft on any data error."""
    if now.hour >= LEVEL_WINDOW_END_HOUR:
        return
    try:
        levels = _get_day_levels(today)
        if not levels:
            return
        prior = levels[0]  # most recent completed session only

        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        alerted = {r[0] for r in cursor.execute('SELECT level_key FROM level_alerts WHERE date = ?', (today,)).fetchall()}
        conn.close()

        targets = {'HIGH': prior['high'], 'LOW': prior['low']}
        pending = {k: v for k, v in targets.items() if k not in alerted}
        if not pending:
            return

        price = get_current_price(TICKER)
        if price is None:
            return

        levels_json = json.dumps(levels)
        for key, level in pending.items():
            if abs(price - level) <= LEVEL_APPROACH_POINTS:
                conn = sqlite3.connect(DB_PATH)
                cursor = conn.cursor()
                cursor.execute('INSERT OR IGNORE INTO level_alerts (date, level_key, alerted_at) VALUES (?, ?, ?)',
                               (today, key, datetime.now(EST).isoformat()))
                changed = cursor.rowcount > 0
                conn.commit()
                conn.close()
                if changed:
                    log_breakout(TICKER, price, prior['high'], prior['low'], f'LEVEL_{key}', levels_json)
                    log_status(f"[{now.strftime('%H:%M:%S')}] Level approach: {key} {level:.2f}, price {price:.2f}")
    except Exception as e:
        log_status(f"Error in level alerts: {e}")


def get_current_price(ticker):
    try:
        return yf.Ticker(ticker).fast_info['last_price']
    except Exception as e:
        log_status(f"Error fetching price: {e}")
        return None


def get_signal_state(date):
    conn = sqlite3.connect(DB_PATH)
    row = conn.execute('''SELECT raw_direction, raw_time, signal_direction,
                          signal_time, failed_at, pending_direction, pending_entry,
                          pending_invalidation, pending_data, pending_candidate_id
                          FROM orb_signal_state WHERE date = ?''',
                       (date,)).fetchone()
    conn.close()
    if not row:
        return {'raw_direction': None, 'raw_time': None, 'signal_direction': None,
                'signal_time': None, 'failed_at': None, 'pending_direction': None,
                'pending_entry': None, 'pending_invalidation': None, 'pending_data': None,
                'pending_candidate_id': None}
    return dict(zip(('raw_direction', 'raw_time', 'signal_direction', 'signal_time',
                     'failed_at', 'pending_direction', 'pending_entry',
                     'pending_invalidation', 'pending_data', 'pending_candidate_id'), row))


def update_signal_state(date, **values):
    conn = sqlite3.connect(DB_PATH)
    conn.execute('INSERT OR IGNORE INTO orb_signal_state (date) VALUES (?)', (date,))
    if values:
        assignments = ', '.join(f'{key} = ?' for key in values)
        conn.execute(f'UPDATE orb_signal_state SET {assignments} WHERE date = ?',
                     (*values.values(), date))
    conn.commit()
    conn.close()


def fetch_signal_context(now):
    """Return completed 5-minute SPX bar, VWAP proxy, opening return, and ATR.

    SPY supplies tradable volume/VWAP because the SPX index itself has no volume.
    The function fails soft: unavailable secondary inputs lower confidence instead
    of inventing values.
    """
    try:
        spx = yf.download(TICKER, period='5d', interval='1m', progress=False)
        spy = yf.download('SPY', period='5d', interval='1m', progress=False)
        daily = yf.download(TICKER, period='1mo', interval='1d', progress=False)
        for frame in (spx, spy, daily):
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
        if spx.empty:
            return None
        spx.index = spx.index.tz_convert(EST)
        if not spy.empty:
            spy.index = spy.index.tz_convert(EST)

        market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
        current_bucket = now.replace(minute=(now.minute // 5) * 5, second=0, microsecond=0)
        today_spx = spx[(spx.index >= market_open) & (spx.index < current_bucket)]
        if today_spx.empty:
            return None
        bars = today_spx.resample(f'{CONFIRM_BAR_MINUTES}min', origin='start_day',
                                  offset='30min').agg({'Open': 'first', 'High': 'max',
                                                      'Low': 'min', 'Close': 'last'}).dropna()
        if bars.empty:
            return None
        bar = bars.iloc[-1]

        atr = None
        if not daily.empty and len(daily) >= 3:
            prev_close = daily['Close'].shift(1)
            tr = pd.concat([(daily['High'] - daily['Low']).abs(),
                            (daily['High'] - prev_close).abs(),
                            (daily['Low'] - prev_close).abs()], axis=1).max(axis=1)
            atr_value = tr.tail(14).mean()
            if not pd.isna(atr_value):
                atr = float(atr_value)

        spy_vwap = spy_price = rvol = None
        if not spy.empty:
            today_spy = spy[(spy.index >= market_open) & (spy.index < current_bucket)]
            if not today_spy.empty and today_spy['Volume'].sum() > 0:
                typical = (today_spy['High'] + today_spy['Low'] + today_spy['Close']) / 3
                spy_vwap = float((typical * today_spy['Volume']).sum() / today_spy['Volume'].sum())
                spy_price = float(today_spy['Close'].iloc[-1])
                elapsed = current_bucket.hour * 60 + current_bucket.minute - (9 * 60 + 30)
                historical = spy[spy.index.date < now.date()].copy()
                historical['elapsed'] = historical.index.hour * 60 + historical.index.minute - (9 * 60 + 30)
                totals = historical[(historical['elapsed'] >= 0) & (historical['elapsed'] < elapsed)].groupby(
                    historical[(historical['elapsed'] >= 0) & (historical['elapsed'] < elapsed)].index.date
                )['Volume'].sum()
                if len(totals) >= 2 and totals.mean() > 0:
                    rvol = float(today_spy['Volume'].sum() / totals.mean())

        return {
            'bar_time': bars.index[-1].isoformat(), 'bar_open': float(bar['Open']),
            'bar_high': float(bar['High']), 'bar_low': float(bar['Low']),
            'bar_close': float(bar['Close']), 'session_open': float(today_spx['Open'].iloc[0]),
            'atr': atr, 'spy_price': spy_price, 'spy_vwap': spy_vwap, 'rvol': rvol,
            'minute_bars': [
                {'time': ts.isoformat(), 'high': float(row['High']),
                 'low': float(row['Low'])}
                for ts, row in today_spx.iterrows()
            ],
        }
    except Exception as e:
        log_status(f"Error fetching signal context: {e}")
        return None


def get_last_sent_id():
    try:
        with open(LAST_SENT_FILE) as f:
            return int(f.read().strip())
    except:
        return 0


def set_last_sent_id(id_):
    with open(LAST_SENT_FILE, 'w') as f:
        f.write(str(id_))


def get_new_breakouts(last_id):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, timestamp, ticker, price, range_high, range_low, direction,
               event_description, prior_levels, signal_data
        FROM orb_breakouts
        WHERE id > ?
        ORDER BY id ASC
    ''', (last_id,))
    rows = cursor.fetchall()
    conn.close()
    return rows


def format_alert(row):
    id_, ts, ticker, price, high, low, direction, desc, prior_levels, signal_json = row
    if direction == 'NONE':
        return (f"⚪ NO ENTRY\n"
                f"No confirmed ORB setup by noon.\nORB: {low:.2f} – {high:.2f}"
                + format_levels_block(prior_levels))
    if direction in ('LEVEL_HIGH', 'LEVEL_LOW'):
        # For level rows, range_high/range_low hold the prior day's H/L.
        level = high if direction == 'LEVEL_HIGH' else low
        which = 'HIGH' if direction == 'LEVEL_HIGH' else 'LOW'
        arrow = "📈" if direction == 'LEVEL_HIGH' else "📉"
        return (f"{arrow} SPX approaching prior-day {which} {level:.2f}\n"
                f"Price: {price:.2f} ({price - level:+.2f})\nTime: {ts}"
                + format_levels_block(prior_levels, ref_price=price))
    if direction in ('BULLISH', 'BEARISH'):
        data = json.loads(signal_json) if signal_json else {}
        arrow = '🟢' if direction == 'BULLISH' else '🔴'
        vwap = data.get('spy_vwap')
        rvol = data.get('rvol')
        decision = 'BULLISH ENTRY' if direction == 'BULLISH' else 'BEARISH ENTRY'
        confidence = data.get('confidence') or {}
        confidence_block = ""
        if confidence:
            n = confidence.get('sample_size', 0)
            rate = confidence.get('close_win_rate')
            confidence_block = f"Confidence: {confidence.get('status', 'UNRATED')} | n={n}"
            if rate is not None:
                confidence_block += (f" | close {rate:.0%}"
                                     f" [{confidence.get('wilson_95_low'):.0%}–"
                                     f"{confidence.get('wilson_95_high'):.0%}]"
                                     f" | +5 path {confidence.get('path_5_success_rate'):.0%}")
            confidence_block += "\n"
        return (f"{arrow} {decision}\n"
                f"{confidence_block}"
                f"Entry trigger: {data.get('entry', price):.2f}\n"
                f"Invalidation: {data.get('invalidation', low if direction == 'BULLISH' else high):.2f}\n"
                f"Confirmed 5m close: {data.get('bar_close', price):.2f}\n"
                f"ORB: {low:.2f} – {high:.2f}\n"
                f"SPY vs VWAP: {data.get('vwap_alignment', 'unavailable')}"
                + (f" | RVOL {rvol:.2f}x" if rvol is not None else "")
                + "\nEntry confirmed: SPX crossed the trigger after the setup qualified."
                + format_levels_block(prior_levels, ref_price=price))
    if direction == 'FAILED':
        data = json.loads(signal_json) if signal_json else {}
        return (f"⚪ NO ENTRY\n"
                f"⚠️ Prior SPX ORB signal failed.\n"
                f"Prior direction: {data.get('prior_direction', 'unknown')}\n"
                f"SPX closed back inside the ORB at {price:.2f}.\n"
                f"Prior entry thesis is invalid; reassess rather than chase the reversal.")
    emoji = "🚀" if direction == 'UP' else "🔻"
    return (f"{emoji} SPX ORB Breakout {direction}\nPrice: {price:.2f}\nRange: {low:.2f} – {high:.2f}\nTime: {ts}"
            + format_levels_block(prior_levels, ref_price=price))


def main():
    if os.environ.get("ORB_TEST_ALERT"):
        now = datetime.now(EST)
        levels_json = json.dumps(fetch_prior_daily_levels(TICKER))
        print(
            "TEST SPX ORB Alert\n"
            "Delivery check only - not a real breakout.\n"
            f"Time: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}"
            + format_levels_block(levels_json)
        )
        return

    init_db()
    now = datetime.now(EST)
    today = now.date().isoformat()

    # Telegram is reserved for the resolved ORB decision. Prior-level proximity
    # remains available to the scoring code/database but does not send alerts.
    send_new_alerts()

    # Determine what phase we're in. A first touch no longer ends monitoring;
    # the lifecycle stays active through noon to confirm or invalidate a signal.
    range_end = now.replace(hour=9, minute=30, second=0, microsecond=0) + timedelta(minutes=RANGE_MINUTES)  # 10:30 AM
    stop_time = now.replace(hour=12, minute=0, second=0, microsecond=0)  # 12:00 PM

    state = load_orb_state(today)

    # PHASE 1: Before 10:30 AM - do nothing (wait for range capture run)
    if now < range_end:
        return

    # PHASE 2: At/after 10:30 AM - capture range if not yet captured
    if state is None:
        log_status(f"[{now.strftime('%H:%M:%S')}] Capturing opening range...")
        high, low = capture_opening_range(TICKER, RANGE_MINUTES)
        if high is not None:
            levels = fetch_prior_daily_levels(TICKER)
            levels_json = json.dumps(levels) if levels else None
            save_orb_state(today, TICKER, high, low, levels_json)
            state = {'high': high, 'low': low, 'breakout_logged': False, 'direction': None, 'prior_levels': levels_json}
            log_status(f"[{now.strftime('%H:%M:%S')}] Range captured: {low:.2f} - {high:.2f} | prior levels: {len(levels)}")
        else:
            log_status(f"[{now.strftime('%H:%M:%S')}] Failed to capture range")
        return  # Range captured, next run will check breakout

    # PHASE 3: After 12 PM - log NONE if no actionable signal
    if now >= stop_time:
        signal_state = get_signal_state(today)
        if not signal_state['signal_direction']:
            mark_breakout(today, 'NONE', None)
            log_breakout(TICKER, None, state['high'], state['low'], 'NONE', state.get('prior_levels'))
            update_signal_state(today, signal_direction='NONE', signal_time=now.isoformat())
            append_final_decision(
                DB_PATH, session_date=today, decision_at=now.isoformat(),
                decision='NONE', reason_code='NO_SETUP_BY_NOON',
                candidate_id=signal_state.get('pending_candidate_id'),
                snapshot={'range_high': state['high'], 'range_low': state['low']})
            log_status(f"[{now.strftime('%H:%M:%S')}] Stop time reached (12 PM), no confirmed setup")
        send_new_alerts()
        return

    # PHASE 4: score only completed five-minute bars. Direction requires an ORB
    # close beyond a volatility buffer plus VWAP and opening-move alignment.
    context = fetch_signal_context(now)
    if not context:
        log_status(f"[{now.strftime('%H:%M:%S')}] Signal context unavailable")
        return

    signal_state = get_signal_state(today)
    close = context['bar_close']
    buffer_points = max(MIN_BREAK_BUFFER_POINTS, (context['atr'] or 0) * BREAK_BUFFER_ATR)
    raw_direction = 'UP' if close > state['high'] else ('DOWN' if close < state['low'] else None)
    if raw_direction and not signal_state['raw_direction']:
        update_signal_state(today, raw_direction=raw_direction, raw_time=now.isoformat())

    existing = signal_state['signal_direction']
    pending = signal_state['pending_direction']

    # A pending setup is deliberately silent. Resolve it using the next
    # completed bar: invalidation wins if entry and failure occur in one bar.
    if not existing and pending:
        entry = signal_state['pending_entry']
        invalidation = signal_state['pending_invalidation']
        invalidated = ((pending == 'BULLISH' and close < invalidation) or
                       (pending == 'BEARISH' and close > invalidation))
        details = json.loads(signal_state['pending_data']) if signal_state['pending_data'] else {}
        trigger_time = first_crossing_time(
            context.get('minute_bars', []), pending, entry, details.get('armed_at'))
        triggered = trigger_time is not None
        if invalidated:
            log_breakout(TICKER, close, state['high'], state['low'], 'FAILED',
                         state.get('prior_levels'), {'prior_direction': pending})
            update_signal_state(today, signal_direction='NONE', signal_time=now.isoformat(),
                                failed_at=now.isoformat())
            append_final_decision(
                DB_PATH, session_date=today, decision_at=now.isoformat(),
                decision='NONE', reason_code='RECLAIMED_ORB_BEFORE_ENTRY',
                candidate_id=signal_state.get('pending_candidate_id'), snapshot=details)
        elif triggered:
            confidence = calibrated_confidence(DB_PATH, MODEL_VERSION, pending)
            details.update(entry=entry, invalidation=invalidation,
                           trigger_bar_close=close, trigger_time=trigger_time,
                           confidence=confidence)
            log_breakout(TICKER, close, state['high'], state['low'], pending,
                         state.get('prior_levels'), details)
            mark_breakout(today, pending, close)
            update_signal_state(today, signal_direction=pending, signal_time=trigger_time)
            append_final_decision(
                DB_PATH, session_date=today, decision_at=trigger_time,
                decision=pending, reason_code='CONTINUATION_TRIGGERED',
                candidate_id=signal_state.get('pending_candidate_id'),
                entry_price=entry, snapshot=details)
        else:
            log_status(f"[{now.strftime('%H:%M:%S')}] {pending} setup pending | entry {entry:.2f}")

    elif not existing and not pending:
        spy_price, spy_vwap = context['spy_price'], context['spy_vwap']
        bullish_vwap = spy_price is not None and spy_vwap is not None and spy_price > spy_vwap
        bearish_vwap = spy_price is not None and spy_vwap is not None and spy_price < spy_vwap
        bullish = (close > state['high'] + buffer_points and
                   close > context['session_open'] and bullish_vwap)
        bearish = (close < state['low'] - buffer_points and
                   close < context['session_open'] and bearish_vwap)
        if bullish or bearish:
            direction = 'BULLISH' if bullish else 'BEARISH'
            entry = context['bar_high'] + ENTRY_BUFFER_POINTS if bullish else context['bar_low'] - ENTRY_BUFFER_POINTS
            invalidation = state['high'] if bullish else state['low']
            details = dict(context, entry=entry, invalidation=invalidation,
                           buffer_points=buffer_points,
                           vwap_alignment='above' if bullish else 'below',
                           armed_at=now.isoformat())
            candidate_id = append_candidate(
                DB_PATH, session_date=today, created_at=now.isoformat(),
                direction=direction, range_high=state['high'], range_low=state['low'],
                entry=entry, invalidation=invalidation, context=details)
            update_signal_state(today, pending_direction=direction, pending_entry=entry,
                                pending_invalidation=invalidation,
                                pending_data=json.dumps(details),
                                pending_candidate_id=candidate_id)
            log_status(f"[{now.strftime('%H:%M:%S')}] {direction} setup armed silently | "
                       f"entry {entry:.2f}, invalidation {invalidation:.2f}")
        else:
            log_status(f"[{now.strftime('%H:%M:%S')}] NO TRADE @ {close:.2f} | "
                       f"ORB {state['low']:.2f}-{state['high']:.2f} | buffer {buffer_points:.2f}")

    send_new_alerts()


def send_new_alerts():
    # Send any new alerts via Hermes stdout
    last_id = get_last_sent_id()
    new_rows = get_new_breakouts(last_id)
    for row in new_rows:
        alert = format_alert(row)
        print(alert)
        last_id = row[0]
    set_last_sent_id(last_id)


if __name__ == "__main__":
    main()
