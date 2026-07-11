#!/usr/bin/env python3
"""Immutable ORB research records and deterministic end-of-day grading."""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import time

import pandas as pd

MODEL_VERSION = "orb-v1"
GRADER_VERSION = "orb-grader-v1"


def calibrated_confidence(db_path, model_version, direction):
    """Pre-decision confidence from completed immutable entry grades only."""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("""WITH recent AS (
                SELECT * FROM orb_daily_grades
                WHERE data_status='COMPLETE'
                ORDER BY session_date DESC LIMIT 60
            )
            SELECT g.close_result, g.path_5_result
            FROM orb_final_decisions d JOIN recent g ON g.decision_id=d.id
            WHERE d.model_version=? AND d.decision=?
              AND g.close_result IN ('RIGHT','WRONG')""",
            (model_version, direction)).fetchall()
    n = len(rows)
    right = sum(r[0] == "RIGHT" for r in rows)
    wrong = n - right
    status = ("UNRATED" if n < 10 else "PROVISIONAL" if n < 20 else
              "DEVELOPING" if n < 50 else "ESTABLISHED")
    if not n:
        return {"status": status, "sample_size": 0, "right": 0, "wrong": 0,
                "close_win_rate": None, "path_5_success_rate": None,
                "wilson_95_low": None, "wilson_95_high": None}
    p = right / n
    z = 1.959963984540054
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return {"status": status, "sample_size": n, "right": right, "wrong": wrong,
            "close_win_rate": p,
            "path_5_success_rate": sum(r[1] == "SUCCESS" for r in rows) / n,
            "wilson_95_low": max(0.0, center - margin),
            "wilson_95_high": min(1.0, center + margin)}


def replay_current_rules(range_high, range_low, contexts, *, atr_buffer=0.02,
                         min_buffer=1.0, entry_buffer=0.5):
    """Deterministic current-rule replay over chronologically ordered polls."""
    pending = None
    for context in contexts:
        close = context["bar_close"]
        if pending:
            invalid = ((pending["direction"] == "BULLISH" and close < pending["invalidation"]) or
                       (pending["direction"] == "BEARISH" and close > pending["invalidation"]))
            crossing = first_crossing_time(context.get("minute_bars", []),
                                           pending["direction"], pending["entry"],
                                           pending["armed_at"])
            if invalid:
                return {"decision": "NONE", "reason": "RECLAIMED_ORB_BEFORE_ENTRY"}
            if crossing:
                return {"decision": pending["direction"], "reason": "CONTINUATION_TRIGGERED",
                        "decision_at": crossing, "entry": pending["entry"]}
            continue
        buffer_points = max(min_buffer, (context.get("atr") or 0) * atr_buffer)
        spy, vwap = context.get("spy_price"), context.get("spy_vwap")
        bullish = (close > range_high + buffer_points and close > context["session_open"] and
                   spy is not None and vwap is not None and spy > vwap)
        bearish = (close < range_low - buffer_points and close < context["session_open"] and
                   spy is not None and vwap is not None and spy < vwap)
        if bullish or bearish:
            direction = "BULLISH" if bullish else "BEARISH"
            pending = {"direction": direction,
                       "entry": context["bar_high"] + entry_buffer if bullish else context["bar_low"] - entry_buffer,
                       "invalidation": range_high if bullish else range_low,
                       "armed_at": context["poll_time"]}
    return {"decision": "NONE", "reason": "NO_SETUP_BY_NOON"}


def init_learning_db(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS orb_signal_candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_key TEXT NOT NULL UNIQUE,
            session_date TEXT NOT NULL,
            created_at TEXT NOT NULL,
            model_version TEXT NOT NULL,
            direction TEXT NOT NULL,
            range_high REAL NOT NULL,
            range_low REAL NOT NULL,
            bar_time TEXT,
            bar_open REAL, bar_high REAL, bar_low REAL, bar_close REAL,
            proposed_entry REAL NOT NULL,
            proposed_invalidation REAL NOT NULL,
            path_target_5 REAL NOT NULL,
            path_target_10 REAL NOT NULL,
            path_target_quarter_or REAL NOT NULL,
            atr REAL, buffer_points REAL, session_open REAL,
            spy_price REAL, spy_vwap REAL, rvol REAL,
            context_json TEXT
        );
        CREATE TABLE IF NOT EXISTS orb_final_decisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_date TEXT NOT NULL UNIQUE,
            candidate_id INTEGER,
            decision TEXT NOT NULL,
            decision_at TEXT NOT NULL,
            entry_price REAL,
            reason_code TEXT NOT NULL,
            model_version TEXT NOT NULL,
            snapshot_json TEXT,
            FOREIGN KEY(candidate_id) REFERENCES orb_signal_candidates(id)
        );
        CREATE TABLE IF NOT EXISTS orb_daily_grades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            decision_id INTEGER NOT NULL UNIQUE,
            session_date TEXT NOT NULL,
            close_price REAL,
            close_time TEXT,
            close_result TEXT NOT NULL,
            path_5_result TEXT NOT NULL,
            path_10_result TEXT NOT NULL,
            path_quarter_or_result TEXT NOT NULL,
            mfe_points REAL, mae_points REAL,
            mfe_time TEXT, mae_time TEXT,
            invalidation_hit INTEGER,
            invalidation_time TEXT,
            data_status TEXT NOT NULL,
            graded_at TEXT NOT NULL,
            grader_version TEXT NOT NULL,
            bars_source TEXT,
            FOREIGN KEY(decision_id) REFERENCES orb_final_decisions(id)
        );
        CREATE INDEX IF NOT EXISTS idx_orb_candidates_session
            ON orb_signal_candidates(session_date);
        CREATE INDEX IF NOT EXISTS idx_orb_grades_session
            ON orb_daily_grades(session_date);
        """)


def append_candidate(db_path, *, session_date, created_at, direction, range_high,
                     range_low, entry, invalidation, context, model_version=MODEL_VERSION):
    width = float(range_high) - float(range_low)
    sign = 1 if direction == "BULLISH" else -1
    event_key = f"{session_date}:{model_version}:{direction}:{context.get('bar_time', created_at)}"
    values = (
        event_key, session_date, created_at, model_version, direction, range_high,
        range_low, context.get("bar_time"), context.get("bar_open"),
        context.get("bar_high"), context.get("bar_low"), context.get("bar_close"),
        entry, invalidation, entry + sign * 5, entry + sign * 10,
        entry + sign * (0.25 * width), context.get("atr"),
        context.get("buffer_points"), context.get("session_open"),
        context.get("spy_price"), context.get("spy_vwap"), context.get("rvol"),
        json.dumps(context, sort_keys=True),
    )
    with sqlite3.connect(db_path) as conn:
        existing = conn.execute("""SELECT created_at, direction, range_high, range_low,
            proposed_entry, proposed_invalidation, context_json
            FROM orb_signal_candidates WHERE event_key=?""", (event_key,)).fetchone()
        immutable = (created_at, direction, float(range_high), float(range_low), float(entry),
                     float(invalidation), json.dumps(context, sort_keys=True))
        if existing is not None:
            if tuple(existing) != immutable:
                raise ValueError(f"conflicting immutable candidate: {event_key}")
            return conn.execute("SELECT id FROM orb_signal_candidates WHERE event_key=?",
                                (event_key,)).fetchone()[0]
        conn.execute("""INSERT INTO orb_signal_candidates (
            event_key, session_date, created_at, model_version, direction,
            range_high, range_low, bar_time, bar_open, bar_high, bar_low, bar_close,
            proposed_entry, proposed_invalidation, path_target_5, path_target_10,
            path_target_quarter_or, atr, buffer_points, session_open, spy_price,
            spy_vwap, rvol, context_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", values)
        row = conn.execute("SELECT id FROM orb_signal_candidates WHERE event_key=?", (event_key,)).fetchone()
        return row[0]


def append_final_decision(db_path, *, session_date, decision_at, decision,
                          reason_code, candidate_id=None, entry_price=None,
                          snapshot=None, model_version=MODEL_VERSION):
    with sqlite3.connect(db_path) as conn:
        snapshot_json = json.dumps(snapshot or {}, sort_keys=True)
        existing = conn.execute("""SELECT candidate_id, decision, decision_at,
            entry_price, reason_code, model_version, snapshot_json
            FROM orb_final_decisions WHERE session_date=?""", (session_date,)).fetchone()
        immutable = (candidate_id, decision, decision_at, entry_price, reason_code,
                     model_version, snapshot_json)
        if existing is not None:
            if tuple(existing) != immutable:
                raise ValueError(f"conflicting immutable final decision: {session_date}")
            return conn.execute("SELECT id FROM orb_final_decisions WHERE session_date=?",
                                (session_date,)).fetchone()[0]
        conn.execute("""INSERT INTO orb_final_decisions
            (session_date, candidate_id, decision, decision_at, entry_price,
             reason_code, model_version, snapshot_json)
            VALUES (?,?,?,?,?,?,?,?)""",
            (session_date, candidate_id, decision, decision_at, entry_price,
             reason_code, model_version, snapshot_json))
        row = conn.execute("SELECT id FROM orb_final_decisions WHERE session_date=?", (session_date,)).fetchone()
        return row[0]


def _regular_bars(bars, session_date, start_at):
    frame = bars.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.sort_index()
    wanted = pd.Timestamp(session_date).date()
    frame = frame[frame.index.map(lambda x: x.date() == wanted)]
    frame = frame[(frame.index.map(lambda x: x.time()) >= time(9, 30)) &
                  (frame.index.map(lambda x: x.time()) < time(16, 1))]
    start = pd.Timestamp(start_at)
    if frame.index.tz is not None and start.tzinfo is None:
        start = start.tz_localize(frame.index.tz)
    elif frame.index.tz is None and start.tzinfo is not None:
        start = start.tz_localize(None)
    return frame[frame.index >= start]


def grade_decision(decision, candidate, bars):
    """Return grade fields, or None when entry-day bars are incomplete."""
    if decision["decision"] == "NONE":
        return dict(close_price=None, close_time=None, close_result="NA",
                    path_5_result="NA", path_10_result="NA",
                    path_quarter_or_result="NA", mfe_points=None, mae_points=None,
                    mfe_time=None, mae_time=None, invalidation_hit=None,
                    invalidation_time=None, data_status="COMPLETE")
    if candidate is None or bars is None or bars.empty:
        return None
    frame = _regular_bars(bars, decision["session_date"], decision["decision_at"])
    if frame.empty or frame.index[-1].time() < time(15, 59):
        return None
    direction = decision["decision"]
    entry = float(decision["entry_price"])
    bullish = direction == "BULLISH"
    favorable = frame["High"] - entry if bullish else entry - frame["Low"]
    adverse = entry - frame["Low"] if bullish else frame["High"] - entry
    invalid = (frame["Low"] <= candidate["proposed_invalidation"]) if bullish else (frame["High"] >= candidate["proposed_invalidation"])
    invalid_times = list(frame.index[invalid])
    invalid_time = invalid_times[0] if invalid_times else None

    def path_result(target):
        touched = (frame["High"] >= target) if bullish else (frame["Low"] <= target)
        target_times = list(frame.index[touched])
        # The entry minute has unknown tick ordering; do not award a target
        # first seen in that same minute, while still counting invalidation.
        target_times = [ts for ts in target_times if ts > frame.index[0]]
        if not target_times:
            return "FAIL"
        # Strict ordering makes a same-minute target/invalidation a failure.
        return "SUCCESS" if invalid_time is None or target_times[0] < invalid_time else "FAIL"

    close = float(frame["Close"].iloc[-1])
    return dict(
        close_price=close, close_time=frame.index[-1].isoformat(),
        close_result="RIGHT" if ((close > entry) if bullish else (close < entry)) else "WRONG",
        path_5_result=path_result(candidate["path_target_5"]),
        path_10_result=path_result(candidate["path_target_10"]),
        path_quarter_or_result=path_result(candidate["path_target_quarter_or"]),
        mfe_points=max(0.0, float(favorable.max())),
        mae_points=max(0.0, float(adverse.max())),
        mfe_time=favorable.idxmax().isoformat(), mae_time=adverse.idxmax().isoformat(),
        invalidation_hit=int(bool(invalid_times)),
        invalidation_time=invalid_time.isoformat() if invalid_time is not None else None,
        data_status="COMPLETE")


def save_grade(db_path, decision_id, session_date, grade, graded_at,
               bars_source="yfinance", grader_version=GRADER_VERSION):
    with sqlite3.connect(db_path) as conn:
        values = (decision_id, session_date, grade["close_price"], grade["close_time"],
                  grade["close_result"], grade["path_5_result"], grade["path_10_result"],
                  grade["path_quarter_or_result"], grade["mfe_points"], grade["mae_points"],
                  grade["mfe_time"], grade["mae_time"], grade["invalidation_hit"],
                  grade["invalidation_time"], grade["data_status"], graded_at,
                  grader_version, bars_source)
        existing = conn.execute("SELECT * FROM orb_daily_grades WHERE decision_id=?",
                                (decision_id,)).fetchone()
        if existing is not None:
            # Skip the synthetic row id and compare every immutable payload field.
            if tuple(existing[1:]) != values:
                raise ValueError(f"conflicting immutable grade: decision {decision_id}")
            return
        conn.execute("""INSERT INTO orb_daily_grades
            (decision_id, session_date, close_price, close_time, close_result,
             path_5_result, path_10_result, path_quarter_or_result, mfe_points,
             mae_points, mfe_time, mae_time, invalidation_hit, invalidation_time,
             data_status, graded_at, grader_version, bars_source)
             VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            values)


def ungraded_decisions(db_path):
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("""SELECT d.* FROM orb_final_decisions d
            LEFT JOIN orb_daily_grades g ON g.decision_id=d.id
            WHERE g.id IS NULL ORDER BY d.session_date""")]


def get_candidate(db_path, candidate_id):
    if candidate_id is None:
        return None
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM orb_signal_candidates WHERE id=?", (candidate_id,)).fetchone()
        return dict(row) if row else None


def rolling_summary(db_path, limit=60):
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("""SELECT close_result, path_5_result, path_10_result,
            path_quarter_or_result, mfe_points, mae_points, invalidation_hit
            FROM orb_daily_grades
            ORDER BY session_date DESC LIMIT ?""", (limit,)).fetchall()
    entries = [r for r in rows if r[0] != "NA"]
    right = sum(r[0] == "RIGHT" for r in entries)
    return {"sessions": len(rows), "completed": len(rows), "entries": len(entries),
            "right": right,
            "wrong": sum(r[0] == "WRONG" for r in entries),
            "win_rate": right / len(entries) if entries else None,
            "average_mfe": (sum(r[4] for r in entries if r[4] is not None) /
                            sum(r[4] is not None for r in entries)) if any(r[4] is not None for r in entries) else None,
            "average_mae": (sum(r[5] for r in entries if r[5] is not None) /
                            sum(r[5] is not None for r in entries)) if any(r[5] is not None for r in entries) else None,
            "invalidation_count": sum(r[6] == 1 for r in entries),
            "path_5_success": sum(r[1] == "SUCCESS" for r in entries),
            "path_10_success": sum(r[2] == "SUCCESS" for r in entries),
            "path_quarter_or_success": sum(r[3] == "SUCCESS" for r in entries)}


def first_crossing_time(minute_bars, direction, entry, after_time=None):
    """Return the first 1m bar timestamp that touched an entry threshold."""
    after = pd.Timestamp(after_time) if after_time else None
    for bar in minute_bars:
        ts = pd.Timestamp(bar["time"])
        if after is not None and ts < after:
            continue
        crossed = bar["high"] >= entry if direction == "BULLISH" else bar["low"] <= entry
        if crossed:
            return ts.isoformat()
    return None
