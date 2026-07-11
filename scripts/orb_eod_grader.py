#!/usr/bin/env python3
"""Silent, idempotent end-of-day grader for immutable ORB decisions."""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import yfinance as yf

from orb_alert_sender import DB_PATH, TICKER
from orb_learning import (get_candidate, grade_decision, init_learning_db,
                          save_grade, ungraded_decisions)

EST = ZoneInfo("America/New_York")


def fetch_bars(session_date):
    end = datetime.fromisoformat(session_date).date() + timedelta(days=1)
    data = yf.download(TICKER, start=session_date, end=end.isoformat(),
                       interval="1m", progress=False)
    if not data.empty and data.index.tz is not None:
        data.index = data.index.tz_convert(EST)
    return data


def run(fetcher=fetch_bars, now=None):
    now = now or datetime.now(EST)
    init_learning_db(DB_PATH)
    for decision in ungraded_decisions(DB_PATH):
        candidate = get_candidate(DB_PATH, decision["candidate_id"])
        if decision["decision"] == "NONE":
            bars = None
        else:
            try:
                bars = fetcher(decision["session_date"])
            except Exception:
                continue
        grade = grade_decision(decision, candidate, bars)
        if grade is not None:
            save_grade(DB_PATH, decision["id"], decision["session_date"], grade,
                       now.isoformat())


if __name__ == "__main__":
    run()
