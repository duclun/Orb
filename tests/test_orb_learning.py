import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

from orb_learning import (append_candidate, append_final_decision,
                          calibrated_confidence, first_crossing_time,
                          grade_decision, init_learning_db, replay_current_rules,
                          rolling_summary, save_grade)
import pytest
from orb_alert_sender import format_alert


def context(bar_time="2026-07-10T10:30:00-04:00"):
    return {"bar_time": bar_time, "bar_open": 100, "bar_high": 101,
            "bar_low": 99, "bar_close": 100, "atr": 20,
            "buffer_points": 1, "session_open": 100, "spy_price": 500,
            "spy_vwap": 499, "rvol": 1.2}


def bars(rows):
    index = pd.to_datetime([r[0] for r in rows])
    return pd.DataFrame([{"Open": r[1], "High": r[2], "Low": r[3], "Close": r[4]}
                         for r in rows], index=index)


def test_schema_and_append_idempotency(tmp_path):
    db = tmp_path / "orb.db"
    init_learning_db(db)
    args = dict(session_date="2026-07-10", created_at="2026-07-10T10:35:00-04:00",
                direction="BULLISH", range_high=100, range_low=80, entry=101,
                invalidation=100, context=context())
    first = append_candidate(db, **args)
    assert append_candidate(db, **args) == first
    decision = append_final_decision(db, session_date="2026-07-10",
        decision_at="2026-07-10T10:40:00-04:00", decision="BULLISH",
        reason_code="CONTINUATION_TRIGGERED", candidate_id=first, entry_price=101)
    assert append_final_decision(db, session_date="2026-07-10",
        decision_at="2026-07-10T10:40:00-04:00", decision="BULLISH",
        reason_code="CONTINUATION_TRIGGERED", candidate_id=first, entry_price=101) == decision
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM orb_signal_candidates").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM orb_final_decisions").fetchone()[0] == 1


def test_immutable_conflicts_raise(tmp_path):
    db = tmp_path / "orb.db"
    init_learning_db(db)
    args = dict(session_date="2026-07-10", created_at="2026-07-10T10:35:00-04:00",
                direction="BULLISH", range_high=100, range_low=80, entry=101,
                invalidation=100, context=context())
    candidate_id = append_candidate(db, **args)
    with pytest.raises(ValueError, match="conflicting immutable candidate"):
        append_candidate(db, **dict(args, entry=102))
    final_args = dict(session_date="2026-07-10", decision_at="2026-07-10T10:41:00-04:00",
                      decision="BULLISH", reason_code="CONTINUATION_TRIGGERED",
                      candidate_id=candidate_id, entry_price=101, snapshot={"x": 1})
    append_final_decision(db, **final_args)
    with pytest.raises(ValueError, match="conflicting immutable final decision"):
        append_final_decision(db, **dict(final_args, decision_at="2026-07-10T10:45:00-04:00"))


def test_first_crossing_time_uses_minute_not_poll_time():
    minute_bars = [
        {"time": "2026-07-10T10:35:00-04:00", "high": 100, "low": 98},
        {"time": "2026-07-10T10:36:00-04:00", "high": 102, "low": 99},
        {"time": "2026-07-10T10:37:00-04:00", "high": 103, "low": 101},
    ]
    assert first_crossing_time(minute_bars, "BULLISH", 101,
                               "2026-07-10T10:35:00-04:00") == "2026-07-10T10:36:00-04:00"


def test_bullish_labels_mfe_mae_and_paths():
    decision = {"decision": "BULLISH", "session_date": "2026-07-10",
                "decision_at": "2026-07-10T10:40:00-04:00", "entry_price": 100}
    candidate = {"proposed_invalidation": 95, "path_target_5": 105,
                 "path_target_10": 110, "path_target_quarter_or": 108}
    frame = bars([
        ("2026-07-10T10:40:00-04:00", 100, 106, 98, 104),
        ("2026-07-10T10:41:00-04:00", 104, 112, 103, 111),
        ("2026-07-10T15:59:00-04:00", 111, 112, 109, 110),
    ])
    grade = grade_decision(decision, candidate, frame)
    assert grade["close_result"] == "RIGHT"
    assert grade["mfe_points"] == 12
    assert grade["mae_points"] == 2
    assert grade["path_5_result"] == grade["path_10_result"] == "SUCCESS"


def test_bearish_wrong_and_same_minute_invalidation_wins():
    decision = {"decision": "BEARISH", "session_date": "2026-07-10",
                "decision_at": "2026-07-10T10:40:00-04:00", "entry_price": 100}
    candidate = {"proposed_invalidation": 105, "path_target_5": 95,
                 "path_target_10": 90, "path_target_quarter_or": 95}
    frame = bars([
        ("2026-07-10T10:40:00-04:00", 100, 106, 94, 100),
        ("2026-07-10T15:59:00-04:00", 100, 103, 99, 102),
    ])
    grade = grade_decision(decision, candidate, frame)
    assert grade["close_result"] == "WRONG"
    assert grade["invalidation_hit"] == 1
    assert grade["path_5_result"] == "FAIL"


def test_target_must_precede_invalidation():
    decision = {"decision": "BULLISH", "session_date": "2026-07-10",
                "decision_at": "2026-07-10T10:40:00-04:00", "entry_price": 100}
    candidate = {"proposed_invalidation": 95, "path_target_5": 105,
                 "path_target_10": 110, "path_target_quarter_or": 105}
    target_first = bars([
        ("2026-07-10T10:40:00-04:00", 100, 101, 99, 100),
        ("2026-07-10T10:41:00-04:00", 100, 106, 99, 105),
        ("2026-07-10T10:42:00-04:00", 105, 106, 94, 96),
        ("2026-07-10T15:59:00-04:00", 96, 101, 96, 100),
    ])
    invalidation_first = bars([
        ("2026-07-10T10:40:00-04:00", 100, 101, 94, 96),
        ("2026-07-10T10:41:00-04:00", 96, 106, 96, 105),
        ("2026-07-10T15:59:00-04:00", 105, 106, 100, 104),
    ])
    assert grade_decision(decision, candidate, target_first)["path_5_result"] == "SUCCESS"
    assert grade_decision(decision, candidate, invalidation_first)["path_5_result"] == "FAIL"


def test_partial_data_not_graded_and_no_entry_is_na():
    decision = {"decision": "BULLISH", "session_date": "2026-07-10",
                "decision_at": "2026-07-10T10:40:00-04:00", "entry_price": 100}
    candidate = {"proposed_invalidation": 95, "path_target_5": 105,
                 "path_target_10": 110, "path_target_quarter_or": 108}
    partial = bars([("2026-07-10T12:00:00-04:00", 100, 101, 99, 100)])
    assert grade_decision(decision, candidate, partial) is None
    no_entry = dict(decision, decision="NONE", entry_price=None)
    grade = grade_decision(no_entry, candidate, None)
    assert grade["close_result"] == grade["path_5_result"] == "NA"


def test_rolling_summary_uses_last_60(tmp_path):
    db = tmp_path / "orb.db"
    init_learning_db(db)
    for i in range(65):
        day = f"2026-05-{i + 1:02d}"
        with sqlite3.connect(db) as conn:
            decision_id = conn.execute("""INSERT INTO orb_final_decisions
                (session_date, decision, decision_at, reason_code, model_version)
                VALUES (?,?,?,?,?)""", (day, "BULLISH", day + "T10:00:00", "T", "v")).lastrowid
        result = "RIGHT" if i >= 5 else "WRONG"
        grade = {"close_price": 101, "close_time": day + "T16:00:00",
                 "close_result": result, "path_5_result": "SUCCESS",
                 "path_10_result": "FAIL", "path_quarter_or_result": "FAIL",
                 "mfe_points": 5, "mae_points": 1, "mfe_time": None,
                 "mae_time": None, "invalidation_hit": 0,
                 "invalidation_time": None, "data_status": "COMPLETE"}
        save_grade(db, decision_id, day, grade, day + "T16:05:00")
    summary = rolling_summary(db)
    assert summary["sessions"] == 60
    assert summary["completed"] == 60
    assert summary["right"] == 60
    assert summary["win_rate"] == 1.0
    assert summary["average_mfe"] == 5
    assert summary["average_mae"] == 1
    assert summary["invalidation_count"] == 0


def test_rolling_summary_no_entries_has_no_division(tmp_path):
    db = tmp_path / "orb.db"
    init_learning_db(db)
    candidate_id = append_candidate(db, session_date="2026-07-10",
        created_at="2026-07-10T10:35:00-04:00", direction="BULLISH",
        range_high=100, range_low=80, entry=101, invalidation=100, context=context())
    decision_id = append_final_decision(db, session_date="2026-07-10",
        decision_at="2026-07-10T10:40:00-04:00", decision="NONE",
        reason_code="RECLAIMED", candidate_id=candidate_id)
    grade = grade_decision({"decision": "NONE", "session_date": "2026-07-10",
                            "decision_at": "2026-07-10T10:40:00-04:00",
                            "entry_price": None}, None, None)
    save_grade(db, decision_id, "2026-07-10", grade, "2026-07-10T16:05:00-04:00")
    summary = rolling_summary(db)
    assert summary["entries"] == 0
    assert summary["win_rate"] is None
    assert summary["average_mfe"] is None


def add_confidence_history(db, count, *, direction="BULLISH", model="orb-v1", wins=None):
    wins = count if wins is None else wins
    base_year = 2025 if direction == "BULLISH" else 2024
    if model != "orb-v1":
        base_year = 2023
    with sqlite3.connect(db) as conn:
        for i in range(count):
            day = f"{base_year}-{i // 28 + 1:02d}-{i % 28 + 1:02d}"
            decision_id = conn.execute("""INSERT INTO orb_final_decisions
                (session_date, decision, decision_at, reason_code, model_version)
                VALUES (?,?,?,?,?)""", (day, direction, day + "T10:30:00", "T", model)).lastrowid
            result = "RIGHT" if i < wins else "WRONG"
            conn.execute("""INSERT INTO orb_daily_grades
                (decision_id, session_date, close_result, path_5_result,
                 path_10_result, path_quarter_or_result, data_status, graded_at,
                 grader_version) VALUES (?,?,?,?,?,?,?,?,?)""",
                (decision_id, day, result, "SUCCESS" if i < wins else "FAIL",
                 "FAIL", "FAIL", "COMPLETE", day + "T16:05:00", "g"))


def test_confidence_no_history_and_status_thresholds(tmp_path):
    for n, status in [(0, "UNRATED"), (9, "UNRATED"), (10, "PROVISIONAL"),
                      (19, "PROVISIONAL"), (20, "DEVELOPING"),
                      (49, "DEVELOPING"), (50, "ESTABLISHED")]:
        db = tmp_path / f"{n}.db"
        init_learning_db(db)
        add_confidence_history(db, n)
        score = calibrated_confidence(db, "orb-v1", "BULLISH")
        assert score["status"] == status
        assert score["sample_size"] == n
        if n == 0:
            assert score["close_win_rate"] is None
        else:
            assert 0 <= score["wilson_95_low"] <= score["wilson_95_high"] <= 1


def test_confidence_direction_model_isolation_and_no_lookahead(tmp_path):
    db = tmp_path / "orb.db"
    init_learning_db(db)
    add_confidence_history(db, 6, direction="BULLISH", model="orb-v1", wins=4)
    add_confidence_history(db, 3, direction="BEARISH", model="orb-v1", wins=3)
    # Use distinct dates for the other model because final decisions are unique per session.
    with sqlite3.connect(db) as conn:
        conn.execute("""INSERT INTO orb_final_decisions
            (session_date, decision, decision_at, reason_code, model_version)
            VALUES ('2026-07-10','BULLISH','2026-07-10T10:40:00','T','orb-v1')""")
    score = calibrated_confidence(db, "orb-v1", "BULLISH")
    assert (score["sample_size"], score["right"], score["wrong"]) == (6, 4, 2)
    assert calibrated_confidence(db, "orb-v1", "BEARISH")["sample_size"] == 3
    assert calibrated_confidence(db, "orb-v2", "BULLISH")["sample_size"] == 0


def test_july_9_replay_is_final_no_entry():
    contexts = [
        {"poll_time": "2026-07-09T11:10:00-04:00", "bar_close": 7521.95,
         "bar_high": 7522.70, "bar_low": 7518, "session_open": 7490,
         "atr": 80, "spy_price": 749.49, "spy_vwap": 747.62, "minute_bars": []},
        {"poll_time": "2026-07-09T11:15:00-04:00", "bar_close": 7519.23,
         "bar_high": 7522, "bar_low": 7518, "session_open": 7490,
         "atr": 80, "spy_price": 749, "spy_vwap": 748, "minute_bars": []},
    ]
    result = replay_current_rules(7519.49, 7481.73, contexts)
    assert result == {"decision": "NONE", "reason": "RECLAIMED_ORB_BEFORE_ENTRY"}


def test_july_10_replay_is_final_no_entry():
    contexts = [
        {"poll_time": "2026-07-10T10:35:00-04:00", "bar_close": 7534.66,
         "bar_high": 7550, "bar_low": 7508.16, "session_open": 7550,
         "atr": 84, "spy_price": 750.90, "spy_vwap": 751.87, "minute_bars": []},
        {"poll_time": "2026-07-10T10:40:00-04:00", "bar_close": 7543.00,
         "bar_high": 7545, "bar_low": 7530.75, "session_open": 7550,
         "atr": 84, "spy_price": 751, "spy_vwap": 751.8, "minute_bars": []},
        {"poll_time": "2026-07-10T10:45:00-04:00", "bar_close": 7547.45,
         "bar_high": 7550, "bar_low": 7540, "session_open": 7550,
         "atr": 84, "spy_price": 751, "spy_vwap": 751.8, "minute_bars": []},
    ]
    result = replay_current_rules(7559.96, 7543.35, contexts)
    assert result == {"decision": "NONE", "reason": "RECLAIMED_ORB_BEFORE_ENTRY"}


def test_telegram_confidence_follows_entry_decision_and_none_has_reason():
    signal = {"entry": 101, "invalidation": 100, "bar_close": 101.5,
              "vwap_alignment": "above", "confidence": {
                  "status": "PROVISIONAL", "sample_size": 10,
                  "close_win_rate": 0.6, "path_5_success_rate": 0.7,
                  "wilson_95_low": 0.31, "wilson_95_high": 0.83}}
    row = (1, "ts", "^GSPC", 101, 100, 80, "BULLISH", "", None,
           __import__("json").dumps(signal))
    text = format_alert(row)
    assert text.splitlines()[0] == "🟢 BULLISH ENTRY"
    assert text.splitlines()[1].startswith("Confidence: PROVISIONAL | n=10")
    none = format_alert((2, "ts", "^GSPC", None, 100, 80, "NONE", "", None, None))
    assert "No confirmed ORB setup by noon" in none
    assert "Confidence:" not in none


def test_conflicting_grade_is_rejected(tmp_path):
    db = tmp_path / "orb.db"
    init_learning_db(db)
    decision_id = append_final_decision(
        db, session_date="2026-07-10", decision_at="2026-07-10T10:40:00-04:00",
        decision="NONE", reason_code="NO_SETUP")
    grade = grade_decision({"decision": "NONE", "session_date": "2026-07-10",
                            "decision_at": "2026-07-10T12:00:00-04:00",
                            "entry_price": None}, None, None)
    save_grade(db, decision_id, "2026-07-10", grade, "2026-07-10T16:05:00-04:00")
    save_grade(db, decision_id, "2026-07-10", grade, "2026-07-10T16:05:00-04:00")
    changed = dict(grade, close_result="RIGHT")
    import pytest
    with pytest.raises(ValueError, match="conflicting immutable grade"):
        save_grade(db, decision_id, "2026-07-10", changed,
                   "2026-07-10T16:05:00-04:00")
