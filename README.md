# Orb

SPX Opening Range Breakout monitoring and research tooling.

The live monitor captures the first 60 minutes of the regular session, evaluates
completed five-minute bars, keeps qualifying setups silent until resolution, and
emits one `BULLISH ENTRY`, `BEARISH ENTRY`, or `NO ENTRY` decision. Immutable
candidate, decision, and end-of-day grade records support deterministic research
without automatically changing production rules.

## Components

- `scripts/orb_alert_sender.py` — live ORB lifecycle and alert formatting
- `scripts/orb_learning.py` — immutable records, grading, replay, and confidence
- `scripts/orb_eod_grader.py` — idempotent end-of-day outcome grading
- `tests/test_orb_learning.py` — focused lifecycle and grading tests

The shell wrappers contain the current Hermes deployment paths. Scheduling,
Telegram delivery, and production rule promotion are managed outside this repo.

## Tests

```bash
python -m pytest -q
```
