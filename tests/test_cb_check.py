from pathlib import Path

import pandas as pd

from fxsignal import macrodata as M

MEET = M.load_meetings(Path(__file__).resolve().parents[1] / "data" / "cb_meetings.csv")


def test_meetings_file_covers_all_banks():
    assert set(MEET.currency) == {"USD", "EUR", "GBP", "JPY", "CHF", "AUD"}
    assert (MEET.decision_date.dt.year == 2027).all()


def test_missed_decision_flags_stale():
    st, note, nxt = M.cb_check("USD", pd.Timestamp("2026-12-09"), MEET, pd.Timestamp("2027-01-29"))
    assert st == "STALE" and "27 Jan 2027" in note and nxt == pd.Timestamp("2027-03-17")


def test_entered_decision_is_fresh_and_today_is_noted():
    assert M.cb_check("USD", pd.Timestamp("2027-01-27"), MEET, pd.Timestamp("2027-01-29"))[0] == "FRESH"
    st, note, _ = M.cb_check("JPY", pd.Timestamp("2026-12-18"), MEET, pd.Timestamp("2027-01-22"))
    assert st == "FRESH" and "decides today" in note
    assert M.cb_check("CHF", pd.Timestamp("2026-12-10"), MEET, pd.Timestamp("2026-12-18"))[0] == "FRESH"
