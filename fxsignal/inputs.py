"""Load the manually maintained inputs: macro.json, events.csv, holidays.csv, account.json.

Everything missing stays missing: absent values are never replaced by neutral numbers (spec §1).
"""
from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path

import pandas as pd

from .macro import CurrencyInputs, Obs
from .params import CURRENCIES
from .risk import Account, Event, OpenPosition
from .signal import MacroInputs


def _obs(x) -> Obs | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return Obs(float(x))
    if x.get("value") is None:
        return None
    return Obs(float(x["value"]), x.get("status", "A"), bool(x.get("stale", False)), x.get("timestamp"), x.get("source"))


def load_macro(path: str | Path, replay: bool = False) -> MacroInputs:
    j = json.loads(Path(path).read_text())
    cur, y5 = {}, {}
    for c in CURRENCIES:
        x = j.get("currencies", {}).get(c, {})
        cur[c] = CurrencyInputs(
            cb_decision=x.get("cb_decision"), cb_hold_bias=int(x.get("cb_hold_bias") or 0),
            y2_change_20d_bp=_obs(x.get("y2_change_20d_bp")), cpi_latest=_obs(x.get("cpi_latest")),
            cpi_prior=_obs(x.get("cpi_prior")), pmi=_obs(x.get("pmi")), cot_pct=_obs(x.get("cot_pct")))
        v = x.get("y2_change_5d_bp")
        y5[c] = None if v is None else float(v)
    vix = j.get("vix", {})
    return MacroInputs(cur, y5, vix.get("close"), vix.get("change_5d"), replay=replay,
                       pmi_available=j.get("pmi_available", True))


def load_events(path: str | Path) -> list[Event]:
    """CSV columns: currency,kind,time_utc  (kind: CB, CPI, LABOUR, GDP). Only Tier-1 rows belong here."""
    p = Path(path)
    if not p.exists():
        return []
    with p.open() as fh:
        return [Event(r["currency"].strip(), r["kind"].strip(), pd.Timestamp(r["time_utc"], tz="UTC"))
                for r in csv.DictReader(fh) if r.get("currency")]


def load_holidays(path: str | Path) -> set[tuple[date, str]]:
    """CSV columns: date,market  (market: US, UK, TARGET2, JP, CH, AU)."""
    p = Path(path)
    if not p.exists():
        return set()
    with p.open() as fh:
        return {(pd.Timestamp(r["date"]).date(), r["market"].strip()) for r in csv.DictReader(fh) if r.get("date")}


def load_account(path: str | Path) -> Account:
    p = Path(path)
    if not p.exists():
        return Account()
    j = json.loads(p.read_text())
    pos = [OpenPosition(**x) for x in j.pop("open_positions", [])]
    return Account(**j, open_positions=pos)
