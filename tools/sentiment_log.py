"""Capital.com client-sentiment logger (read-only). Runs hourly on GitHub Actions and appends one row per market to
data/sentiment/<YYYY-MM>.csv on the data-sentiment branch.

Why: positioning is information our price data lacks, and Capital.com keeps no sentiment history, so a test needs
months of our own log. Columns: ts_utc (run time, minute), epic, long_pct (share of clients long), bid, offer.

usage: python tools/sentiment_log.py <out_dir>
env:   CAPITAL_API_KEY, CAPITAL_IDENTIFIER, CAPITAL_PASSWORD, CAPITAL_DEMO ("true"/"false", default true)
       CAPITAL_ENCRYPTED ("true" if the app's secrets say encrypted = true)
       or CAPITAL_ALL = three lines: API key / login email / API-key password, then optional lines "live", "encrypted"
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fxsignal.connectors.capital import CapitalClient  # noqa: E402

EPICS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD", "EURGBP", "EURJPY", "EURCHF",
         "EURAUD", "GBPJPY", "AUDJPY", "GBPCHF", "CHFJPY", "GOLD"]


def rows(cl: CapitalClient, now: pd.Timestamp) -> pd.DataFrame:
    sent = cl.client_sentiment(EPICS)
    try:
        snap = cl.snapshots(EPICS)
    except Exception as e:                      # prices are a convenience; sentiment is the point
        print(f"snapshots failed: {e}")
        snap = {}
    return pd.DataFrame([{"ts_utc": now.strftime("%Y-%m-%d %H:%M"), "epic": e, "long_pct": round(sent[e], 2),
                          "bid": snap.get(e, (None, None))[0], "offer": snap.get(e, (None, None))[1]}
                         for e in EPICS if e in sent])


def append(df: pd.DataFrame, out_dir: Path, now: pd.Timestamp) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{now:%Y-%m}.csv"
    old = pd.read_csv(f, dtype={"ts_utc": str}) if f.exists() else pd.DataFrame(columns=df.columns)
    allr = pd.concat([old, df], ignore_index=True).drop_duplicates(["ts_utc", "epic"], keep="last")
    allr.to_csv(f, index=False)
    return f


def from_one_secret(text: str) -> dict[str, str]:
    """CAPITAL_ALL: key, email, password on separate lines; optional 4th line 'live' (default demo)."""
    ls = [x.strip() for x in (text or "").splitlines() if x.strip()]
    if len(ls) < 3:
        return {}
    out = {"CAPITAL_API_KEY": ls[0], "CAPITAL_IDENTIFIER": ls[1], "CAPITAL_PASSWORD": ls[2]}
    extra = {x.lower() for x in ls[3:]}
    if "live" in extra:
        out["CAPITAL_DEMO"] = "false"
    if "encrypted" in extra:
        out["CAPITAL_ENCRYPTED"] = "true"
    return out


def main():
    for k, v in from_one_secret(os.environ.get("CAPITAL_ALL", "")).items():
        if not os.environ.get(k):          # unset GitHub secrets arrive as empty strings
            os.environ[k] = v
    need = ["CAPITAL_API_KEY", "CAPITAL_IDENTIFIER", "CAPITAL_PASSWORD"]
    if not all(os.environ.get(k) for k in need):
        n = len([x for x in os.environ.get("CAPITAL_ALL", "").splitlines() if x.strip()])
        print(f"Capital.com secrets not set; nothing logged. (SENTIMENT secret has {n} non-empty line(s); 3 needed)")
        return
    cl = CapitalClient(os.environ["CAPITAL_API_KEY"].strip(), os.environ["CAPITAL_IDENTIFIER"].strip(),
                       os.environ["CAPITAL_PASSWORD"].rstrip("\r\n"),
                       demo=os.environ.get("CAPITAL_DEMO", "true").lower() != "false")
    try:
        cl.login(encrypted=os.environ.get("CAPITAL_ENCRYPTED", "").lower() == "true")
    except Exception as e:
        server = "DEMO" if cl.base.startswith("https://demo") else "LIVE"
        print(f"Login to the {server} server failed: {e}")
        if "invalid.api.key" in str(e):
            print("Hint: error.invalid.api.key on DEMO usually means the key was created on the live account "
                  "(set CAPITAL_DEMO=false, or a 4th line 'live' in SENTIMENT), or the key was pasted incompletely.")
        raise
    now = pd.Timestamp.now(tz="UTC").floor("min")
    df = rows(cl, now)
    f = append(df, Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "sentiment"), now)
    print(f"logged {len(df)} markets at {now:%Y-%m-%d %H:%M} UTC -> {f}")
    missing = [e for e in EPICS if e not in set(df.epic)]
    if missing:
        print(f"no sentiment for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
