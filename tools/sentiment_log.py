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


def _from_toml(text: str) -> dict[str, str]:
    """The app's Streamlit secrets block pasted as-is: [capital] api_key = "..." identifier = "..." ..."""
    import tomllib
    try:
        d = tomllib.loads(text)
    except Exception:
        return {}
    c = d.get("capital", d)
    if isinstance(c, dict) and "api_key" not in c and isinstance(c.get("com"), dict):
        c = c["com"]
    if not isinstance(c, dict) or not all(c.get(k) for k in ("api_key", "identifier", "password")):
        return {}
    out = {"CAPITAL_API_KEY": str(c["api_key"]), "CAPITAL_IDENTIFIER": str(c["identifier"]),
           "CAPITAL_PASSWORD": str(c["password"])}
    if c.get("demo", True) is False or str(c.get("demo", "")).lower() == "false":
        out["CAPITAL_DEMO"] = "false"
    if c.get("encrypted") is True or str(c.get("encrypted", "")).lower() == "true":
        out["CAPITAL_ENCRYPTED"] = "true"
    return out


def from_one_secret(text: str) -> dict[str, str]:
    """SENTIMENT secret: either the app's Streamlit [capital] block pasted as-is, or three lines
    key / login email / API-key password, then optional lines "live", "encrypted"."""
    if "=" in (text or "") and "api_key" in text:
        return _from_toml(text)
    unq = lambda x: x[1:-1] if len(x) > 1 and x[0] == x[-1] and x[0] in "\"'" else x  # noqa: E731
    ls = [unq(x.strip()) for x in (text or "").splitlines() if x.strip()]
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
    one = from_one_secret(os.environ.get("CAPITAL_ALL", ""))
    if one:                                # SENTIMENT (3+ lines) wins over the separate CAPITAL_* secrets
        for k in ("CAPITAL_API_KEY", "CAPITAL_IDENTIFIER", "CAPITAL_PASSWORD", "CAPITAL_DEMO", "CAPITAL_ENCRYPTED"):
            os.environ.pop(k, None)
        os.environ.update(one)
        print(f"Using the SENTIMENT secret (key length {len(one['CAPITAL_API_KEY'])}, email has @: "
              f"{'@' in one['CAPITAL_IDENTIFIER']})" + (" (live server)" if one.get("CAPITAL_DEMO") == "false" else " (demo server)")
              + (" with encrypted login" if one.get("CAPITAL_ENCRYPTED") else ""))
    need = ["CAPITAL_API_KEY", "CAPITAL_IDENTIFIER", "CAPITAL_PASSWORD"]
    if not all(os.environ.get(k) for k in need):
        n = len([x for x in os.environ.get("CAPITAL_ALL", "").splitlines() if x.strip()])
        print(f"Capital.com secrets not set; nothing logged. (SENTIMENT secret has {n} non-empty line(s); 3 needed)")
        return
    cl = CapitalClient(os.environ["CAPITAL_API_KEY"].strip(), os.environ["CAPITAL_IDENTIFIER"].strip(),
                       os.environ["CAPITAL_PASSWORD"].rstrip("\r\n"),
                       demo=os.environ.get("CAPITAL_DEMO", "true").lower() != "false")
    enc = os.environ.get("CAPITAL_ENCRYPTED", "").lower() == "true"
    try:
        cl.login(encrypted=enc)
    except Exception as e:
        server = "DEMO" if cl.base.startswith("https://demo") else "LIVE"
        print(f"Login to the {server} server failed: {e}")
        if "invalid.api.key" not in str(e):
            raise
        other = "LIVE" if server == "DEMO" else "DEMO"
        cl = CapitalClient(cl.api_key, cl.identifier, cl.password, demo=(other == "DEMO"))
        cl.login(encrypted=enc)        # read-only either way; raises if this server rejects it too
        print(f"The key is accepted on the {other} server; using it. To skip the failed first try, "
              + ("add a line 'live' to SENTIMENT." if other == "LIVE" else "remove 'live' from SENTIMENT."))
    now = pd.Timestamp.now(tz="UTC").floor("min")
    df = rows(cl, now)
    f = append(df, Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "sentiment"), now)
    print(f"logged {len(df)} markets at {now:%Y-%m-%d %H:%M} UTC -> {f}")
    missing = [e for e in EPICS if e not in set(df.epic)]
    if missing:
        print(f"no sentiment for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
