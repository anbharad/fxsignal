"""Capital.com price connector — READ-ONLY by allowlist.

Capital.com API keys always carry trading permission (no read-only keys exist), so this client enforces the
blueprint rule itself: only the session login and GET market-data routes can be called. Any other route raises.
"""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import requests

LIVE = "https://api-capital.backend-capital.com"
DEMO = "https://demo-api-capital.backend-capital.com"

ALLOWED = {
    ("POST", "/api/v1/session"),
    ("GET", "/api/v1/prices/"),     # prefix
    ("GET", "/api/v1/markets/"),    # prefix
    ("GET", "/api/v1/markets"),
    ("GET", "/api/v1/ping"),
    ("GET", "/api/v1/session/encryptionKey"),
    ("GET", "/api/v1/clientsentiment"),
    ("GET", "/api/v1/clientsentiment/"),   # prefix
}
RES = {"M5": "MINUTE_5", "M15": "MINUTE_15", "H1": "HOUR", "H4": "HOUR_4", "D1": "DAY"}
STEP = {"M5": pd.Timedelta(minutes=5), "M15": pd.Timedelta(minutes=15), "H1": pd.Timedelta(hours=1)}


class OrderEndpointBlocked(RuntimeError):
    pass


def epic_for(pair: str) -> str:
    return pair.replace("/", "")      # verify once with search_markets(); override if Capital.com differs


class CapitalClient:
    def __init__(self, api_key: str, identifier: str, password: str, demo: bool = True, timeout: int = 20):
        self.base = DEMO if demo else LIVE
        self.api_key, self.identifier, self.password = api_key, identifier, password
        self.timeout = timeout
        self.cst: Optional[str] = None
        self.token: Optional[str] = None
        self._last = 0.0

    # ------------------------------------------------------------ transport
    def _allowed(self, method: str, path: str) -> bool:
        for m, p in ALLOWED:
            if m == method and (path == p or (p.endswith("/") and path.startswith(p))):
                return True
        return False

    def _request(self, method: str, path: str, **kw) -> requests.Response:
        if not self._allowed(method, path):
            raise OrderEndpointBlocked(f"{method} {path} is not on the read-only allowlist")
        wait = 0.12 - (time.time() - self._last)     # stay under 10 req/s
        if wait > 0:
            time.sleep(wait)
        headers = kw.pop("headers", {})
        if self.cst:
            headers.update({"CST": self.cst, "X-SECURITY-TOKEN": self.token})
        r = requests.request(method, self.base + path, headers=headers, timeout=self.timeout, **kw)
        self._last = time.time()
        if r.status_code == 401 and path != "/api/v1/session":
            self.login()
            headers.update({"CST": self.cst, "X-SECURITY-TOKEN": self.token})
            r = requests.request(method, self.base + path, headers=headers, timeout=self.timeout, **kw)
        if r.status_code >= 400:
            # Capital.com puts the reason in the body, e.g. {"errorCode": "error.invalid.api.key"}
            raise requests.HTTPError(f"{r.status_code} on {method} {path}: {r.text[:200]}", response=r)
        return r

    def login(self, encrypted: bool = False):
        pw = self._encrypted_password() if encrypted else self.password
        r = self._request("POST", "/api/v1/session",
                          headers={"X-CAP-API-KEY": self.api_key, "Content-Type": "application/json"},
                          json={"identifier": self.identifier, "password": pw, "encryptedPassword": encrypted})
        self.cst, self.token = r.headers["CST"], r.headers["X-SECURITY-TOKEN"]

    def encryption_key(self) -> dict:
        """Needs only the API key: a 200 here proves the key itself is valid."""
        return self._request("GET", "/api/v1/session/encryptionKey", headers={"X-CAP-API-KEY": self.api_key}).json()

    def _encrypted_password(self) -> str:
        """Capital.com sample: RSA/PKCS1 of base64(password|timestamp) with the session encryption key."""
        import base64
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import padding
        k = self.encryption_key()
        msg = base64.b64encode(f"{self.password}|{k['timeStamp']}".encode())
        pub = serialization.load_der_public_key(base64.b64decode(k["encryptionKey"]))
        return base64.b64encode(pub.encrypt(msg, padding.PKCS1v15())).decode()

    # ------------------------------------------------------------ market data
    def search_markets(self, term: str) -> list[dict]:
        return self._request("GET", "/api/v1/markets", params={"searchTerm": term}).json().get("markets", [])

    def market(self, pair: str) -> dict:
        return self._request("GET", f"/api/v1/markets/{epic_for(pair)}").json()

    def quote(self, pair: str) -> tuple[float, float, pd.Timestamp]:
        snap = self.market(pair)["snapshot"]
        return float(snap["bid"]), float(snap["offer"]), pd.Timestamp.now(tz="UTC")

    def client_sentiment(self, epics: list[str]) -> dict[str, float]:
        """Share of Capital.com clients long (%) per market, max 50 markets per call."""
        out = {}
        for i in range(0, len(epics), 50):
            r = self._request("GET", "/api/v1/clientsentiment", params={"marketIds": ",".join(epics[i:i + 50])}).json()
            for x in r.get("clientSentiments", []):
                out[x["marketId"]] = float(x["longPositionPercentage"])
        return out

    def snapshots(self, epics: list[str]) -> dict[str, tuple[float, float]]:
        """Bid/offer snapshot per market, max 50 markets per call."""
        out = {}
        for i in range(0, len(epics), 50):
            r = self._request("GET", "/api/v1/markets", params={"epics": ",".join(epics[i:i + 50])}).json()
            for m in r.get("marketDetails", []):
                sn, ep = m.get("snapshot", {}), m.get("instrument", {}).get("epic")
                if ep and sn.get("bid") is not None:
                    out[ep] = (float(sn["bid"]), float(sn["offer"]))
        return out

    def candles(self, pair: str, tf: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Mid OHLC plus bid_open/ask_open, indexed by candle open time UTC (snapshotTimeUTC).

        Capital.com caps the from-to span per request (undocumented, error.invalid.max.daterange), so the
        span starts at 1,000 candles and halves on that error; the working span is remembered per timeframe."""
        rows = []
        step = STEP[tf]
        if not hasattr(self, "_span"):
            self._span = {}
        span = self._span.get(tf, step * 1000)
        cur = start
        while cur < end:
            chunk_end = min(end, cur + span)
            params = {"resolution": RES[tf], "max": 1000,
                      "from": cur.strftime("%Y-%m-%dT%H:%M:%S"), "to": chunk_end.strftime("%Y-%m-%dT%H:%M:%S")}
            try:
                data = self._request("GET", f"/api/v1/prices/{epic_for(pair)}", params=params).json()
            except requests.HTTPError as e:
                msg = str(e)
                if "invalid.max.daterange" in msg and span > step * 12:
                    span = max(step * 12, span / 2)
                    self._span[tf] = span
                    continue
                if "prices.not-found" in msg or "prices.not.found" in msg:   # empty window (weekend/holiday)
                    cur = chunk_end
                    continue
                raise
            for p in data.get("prices", []):
                rows.append({
                    "time": pd.Timestamp(p["snapshotTimeUTC"], tz="UTC"),
                    "bid_open": p["openPrice"]["bid"], "ask_open": p["openPrice"]["ask"],
                    "open": (p["openPrice"]["bid"] + p["openPrice"]["ask"]) / 2,
                    "high": (p["highPrice"]["bid"] + p["highPrice"]["ask"]) / 2,
                    "low": (p["lowPrice"]["bid"] + p["lowPrice"]["ask"]) / 2,
                    "close": (p["closePrice"]["bid"] + p["closePrice"]["ask"]) / 2,
                })
            cur = chunk_end
        if not rows:
            return pd.DataFrame(columns=["open", "high", "low", "close", "bid_open", "ask_open"])
        df = pd.DataFrame(rows).drop_duplicates("time").set_index("time").sort_index()
        df.index.name = "open_time"
        return df
