"""P01 data job: dividend-adjusted daily closes for the ETF proxies, cut at 2023-12-31 (holdout untouched).
Yahoo Finance via yfinance, Stooq fallback. Writes out/etf/<ticker>.csv (date, adj_close) + out/etf/meta.json."""
import io, json, os, time
import pandas as pd
import requests

TICKERS = ["SPY", "EFA", "EEM", "IEF", "GLD", "DBC", "VNQ"]
END = "2024-01-01"
os.makedirs("out/etf", exist_ok=True)
meta = {}
try:
    import yfinance as yf
except ImportError:
    yf = None
for t in TICKERS:
    s, src = None, None
    if yf is not None:
        for k in range(3):
            try:
                df = yf.download(t, start="2003-01-01", end=END, auto_adjust=True, progress=False, threads=False)
                if df is not None and len(df) > 1000:
                    c = df["Close"]
                    s = (c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c).dropna()
                    src = "yahoo (auto_adjust)"
                    break
            except Exception as e:
                print("yf err", t, e, flush=True)
            time.sleep(5 * (k + 1))
    if s is None:
        r = requests.get(f"https://stooq.com/q/d/l/?s={t.lower()}.us&i=d", timeout=60, headers={"User-Agent": "research"})
        if r.ok and r.text.startswith("Date"):
            d = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"]).set_index("Date")
            s = d["Close"].dropna(); src = "stooq (not dividend-adjusted!)"
    if s is None:
        print("MISS", t, flush=True); continue
    s = s[s.index < END]
    s.index = pd.to_datetime(s.index).tz_localize(None)
    s.rename("adj_close").to_frame().rename_axis("date").to_csv(f"out/etf/{t}.csv")
    meta[t] = {"source": src, "start": str(s.index.min().date()), "end": str(s.index.max().date()), "n": int(len(s))}
    print("OK", t, meta[t], flush=True)
json.dump(meta, open("out/etf/meta.json", "w"), indent=1)
