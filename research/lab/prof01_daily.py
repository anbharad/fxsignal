"""PROF01 — per-pair daily move profile (H1 Dukascopy mid, 2010 – 2026-12-16).
Trading day = 22:00 UTC -> 22:00 UTC (NY close). Hours reported in Berlin time."""
import glob, os
import numpy as np, pandas as pd
DIRS = ["/home/claude/eda/data-h1/out/h1", "/home/claude/eda/data-x/out/h1", "/home/claude/eda/data-hold/out/h1", "/home/claude/eda/data-xh/out/h1"]
PAIRS = ["eurusd", "gbpusd", "usdjpy", "usdchf", "audusd", "eurgbp", "eurjpy", "eurchf", "euraud", "gbpjpy", "gbpchf", "gbpaud", "chfjpy", "audjpy", "audchf"]
END = pd.Timestamp("2026-12-17", tz="UTC")

def load(p):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for d in DIRS for f in glob.glob(f"{d}/{p}-h1-{side}-20[0-2][0-9].csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True)  # bar OPEN time
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    h = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["open", "high", "low", "close"]}); h["vol"] = b.volume
    h = h[(h.vol > 0) & (h.index < END)].dropna()
    h["day"] = (h.index + pd.Timedelta(hours=2)).normalize()  # bar opening 22:00 UTC belongs to next day
    return h

rows, hourshare, hightime, retr = [], {}, {}, []
for p in PAIRS:
    h = load(p); pip = 0.01 if "jpy" in p else 0.0001
    d = h.groupby("day").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "size"))
    d = d[d.n >= 18]
    d["range"] = (d.high - d.low) / pip; d["net"] = (d.close - d.open) / pip
    d["wd"] = d.index.weekday
    # next-day retracement of today's net move
    nxt = d.shift(-1)
    big = d.net.abs() > 0
    d["retr_close"] = -np.sign(d.net) * (nxt.close - d.close) / pip / d.net.abs()
    d["retr_intraday_max"] = np.where(d.net > 0, (d.close - nxt.low) / pip, (nxt.high - d.close) / pip) / d.net.abs()
    adr = d.range.median()
    bigday = d.range > 1.5 * d.range.rolling(20, min_periods=10).median().shift(1)
    # hour profile in Berlin time: share of the day's absolute hourly movement
    bh = h.index.tz_convert("Europe/Berlin").hour
    absm = (h.close - h.open).abs() / pip
    share = absm.groupby(bh).mean(); hourshare[p] = (share / share.sum() * 100)
    # when is the daily high / low set (Berlin hour)
    hh = h.groupby("day").apply(lambda g: (g.high.idxmax(), g.low.idxmin()))
    hi = pd.Series([x[0] for x in hh]).dt.tz_convert("Europe/Berlin").dt.hour
    lo = pd.Series([x[1] for x in hh]).dt.tz_convert("Europe/Berlin").dt.hour
    hightime[p] = pd.concat([hi, lo]).value_counts(normalize=True).sort_index() * 100
    yrs = d.groupby(d.index.year).range.median()
    rows.append({"pair": p.upper(), "days": len(d), "median daily range (pips)": round(adr, 1),
                 "range 2010-13": round(yrs.loc[2010:2013].mean(), 1), "range 2024-26": round(yrs.loc[2024:2026].mean(), 1),
                 "median |net move| (pips)": round(d.net.abs().median(), 1),
                 "net/range": round((d.net.abs() / d.range).median(), 2),
                 "next day: retrace at close (median %)": round(d.retr_close.median() * 100, 0),
                 "next day: P(close retraces >50%)": round((d.retr_close > 0.5).mean() * 100, 0),
                 "next day: P(touches 50% intraday)": round((d.retr_intraday_max > 0.5).mean() * 100, 0),
                 "after BIG day: retrace at close %": round(d.retr_close[bigday].median() * 100, 0),
                 "after BIG day: P(continues)": round((d.retr_close[bigday] < 0).mean() * 100, 0),
                 "busiest day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d.groupby("wd").range.median().idxmax()],
                 "quietest day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d[d.wd < 5].groupby("wd").range.median().idxmin()]})
    retr.append(d.assign(pair=p))
    print(p, flush=True)
R = pd.DataFrame(rows); R.to_csv("/home/claude/eda/prof01_pairs.csv", index=False)
HS = pd.DataFrame(hourshare).T.round(1); HS.to_csv("/home/claude/eda/prof01_hour_share.csv")
HT = pd.DataFrame(hightime).T.fillna(0).round(1); HT.to_csv("/home/claude/eda/prof01_highlow_hour.csv")
pd.concat(retr).to_parquet("/home/claude/eda/prof01_days.parquet")
pd.set_option("display.width", 260); print(R.to_string(index=False))
print("\nshare of daily movement by Berlin hour (%), top 5 hours per pair:")
for p, r in HS.iterrows(): print(p, r.sort_values(ascending=False).head(5).to_dict())
print("\nwhen daily HIGH or LOW is set (Berlin hour, % of days), top 4:")
for p, r in HT.iterrows(): print(p, r.sort_values(ascending=False).head(4).to_dict())
