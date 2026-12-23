"""PROF02 — event-day profiles per pair with the Forex Factory calendar (2010 – 2025-04-07).
Day types (normal / data-event / central-bank), pre-release drift vs surprise, 30-min reaction, follow-through 4h and
next day, next-day retracement. M15 Dukascopy mid; pips per pair. Calendar times cleaned as in EV02."""
import glob, os, re, sys
import numpy as np, pandas as pd
CAL, M15, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
TZ = {"USD": "America/New_York", "EUR": "Europe/Berlin", "GBP": "Europe/London", "JPY": "Asia/Tokyo",
      "CHF": "Europe/Zurich", "AUD": "Australia/Sydney"}
CB = re.compile(r"Rate$|Rate Statement|Statement|Press Conference|Policy Assessment|Bank Rate|Cash Rate|"
                r"Overnight Call|Refinancing|Funds Rate|Libor Rate|Monetary Policy Summary|Outlook Report", re.I)
PAIRS = ["eurusd", "gbpusd", "usdjpy", "usdchf", "audusd", "eurgbp", "eurjpy", "eurchf", "euraud", "gbpjpy", "gbpchf",
         "gbpaud", "chfjpy", "audjpy", "audchf"]
END = pd.Timestamp("2025-04-07", tz="UTC")


def clean_calendar():
    c = pd.read_csv(CAL)
    c = c[c.Currency.isin(CCY) & c.Impact.isin(["High Impact Expected", "Medium Impact Expected"])].copy()
    c["ld"] = c.DateTime.str[:10]; c = c[c.ld >= "2009-12-01"]
    c["placeholder"] = c.DateTime.str[11:19].eq("00:00:00")
    c["utc_raw"] = pd.to_datetime(c.DateTime, utc=True, format="ISO8601")
    c["lt"] = ""
    for k, g in c.groupby("Currency"):
        c.loc[g.index, "lt"] = g.utc_raw.dt.tz_convert(TZ[k]).dt.strftime("%H:%M")
    c["yr"] = c.ld.str[:4]; ok = c[~c.placeholder]
    my = ok.groupby(["Currency", "Event", "yr"])["lt"].agg(lambda x: x.mode().iloc[0])
    ma = ok.groupby(["Currency", "Event"])["lt"].agg(lambda x: x.mode().iloc[0])
    c.loc[c.placeholder, "lt"] = [my.get((r.Currency, r.Event, r.yr), ma.get((r.Currency, r.Event), np.nan)) for _, r in c[c.placeholder].iterrows()]
    c = c.dropna(subset=["lt"])
    c["utc"] = [pd.Timestamp(f"{d} {t}", tz=TZ[k]).tz_convert("UTC") if p else u
                for d, t, k, p, u in zip(c.ld, c["lt"], c.Currency, c.placeholder, c.utc_raw)]

    def num(s):
        if not isinstance(s, str): return np.nan
        s = s.strip().replace(",", "").replace("<", "").replace(">", "")
        m = re.match(r"^(-?[\d.]+)\s*([%KMBT]?)", s)
        return float(m.group(1)) * {"": 1, "%": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(2)] if m else np.nan
    c["act"], c["fc"] = c.Actual.map(num), c.Forecast.map(num)
    c["sgn"] = np.where(c.Detail.fillna("").str.contains("'Actual' less than 'Forecast' is good"), -1.0, 1.0)
    c["raw"] = (c.act - c.fc) * c.sgn
    c = c.sort_values("utc")
    c["sd"] = c.groupby(["Currency", "Event"]).raw.transform(lambda x: x.shift(1).expanding(6).std())
    c["z"] = (c.raw / c.sd).clip(-5, 5); c.loc[c.sd <= 0, "z"] = np.nan
    c["cb"] = c.Event.str.contains(CB); c["high"] = c.Impact.eq("High Impact Expected")
    c["utc"] = c.utc.dt.floor("15min")
    return c[(c.utc < END)][["utc", "Currency", "Event", "high", "cb", "z", "act", "fc"]]


def load_m15(pair):
    s = {}
    for side in ("bid", "ask"):
        fs = sorted(f for f in glob.glob(f"{M15}/{pair}-m15-{side}-20*.csv*") if os.path.getsize(f) > 60)
        df = pd.concat([pd.read_csv(f) for f in fs]); df.index = pd.to_datetime(df.timestamp, unit="ms", utc=True) + pd.Timedelta(minutes=15)
        s[side] = df[~df.index.duplicated()].sort_index()
    b, a = s["bid"], s["ask"].reindex(s["bid"].index)
    m = pd.DataFrame({c: (b[c] + a[c]) / 2 for c in ["high", "low", "close"]}); m["vol"] = b.volume
    m = m[(m.vol > 0) & (m.index < END + pd.Timedelta(days=3))].dropna()
    return m


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cal = clean_calendar(); cal.to_parquet(f"{OUT}/calendar_clean.parquet")
    print("calendar rows", len(cal), "high", int(cal.high.sum()), "cb", int((cal.cb & cal.high).sum()), "with z", int(cal.z.notna().sum()), flush=True)
    day_rows, ev_rows = [], []
    for p in PAIRS:
        b, q = p[:3].upper(), p[3:].upper(); pip = 0.01 if "jpy" in p else 0.0001
        m = load_m15(p); C = m.close
        # ---- day types
        day = (m.index - pd.Timedelta(minutes=1) + pd.Timedelta(hours=2)).normalize()
        D = m.groupby(day).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("close", "size"))
        D = D[D.n >= 70]; D["range"] = (D.high - D.low) / pip
        D["open"] = D.close.shift(1); D["net"] = (D.close - D.open) / pip
        E = cal[cal.Currency.isin([b, q]) & cal.high].copy()
        E["day"] = (E.utc - pd.Timedelta(minutes=1) + pd.Timedelta(hours=2)).dt.normalize()
        cbday = set(E[E.cb].day); dataday = set(E[~E.cb].day)
        D["type"] = np.where(D.index.isin(cbday), "central bank", np.where(D.index.isin(dataday), "data event", "normal"))
        for typ, g in D.groupby("type"):
            day_rows.append({"pair": p.upper(), "type": typ, "days": len(g), "median range pips": g.range.median(),
                             "median |net| pips": g.net.abs().median()})
        # ---- event windows (high impact data with surprise z, and central-bank items)
        idx = C.index
        for _, e in E.iterrows():
            r = e.utc
            k = idx.searchsorted(r)
            if k < 20 or k + 120 >= len(idx) or abs((idx[k] - r).total_seconds()) > 0 or idx[k - 16] < r - pd.Timedelta(hours=5):
                continue
            sgn = 1.0 if e.Currency == b else -1.0
            pre4 = (C.iloc[k] - C.iloc[k - 16]) / pip            # 4h before release (C at r = close of bar ending at release)
            react = (C.iloc[k + 2] - C.iloc[k]) / pip            # first 30 min
            post4 = (C.iloc[k + 18] - C.iloc[k + 2]) / pip       # next 4h after the reaction
            dpos = D.index.searchsorted(e.day)
            nextday = (D.close.iloc[dpos + 1] - C.iloc[k + 2]) / pip if dpos + 1 < len(D) else np.nan  # to next day's close
            ev_rows.append({"pair": p.upper(), "ccy": e.Currency, "event": e.Event, "utc": r, "cb": e.cb, "z": e.z,
                            "dir": sgn * np.sign(e.z) if pd.notna(e.z) and e.z != 0 else np.nan,
                            "pre4": pre4, "react": react, "post4": post4, "nextday": nextday,
                            "hour_berlin": r.tz_convert("Europe/Berlin").hour})
        print(p, "events", len(ev_rows), flush=True)
    DT = pd.DataFrame(day_rows); EV = pd.DataFrame(ev_rows)
    DT.to_csv(f"{OUT}/day_types.csv", index=False); EV.to_parquet(f"{OUT}/event_windows.parquet")
