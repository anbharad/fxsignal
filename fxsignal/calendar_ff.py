"""Forex Factory calendar loader (cleaned times + point-in-time surprise z). Extracted from research/lab/ev02_run.py."""
import re
import numpy as np
import pandas as pd

CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
TZ = {"USD": "America/New_York", "EUR": "Europe/Berlin", "GBP": "Europe/London", "JPY": "Asia/Tokyo",
      "CHF": "Europe/Zurich", "AUD": "Australia/Sydney"}
CB = re.compile(r"Rate$|Rate Statement|Statement|Press Conference|Policy Assessment|Bank Rate|Cash Rate|"
                r"Overnight Call|Refinancing|Funds Rate|Libor Rate|Monetary Policy Summary|Outlook Report", re.I)


def log(s=""):
    print(s, flush=True)


def load(CAL):
    # ---------------- calendar
    c = pd.read_csv(CAL)
    c = c[c.Currency.isin(CCY) & c.Impact.isin(["High Impact Expected", "Medium Impact Expected"])].copy()
    c["ld"] = c.DateTime.str[:10]
    c = c[c.ld >= "2012-06-01"]
    c["placeholder"] = c.DateTime.str[11:19].eq("00:00:00")
    c["utc_raw"] = pd.to_datetime(c.DateTime, utc=True, format="ISO8601")
    c["lt"] = ""
    for ccy, g in c.groupby("Currency"):
        c.loc[g.index, "lt"] = g.utc_raw.dt.tz_convert(TZ[ccy]).dt.strftime("%H:%M")
    c["yr"] = c.ld.str[:4]
    ok = c[~c.placeholder]
    mode_y = ok.groupby(["Currency", "Event", "yr"])["lt"].agg(lambda x: x.mode().iloc[0])
    mode_a = ok.groupby(["Currency", "Event"])["lt"].agg(lambda x: x.mode().iloc[0])
    fill = []
    for i, r in c[c.placeholder].iterrows():
        k = (r.Currency, r.Event, r.yr)
        fill.append(mode_y.get(k, mode_a.get((r.Currency, r.Event), np.nan)))
    c.loc[c.placeholder, "lt"] = fill
    n_drop = c["lt"].isna().sum()
    c = c.dropna(subset=["lt"])
    c["utc"] = [pd.Timestamp(f"{d} {t}", tz=TZ[k]).tz_convert("UTC") if r else u
                for d, t, k, r, u in zip(c.ld, c["lt"], c.Currency, c.placeholder, c.utc_raw)]
    log(f"Calendar rows (high+medium, 6 ccys, 2012-06..2025-04): {len(c)} | placeholder times filled "
        f"{int(c.placeholder.sum())} | dropped (no usual time known) {n_drop}")


    # surprise
    def num(s):
        if not isinstance(s, str):
            return np.nan
        s = s.strip().replace(",", "").replace("<", "").replace(">", "")
        m = re.match(r"^(-?[\d.]+)\s*([%KMBT]?)", s)
        return float(m.group(1)) * {"": 1, "%": 1, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[m.group(2)] if m else np.nan


    c["act"], c["fc"] = c.Actual.map(num), c.Forecast.map(num)
    c["sgn"] = np.where(c.Detail.fillna("").str.contains("'Actual' less than 'Forecast' is good"), -1.0, 1.0)
    c["raw"] = (c.act - c.fc) * c.sgn
    c = c.sort_values("utc")
    c["sd"] = c.groupby(["Currency", "Event"]).raw.transform(lambda x: x.shift(1).expanding(6).std())
    c["z"] = (c.raw / c.sd).clip(-5, 5)
    c.loc[c.sd <= 0, "z"] = np.nan
    c["cb"] = c.Event.str.contains(CB)
    c["high"] = c.Impact.eq("High Impact Expected")

    return c
