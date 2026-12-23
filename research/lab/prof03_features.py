"""PROF03 — point-in-time event / daily-profile features on the H1 grid of pairs_full (until 2025-04-07, the calendar end).
All values use only information known at the H1 bar close t (schedule known in advance; actuals only after release)."""
import numpy as np, pandas as pd
E = "/home/claude/eda/"
P = pd.read_parquet(E + "pairs_full.parquet", columns=["atr_bp", "ret1_bp", "ret4_bp"])
cal = pd.read_parquet(E + "prof02/calendar_clean.parquet")
cal = cal[cal.high]
END = pd.Timestamp("2025-04-07", tz="UTC")
out = []
for pair, g in P.groupby(level="pair"):
    g = g.droplevel("pair"); t = g.index; b, q = pair[:3].upper(), pair[3:].upper()
    f = pd.DataFrame(index=t)
    ev = cal[cal.Currency.isin([b, q])].sort_values("utc")
    NS = 3.6e12
    tn = t.as_unit("ns").asi8
    et = ev.utc.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()

    def hours_to_next(arr, cap):
        i = np.searchsorted(arr, tn, side="right")
        v = np.where(i < len(arr), (arr[np.minimum(i, len(arr) - 1)] - tn) / NS, cap)
        return np.clip(v, 0, cap)

    def hours_since_last(arr, cap):
        k = np.searchsorted(arr, tn, side="right") - 1
        v = np.where(k >= 0, (tn - arr[np.maximum(k, 0)]) / NS, cap)
        return np.clip(v, 0, cap), k
    f["h_to_next_event"] = hours_to_next(et, 168)
    cbt = ev[ev.cb].utc.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()
    f["h_to_next_cb"] = hours_to_next(cbt, 720)
    f["event_next_4h"] = (f.h_to_next_event <= 4).astype(float)
    day = (t - pd.Timedelta(minutes=1) + pd.Timedelta(hours=2)).normalize()
    evday = (ev.utc - pd.Timedelta(minutes=1) + pd.Timedelta(hours=2)).dt.normalize()
    f["today_events"] = pd.Series(day).map(evday.value_counts()).fillna(0).to_numpy()
    f["today_cb"] = pd.Series(day).isin(set(evday[ev.cb])).astype(float).to_numpy()
    for ccy, sgn in ((b, 1.0), (q, -1.0)):
        e = ev[(ev.Currency == ccy) & ev.z.notna()]
        ea = e.utc.dt.tz_convert("UTC").dt.as_unit("ns").astype("int64").to_numpy()
        age, k = hours_since_last(ea, 999)
        z = np.where(k >= 0, e.z.to_numpy()[np.maximum(k, 0)], 0.0)
        f[f"z_last_{'base' if sgn > 0 else 'quote'}"] = sgn * z * np.exp(-age / 24)
    f["z_last_pair"] = f.z_last_base + f.z_last_quote
    f["h_since_event"], _ = hours_since_last(et, 168)
    # pre-release drift: last 4h move in ATR units when an event is due within 2h, else 0
    f["pre_event_drift_atr"] = np.where(f.h_to_next_event <= 2, g.ret4_bp / g.atr_bp, 0.0)
    # daily range budget: range so far today vs median daily range of the last 20 days (in bp of price)
    lr = g.ret1_bp.cumsum()
    dd = pd.DataFrame({"lr": lr.to_numpy(), "day": day}, index=t)
    cmax = dd.groupby("day").lr.cummax(); cmin = dd.groupby("day").lr.cummin()
    rng_so_far = (cmax - cmin)
    daily_rng = dd.groupby("day").lr.agg(lambda x: x.max() - x.min())
    adr20 = daily_rng.rolling(20, min_periods=10).median().shift(1)
    f["range_used_pct"] = (rng_so_far / pd.Series(day, index=t).map(adr20)).clip(upper=4).to_numpy()
    f["move_today_atr"] = ((lr - dd.groupby("day").lr.transform("first")) / g.atr_bp).to_numpy()
    bh = t.tz_convert("Europe/Berlin").hour
    f["session"] = np.select([(bh >= 1) & (bh < 8), (bh >= 8) & (bh < 14), (bh >= 14) & (bh < 18)], [1, 2, 3], 0)
    f["hour_berlin"] = bh
    f.loc[f.index >= END, [c for c in f.columns if c not in ("range_used_pct", "move_today_atr", "session", "hour_berlin")]] = np.nan
    f["pair"] = pair
    out.append(f)
    print(pair, flush=True)
F = pd.concat(out); F.index.name = "time"; F = F.set_index("pair", append=True)
F.astype({c: "float32" for c in F.columns}).to_parquet(E + "feat_prof03.parquet"); print(F.shape)
