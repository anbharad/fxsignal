"""CB01: pre-registered out-of-sample test of post-central-bank drift (claude/CB01-central-bank-drift-preregistration.md).
Decision days 2025-04-08..2026-12-15 from official CB pages/announcements. usage: python cb01_oos.py <fx_h1_dir> OUT"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fxsignal import tech  # noqa: E402
H1, OUT = sys.argv[1], sys.argv[2]
DAYS = {
 "USD": "2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10 2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09",
 "EUR": "2025-04-17 2025-06-05 2025-07-24 2025-09-11 2025-10-30 2025-12-18 2026-02-05 2026-03-19 2026-04-30 2026-06-11 2026-07-23 2026-09-10 2026-10-29",
 "GBP": "2025-05-08 2025-06-19 2025-08-07 2025-09-18 2025-11-06 2025-12-18 2026-02-05 2026-03-19 2026-04-30 2026-06-18 2026-07-30 2026-09-17 2026-11-05",
 "JPY": "2025-05-01 2025-06-17 2025-07-31 2025-09-19 2025-10-30 2025-12-19 2026-01-23 2026-03-19 2026-04-28 2026-06-16 2026-07-31 2026-09-18 2026-10-30",
 "CHF": "2025-06-19 2025-09-25 2025-12-11 2026-03-19 2026-06-18 2026-09-24",
 "AUD": "2025-05-20 2025-07-08 2025-08-12 2025-09-30 2025-11-04 2025-12-09 2026-02-03 2026-03-17 2026-05-05 2026-06-16 2026-08-11 2026-09-29 2026-11-03 2026-12-08"}
TIMES = {"USD": ("America/New_York", "14:00", "14:30"), "EUR": ("Europe/Berlin", "14:15", "14:45"),
         "GBP": ("Europe/London", "12:00", "12:00"), "JPY": ("Asia/Tokyo", "12:00", "15:30"),
         "CHF": ("Europe/Zurich", "09:30", "10:00"), "AUD": ("Australia/Sydney", "14:30", "15:30")}
CCY = ["USD", "EUR", "GBP", "JPY", "CHF", "AUD"]
raw = {p: tech.load_h1(H1, p) for p in ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "EURAUD"]}
idx = raw["EURUSD"].index
for h in raw.values():
    idx = idx.union(h.index)
cl = {p: h["m_close"].reindex(idx).ffill() for p, h in raw.items()}
L = pd.DataFrame({"USD": 0.0, "EUR": np.log(cl["EURUSD"]), "GBP": np.log(cl["GBPUSD"]), "JPY": -np.log(cl["USDJPY"]),
                  "CHF": -np.log(cl["USDCHF"]), "AUD": np.log(cl["EURUSD"]) - np.log(cl["EURAUD"])}, index=idx)
L = L[(L.index.dayofweek < 5) & L.notna().all(axis=1).to_numpy() & (L.index >= "2024-06-01")]
SI = L.sub(L.mean(axis=1), axis=0) * 1e4
S, T = SI.to_numpy(), len(SI)
rows, lines = [], []
def log(s=""):
    print(s, flush=True); lines.append(s)
for k, c in enumerate(CCY):
    tz, a, b = TIMES[c]
    for d in DAYS[c].split():
        ta = SI.index.searchsorted(pd.Timestamp(f"{d} {a}", tz=tz).tz_convert("UTC").floor("h"))
        tb = SI.index.searchsorted(pd.Timestamp(f"{d} {b}", tz=tz).tz_convert("UTC").floor("h"))
        t0, t1 = ta - 2, tb + 1
        if t1 + 24 >= T:
            continue
        win = S[t1, k] - S[t0, k]
        rows.append((c, d, win, np.sign(win) * (S[t1 + 24, k] - S[t1, k]), str(SI.index[t1])))
R = pd.DataFrame(rows, columns=["ccy", "day", "win", "f24", "entry_utc"])
m, sd, n = R.f24.mean(), R.f24.std(), len(R)
t = m / (sd / np.sqrt(n))
banks = R.groupby("ccy").f24.mean()
log(f"CB01 out-of-sample 2025-04..2026-12: decisions {n}")
log(f"  mean gross {m:+.2f} bp | t {t:+.2f} (one-sided pass needs >= 1.65) | win {np.mean(R.f24 > 0):.0%} | median {R.f24.median():+.2f}")
log("  per bank: " + ", ".join(f"{c} {v:+.1f} (n={int((R.ccy == c).sum())})" for c, v in banks.items()))
net = R.f24 - 4.3 - 0.41
log(f"  Capital.com net (info only): {net.mean():+.2f} bp | raw-ECN net at ~1.5 bp: {(R.f24 - 1.5 - 0.41).mean():+.2f} bp")
c1, c2, c3 = t >= 1.65, m >= 2.0, (banks > 0).sum() > 3
log(f"  criteria: t>=1.65 {'PASS' if c1 else 'FAIL'} | mean>=2bp {'PASS' if c2 else 'FAIL'} | >50% banks >0 ({(banks > 0).sum()}/6) "
    f"{'PASS' if c3 else 'FAIL'}  =>  {'PASS' if c1 and c2 and c3 else 'FAIL'}")
log("\nAll decisions:")
for r in R.itertuples():
    log(f"  {r.day} {r.ccy}  window {r.win:+7.1f} bp  next 24h with it {r.f24:+7.1f} bp")
Path(OUT).write_text("\n".join(lines))
