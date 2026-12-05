"""Download daily 2Y government yields 2020-06 .. 2023-12 for USD EUR GBP JPY CHF AUD (official sources) for the
v13 rate-differential research. Writes out/yields_2y.parquet (+ per-currency CSV) and prints coverage.
Runs on GitHub Actions (the dev sandbox cannot reach these hosts)."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import macrodata as md  # noqa: E402

import os
START, END = os.environ.get("Y_START", "2020-06-01"), os.environ.get("Y_END", "2023-12-31")


def usd():
    out = []
    for yr in range(int(START[:4]), int(END[:4]) + 1):
        url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
               f"{yr}/all?type=daily_treasury_yield_curve&field_tdr_date_value={yr}&page&_format=csv")
        df = pd.read_csv(io.StringIO(md._get(url).text))
        out.append(pd.Series(df["2 Yr"].values, index=pd.to_datetime(df["Date"], format="%m/%d/%Y")))
    return pd.concat(out)


def eur():
    url = ("https://data-api.ecb.europa.eu/service/data/YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_2Y"
           f"?format=csvdata&startPeriod={START}&endPeriod={END}")
    df = pd.read_csv(io.StringIO(md._get(url).text))
    return pd.Series(df["OBS_VALUE"].astype(float).values, index=pd.to_datetime(df["TIME_PERIOD"]))


def gbp():
    z = zipfile.ZipFile(io.BytesIO(md._get("https://www.bankofengland.co.uk/-/media/boe/files/statistics/yield-curves/glcnominalddata.zip").content))
    names = [n for n in z.namelist() if n.lower().endswith((".xlsx", ".xls"))]
    print("BoE archive files:", names)
    parts = []
    for n in names:
        x = pd.read_excel(io.BytesIO(z.read(n)), sheet_name=None, header=None)
        sheets = [k for k in x if "spot" in k.lower() and "short" not in k.lower()]
        if not sheets:
            continue
        sh = x[sheets[0]]
        hdr = next(i for i in range(min(10, len(sh))) if str(sh.iat[i, 0]).strip().lower().startswith("years"))
        cols = [j for j in range(1, sh.shape[1]) if md._num(sh.iat[hdr, j]) == 2.0]
        body = sh.iloc[hdr + 1:, [0, cols[0]]].dropna()
        body = body[pd.to_datetime(body.iloc[:, 0], errors="coerce").notna()]
        s = pd.Series(pd.to_numeric(body.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(body.iloc[:, 0])).dropna()
        print(f"  {n} sheet {sheets[0]}: {s.index.min()} .. {s.index.max()} ({len(s)})")
        parts.append(s)
    s = pd.concat(parts)
    return s[~s.index.duplicated(keep="last")]


def jpy():
    text = md._get("https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv").content.decode("shift_jis", errors="replace")
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("Date"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])))
    d = pd.to_datetime(df["Date"], format="%Y/%m/%d", errors="coerce")
    s = pd.Series(pd.to_numeric(df["2Y"], errors="coerce").values, index=d.values)
    return s[s.index.notna()].dropna()


def chf():
    print("SNB rendoblid dims:", md._get("https://data.snb.ch/api/cube/rendoblid/dimensions/en").text[:1500])
    df = md._snb_csv(md._get(f"https://data.snb.ch/api/cube/rendoblid/data/csv/en?fromDate={START}&toDate={END}").text)
    dims = [c for c in df.columns if c not in ("Date", "Value")]
    mcol = next(c for c in dims if (df[c] == "2J").any())
    df = df[df[mcol] == "2J"]
    for c in dims:
        if c != mcol and df[c].nunique() > 1:
            vals = sorted(df[c].unique())
            pick = next((v for v in vals if v.upper() in ("CHF", "EID", "EIDG", "BUND")), None)
            print(f"  dim {c} values {vals} -> {pick}")
            if pick is None:
                raise ValueError(f"cannot isolate Confederation series in {c}: {vals}")
            df = df[df[c] == pick]
    return pd.Series(pd.to_numeric(df["Value"], errors="coerce").values, index=pd.to_datetime(df["Date"])).dropna()


def aud():
    return md.aud_2y()


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    out.mkdir(parents=True, exist_ok=True)
    series, failed = {}, {}
    for c, fn in {"USD": usd, "EUR": eur, "GBP": gbp, "JPY": jpy, "CHF": chf, "AUD": aud}.items():
        try:
            s = fn().sort_index()
            s = s[~s.index.duplicated(keep="last")]
            s = s.loc[START:END].astype(float)
            series[c] = s
            s.to_csv(out / f"y2_{c}.csv", header=["y2"])
            print(f"{c}: {len(s)} obs {s.index.min().date()} .. {s.index.max().date()}  min {s.min():.3f} max {s.max():.3f}")
        except Exception as e:  # noqa: BLE001
            failed[c] = f"{type(e).__name__}: {e}"
            print(f"{c}: FAILED {failed[c]}")
    pd.DataFrame(series).to_parquet(out / "yields_2y.parquet")
    if failed:
        sys.exit(f"failed: {failed}")
