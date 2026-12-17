"""Post-hoc sensitivity (NOT part of the pass/fail decision): exclude EUR/CHF during the SNB floor
(2011-09-06 .. 2015-01-16) from strategy trades and from random-baseline entry bars; also gross without top 1% trades."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from fxsignal import tech
import t_run
PEG0, PEG1 = pd.Timestamp("2011-09-06", tz="UTC"), pd.Timestamp("2015-01-16", tz="UTC")
rng = np.random.default_rng(99)

def main(data_dir, rep="reports/T"):
    tr = pd.read_csv(f"{rep}/trades.csv.gz"); tr["t_entry"] = pd.to_datetime(tr["t_entry"], utc=True)
    peg = (tr.pair == "EURCHF") & (tr.t_entry >= PEG0) & (tr.t_entry < PEG1)
    bars = {p: tech.build_bars(tech.load_h1(data_dir, p), p) for p in tech.PAIRS}
    arr = {p: t_run.arrays(b) for p, b in bars.items()}
    out = {}
    for name in t_run.STRATS:
        dev = tr[(tr.strategy == name) & (tr.period == "dev") & ~peg]
        lo, hi, p = t_run.boot(dev, "R_cfd")
        k = float(dev.r_atr.median()); res = np.zeros(300)
        per = {}
        for pair, g in dev.groupby("pair"):
            b, A = bars[pair], arr[pair]; sp = tech.make_spec(name, b)
            tt = pd.DatetimeIndex(b.h4["t_open"].values).tz_localize("UTC")
            ok = np.flatnonzero((tt >= t_run.START) & (tt < t_run.DEV_END))[:-1]
            if pair == "EURCHF":
                ok = ok[(tt[ok] < PEG0) | (tt[ok] >= PEG1)]
            per[pair] = (g.d.values, ok, sp, A)
        for r in range(300):
            tot = cnt = 0
            for pair, (dirs, ok, sp, A) in per.items():
                ts = rng.choice(ok, size=len(dirs)).astype(np.int64); ds = rng.permutation(dirs).astype(np.int64)
                rr = tech.run_random(ts, ds, k, A["o4"], A["h4h"], A["l4l"], A["c4"], A["atr4"], A["h1s"], A["h1e"],
                                     A["mo"], A["mh"], A["ml"], sp.exit_long.astype(bool), sp.exit_short.astype(bool),
                                     sp.trail_mode, sp.k_trail, sp.target_r)
                rr = rr[~np.isnan(rr)]; tot += rr.sum(); cnt += len(rr)
            res[r] = tot / cnt
        q = dev.R_gross.quantile(0.99)
        val = tr[(tr.strategy == name) & (tr.period == "val")]
        out[name] = dict(n=int(len(dev)), gross=dev.R_gross.mean(), cfd=dev.R_cfd.mean(), cfd_ci=[lo, hi], p=p,
                         rnd_mean=res.mean(), rnd_p95=float(np.percentile(res, 95)),
                         gross_wo_top1pct=dev[dev.R_gross < q].R_gross.mean(),
                         cfd_wo_top1pct=dev[dev.R_gross < q].R_cfd.mean(),
                         val_cfd=val.R_cfd.mean())
        print(name, {k2: (round(v, 3) if isinstance(v, float) else v) for k2, v in out[name].items()}, flush=True)
    Path(f"{rep}/sensitivity_ex_eurchf_peg.json").write_text(json.dumps(out, indent=1, default=float))

if __name__ == "__main__":
    main(*sys.argv[1:])
