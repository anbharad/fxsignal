"""F01 — forward paper test of the 4h expected-bp rule (see forward/f01/PREREG.md). Paper only: never places orders.

usage:
  python forward/f01/f01.py train <pairs_features.parquet> <state_dir> <YYYY-MM> [--train-end ISO]
  python forward/f01/f01.py run   <pairs_features.parquet> <state_dir>
State dir (branch f01-journal) holds models/ and the journal outputs.
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
FORWARD_START = pd.Timestamp("2026-12-22 00:00", tz="UTC")
H = 4
PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=300, num_leaves=31, min_child_samples=500,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=2,
              random_state=0)
FIN_BP_NIGHT = 150 / 365
NOTIONAL_EUR = 10_000  # illustration only: P&L in EUR per trade at EUR 10k notional
VARIANTS = {  # name: (cost model, margin bp, bias-centred p)
    "PRIMARY_cc_m2": ("cc", 2.0, False),
    "S1_cc_m1": ("cc", 1.0, False),
    "S2_ecn_m2": ("ecn", 2.0, False),
    "S3_cc_m2_centred": ("cc", 2.0, True),
}


def feature_list(P):
    dropped = set(pd.read_csv(HERE / "static/features_dropped.csv", index_col=0).index)
    return [c for c in P.columns if not c.startswith("y_") and c not in dropped and not c.startswith("cs_F_")]


def design(P, feats, pairs):
    X = P[feats].astype("float32")
    X["pair_id"] = pd.Categorical(P.index.get_level_values("pair"), categories=pairs).codes
    return X


def train(P, state, month, train_end=None):
    ms = pd.Timestamp(f"{month}-01", tz="UTC")
    end = pd.Timestamp(train_end, tz="UTC") if train_end else ms - pd.Timedelta(hours=H + 1)
    feats = feature_list(P)
    pairs = sorted(P.index.get_level_values("pair").unique())
    pos = P.groupby(level="pair").cumcount().to_numpy()
    t = P.index.get_level_values("time")
    lab_time = t + pd.Timedelta(hours=H)
    m = (pos % H == 0) & P.y_4.notna().to_numpy() & (P.y_4.to_numpy() != 0) & (lab_time <= end) & \
        (t >= pd.Timestamp("2010-03-01", tz="UTC"))
    D = P[m]
    mdl = lgb.LGBMClassifier(**PARAMS).fit(design(D, feats, pairs), (D.y_4 > 0).astype(int), categorical_feature=["pair_id"])
    c = float(np.nanmedian(np.abs(D.y_4) / D.atr_bp))
    (state / "models").mkdir(parents=True, exist_ok=True)
    mdl.booster_.save_model(str(state / "models" / f"model_{month}.txt"))
    meta = {"month": month, "train_label_end": str(end), "rows": int(len(D)), "c_size": c, "features": feats,
            "pairs": pairs, "params": PARAMS, "trained_at": str(pd.Timestamp.now(tz="UTC"))}
    (state / "models" / f"model_{month}.json").write_text(json.dumps(meta, indent=1))
    print(f"trained model_{month}: rows {len(D)}, label end {end}, c {c:.3f}")


def pip_bp_series(F):
    import glob, os
    dirs = os.environ.get("RAW_DIRS", "").split(":")
    out = pd.Series(np.nan, index=F.index)
    for pair in F.index.get_level_values("pair").unique():
        fs = [f for d in dirs if d for f in glob.glob(f"{d}/{pair}-h1-bid-202[6-9]*.csv*") if os.path.getsize(f) > 60]
        if not fs:
            continue
        b = pd.concat([pd.read_csv(f, usecols=["timestamp", "close"]) for f in fs]).drop_duplicates("timestamp")
        b.index = pd.to_datetime(b.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=1)
        close = b.close.sort_index()
        sel = F.index.get_level_values("pair") == pair
        lv = close.reindex(F.index.get_level_values("time")[sel], method="ffill").to_numpy()
        out[sel] = (0.01 if "jpy" in pair else 0.0001) / lv * 1e4
    return out.to_numpy()


def run(P, state):
    t_all = P.index.get_level_values("time")
    F = P[t_all >= FORWARD_START - pd.Timedelta(days=40)].copy()  # 40d buffer for the centring window
    tF = F.index.get_level_values("time")
    F["p"] = np.nan
    F["c"] = np.nan
    months = pd.period_range(tF.min().tz_convert(None).to_period("M"), tF.max().tz_convert(None).to_period("M"), freq="M")
    avail = sorted(f.stem[6:] for f in (state / "models").glob("model_*.txt"))
    for mo in months:
        sel = (tF.tz_convert(None).to_period("M") == mo)
        if not sel.any():
            continue
        use = [m for m in avail if m <= str(mo)] or avail[:1]  # latest model not newer than the month
        f = state / "models" / f"model_{use[-1]}.txt"
        meta = json.loads(f.with_suffix(".json").read_text())
        period_start = max(pd.Timestamp(str(mo.start_time), tz="UTC"), FORWARD_START)
        if tF[sel].max() >= FORWARD_START:
            assert pd.Timestamp(meta["train_label_end"]) < period_start, f"{f.name} saw data from its use period"
        booster = lgb.Booster(model_file=str(f))
        F.loc[sel, "p"] = booster.predict(design(F[sel], meta["features"], meta["pairs"]))
        F.loc[sel, "c"] = meta["c_size"]
    # bias-centred probability: subtract the median p of the previous 30 days (all pairs) and add 0.5
    pm = F["p"].groupby(level="time").median().sort_index()
    roll = pm.rolling("30D", closed="left").median()
    F["p_centred"] = F["p"] - roll.reindex(tF).to_numpy() + 0.5
    F = F[tF >= FORWARD_START]
    if F.empty:
        print("no forward bars yet"); write_outputs(state, pd.DataFrame(), F); return
    pairs = F.index.get_level_values("pair")
    # pip value in bp from the bid close of each bar (raw Dukascopy files)
    F["pip_bp"] = pip_bp_series(F)
    F["cost_cc"] = np.maximum(1.8 * F.pip_bp, 1.5 * F.spread_bp)
    F["cost_ecn"] = F.spread_bp + 0.7
    trades = []
    for name, (cm, margin, centred) in VARIANTS.items():
        pcol = "p_centred" if centred else "p"
        for pair, g in F.groupby(level="pair"):
            g = g.droplevel("pair").sort_index()
            times = g.index
            busy_until = pd.Timestamp("1970-01-01", tz="UTC")
            for i, (ts, r) in enumerate(g.iterrows()):
                if ts < busy_until or not np.isfinite(r[pcol]) or not np.isfinite(r.atr_bp):
                    continue
                exp = (2 * r[pcol] - 1) * r.c * r.atr_bp
                cost = r.cost_cc if cm == "cc" else r.cost_ecn
                if abs(exp) <= cost + margin:
                    continue
                side = int(np.sign(exp))
                exit_t = times[i + H] if i + H < len(times) else pd.NaT
                busy_until = exit_t if pd.notna(exit_t) else pd.Timestamp("2100-01-01", tz="UTC")
                done = pd.notna(exit_t) and np.isfinite(r.y_4)
                fin = 0.0
                if cm == "cc" and done:
                    nights = pd.date_range(ts.floor("D") + pd.Timedelta(hours=22), exit_t, freq="D")
                    fin = sum(1 for n in nights if ts < n <= exit_t) * FIN_BP_NIGHT
                pnl = side * r.y_4 - cost - fin if done else np.nan
                trades.append({"variant": name, "pair": pair, "signal_time": ts, "exit_time": exit_t,
                               "side": "LONG" if side > 0 else "SHORT", "p": round(r[pcol], 4),
                               "exp_bp": round(exp, 2), "cost_bp": round(cost, 2), "fin_bp": round(fin, 2),
                               "gross_bp": round(side * r.y_4, 2) if done else np.nan,
                               "net_bp": round(pnl, 2) if done else np.nan,
                               "net_eur_10k": round(pnl / 1e4 * NOTIONAL_EUR, 2) if done else np.nan,
                               "status": "closed" if done else "open"})
    T = pd.DataFrame(trades).sort_values(["variant", "signal_time"]) if trades else pd.DataFrame()
    write_outputs(state, T, F)


def stats(x):
    n = len(x)
    if n == 0:
        return {"trades": 0}
    sd = x.std() if n > 1 else np.nan
    return {"trades": n, "hit": round((x > 0).mean(), 3), "avg_bp": round(x.mean(), 2), "sd_bp": round(sd, 1),
            "t": round(x.mean() / sd * np.sqrt(n), 2) if n > 1 and sd > 0 else np.nan,
            "sum_bp": round(x.sum(), 1), "eur_10k_notional": round(x.sum() / 1e4 * NOTIONAL_EUR, 0)}


def write_outputs(state, T, F):
    state.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    lines = [f"# F01 forward paper test — status {now:%Y-%m-%d %H:%M} UTC", "",
             "Paper only. Rule frozen in forward/f01/PREREG.md (main). Forward start 2026-12-22 00:00 UTC.", ""]
    if not T.empty:
        T.to_csv(state / "journal_trades.csv", index=False)
        closed = T[T.status == "closed"]
        S = pd.DataFrame({v: stats(closed[closed.variant == v].net_bp) for v in VARIANTS}).T
        S.to_csv(state / "summary.csv")
        lines += ["## Closed trades by variant", "", S.to_markdown(), ""]
        if not closed.empty:
            mon = closed.assign(month=pd.to_datetime(closed.signal_time).dt.strftime("%Y-%m")) \
                .pivot_table(index="month", columns="variant", values="net_bp", aggfunc=["count", "mean"]).round(2)
            lines += ["## By month (count / mean net bp)", "", mon.to_markdown(), ""]
        op = T[T.status == "open"]
        lines += [f"Open paper positions: {len(op)}", ""]
        lines += ["## Last 15 primary trades", "",
                  T[T.variant == "PRIMARY_cc_m2"].tail(15).drop(columns="variant").to_markdown(index=False), ""]
    else:
        lines += ["No trades yet.", ""]
    lines += [f"Forward bars processed: {F.index.get_level_values('time').nunique() if len(F) else 0}; "
              f"last bar: {F.index.get_level_values('time').max() if len(F) else '-'}"]
    (state / "STATUS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd, feat_path, state = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    P = pd.read_parquet(feat_path)
    if cmd == "train":
        te = sys.argv[sys.argv.index("--train-end") + 1] if "--train-end" in sys.argv else None
        train(P, state, sys.argv[4], te)
    elif cmd == "run":
        run(P, state)
