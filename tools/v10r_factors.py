"""v10-R: daily per-currency macro factor scores using the live scoring code on v15 point-in-time inputs.
usage: python tools/v10r_factors.py <macro_dir> <out.parquet> <start> <end>"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fxsignal import macro_replay as mr, replay  # noqa: E402
from fxsignal.macro import score_currency, vix_regime, CurrencyInputs  # noqa: E402

M, out, a, b = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
y = pd.read_parquet("/home/claude/fxpre/y2/yields_2y.parquet").combine_first(pd.read_parquet("/home/claude/fxmacro/y2/yields_2y.parquet"))
mh = mr.MacroHistory(y, pd.read_parquet(M / "policy_rates.parquet"), pd.read_parquet(M / "cpi_yoy.parquet"),
                     pd.read_parquet(M / "vix.parquet")["vix"], pd.read_parquet(M / "cot_net.parquet"))
rows = []
for d in replay.trading_days(a, b):
    mi = mh.inputs(d)
    regime = vix_regime(mi.vix_close, mi.vix_5d_change) if mi.vix_close is not None else None
    for c, x in mi.currencies.items():
        cs = score_currency(c, x or CurrencyInputs(), regime, True, False)
        rows.append({"date": pd.Timestamp(d), "ccy": c, **{k: cs.factors.get(k) for k in ("CB", "2Y", "INF", "RSK", "POS")},
                     "blocked": cs.blocked, "missing": ",".join(cs.missing), "live_score": cs.score, "regime": regime})
df = pd.DataFrame(rows)
df.to_parquet(out)
print(len(df), "rows", df.date.nunique(), "days; blocked share by ccy:")
print(df.groupby("ccy").blocked.mean().round(3).to_dict())
print(df[df.blocked].missing.value_counts().head(8).to_dict())
