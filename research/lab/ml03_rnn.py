"""ML03 RNNs (LSTM, GRU) on raw per-bar sequences (last 64 H4 bars, 8 inputs per bar), same labels/walk-forward as ML01.
Runs on GitHub Actions (CPU). Training window: the 3 years before each test year (purged 6 days), 4 epochs.
Plant test first: label = sign(sum of the last 3 bar returns) + noise; the RNN must recover it.
usage: python research/lab/ml03_rnn.py research/ml03_bundle out/preds_rnn.csv.gz
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

B, OUTF = sys.argv[1], sys.argv[2]
torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)
L = 64
rows = pd.read_csv(f"{B}/rows.csv.gz")
rows["time"] = pd.to_datetime(rows["time"], utc=True)
S = dict(np.load(f"{B}/seq.npz"))
rows = rows[rows.t >= L].reset_index(drop=True)
print("rows", len(rows), flush=True)


def batch_seq(idx):
    out = np.empty((len(idx), L, 8), np.float32)
    for k, (p, t) in enumerate(zip(rows.pair.to_numpy()[idx], rows.t.to_numpy()[idx])):
        out[k] = S[p][t - L + 1:t + 1]
    return torch.from_numpy(out)


class Net(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.rnn = (nn.LSTM if cell == "LSTM" else nn.GRU)(8, 32, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        o, _ = self.rnn(x)
        return self.head(self.drop(o[:, -1])).squeeze(-1)


def fit_predict(cell, tr_idx, te_idx, y, epochs=4):
    net = Net(cell)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        net.train()
        perm = np.random.permutation(tr_idx)
        for s in range(0, len(perm), 512):
            ib = perm[s:s + 512]
            opt.zero_grad()
            loss = lossf(net(batch_seq(ib)), yt[ib])
            loss.backward()
            opt.step()
    net.eval()
    ps = []
    with torch.no_grad():
        for s in range(0, len(te_idx), 4096):
            ps.append(torch.sigmoid(net(batch_seq(te_idx[s:s + 4096]))).numpy())
    return np.concatenate(ps)


def windows(yr):
    s0 = pd.Timestamp(f"{yr}-01-01", tz="UTC")
    tr = np.flatnonzero((rows.time < s0 - pd.Timedelta(days=6)) & (rows.time >= s0 - pd.DateOffset(years=3)))
    te = np.flatnonzero(rows.yr == yr)
    return tr, te


# plant test (one year): label depends on the last 3 bar returns
r3 = np.array([S[p][t - 2:t + 1, 0].sum() for p, t in zip(rows.pair, rows.t)])
yplant = ((r3 / 3 + np.random.normal(0, 1, len(rows))) > 0).astype(np.float32)
tr, te = windows(2017)
for cell in ("LSTM", "GRU"):
    p = fit_predict(cell, tr, te, yplant)
    print(f"{cell} plant test AUC {roc_auc_score(yplant[te], p):.3f} (oracle {roc_auc_score(yplant[te], r3[te]):.3f})", flush=True)

out = rows[["pair", "t"]].copy()
y = rows.y.to_numpy(np.float32)
for cell in ("LSTM", "GRU"):
    pr = np.full(len(rows), np.nan)
    t0 = time.time()
    for yr in range(2013, 2024):
        tr, te = windows(yr)
        pr[te] = fit_predict(cell, tr, te, y)
        print(f"{cell} {yr}: train {len(tr)} test {len(te)} AUC {roc_auc_score(y[te], pr[te]):.3f} ({time.time() - t0:.0f}s)", flush=True)
    mk = ~np.isnan(pr)
    act = mk & ((pr >= 0.55) | (pr <= 0.45))
    print(f"{cell} OOS 2013-23 AUC {roc_auc_score(y[mk], pr[mk]):.3f} | active {act.sum() / mk.sum():.1%} | "
          f"hit when active {((pr[act] >= .5) == y[act]).mean():.3f}", flush=True)
    out[f"p_{cell}"] = pr
out.to_csv(OUTF, index=False)
