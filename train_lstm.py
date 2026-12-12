"""LSTM multi-horizon forecaster (PyTorch): 56-day encoder + known future covariates -> 28-day output."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import DATA_PATH, LSTM_PATH, MAX_HORIZON, METRICS_PATH
from .data_generator import generate
from .metrics import report

ENC = 56
CH = ["sales", "promo", "holiday", "price_rel", "web", "dow_sin", "dow_cos"]


def _arrays(df: pd.DataFrame):
    df = df.sort_values(["sku_id", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["price_rel"] = df["price"] / df.groupby("sku_id")["price"].transform("mean")
    df["web"] = df.groupby("sku_id")["web_trend"].ffill() / 100
    df["dow_sin"] = np.sin(2 * np.pi * df["date"].dt.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["date"].dt.dayofweek / 7)
    out = {}
    for sku, g in df.groupby("sku_id"):
        out[sku] = g
    return out


def build_windows(df: pd.DataFrame, stride: int = 3):
    """X_enc [N,ENC,C], X_fut [N,H,3], static [N,2], y [N,H], scale [N]"""
    Xe, Xf, S, Y, SC, meta = [], [], [], [], [], []
    for sku, g in _arrays(df).items():
        hist = g[g["sales"].notna()]
        n_hist = len(hist)
        scale_all = max(hist["sales"].mean(), 1.0)
        vals = g[CH].copy()
        vals["sales"] = vals["sales"].fillna(0) / scale_all
        arr = vals.values.astype("float32")
        fut_cols = g[["promo", "holiday", "price_rel"]].values.astype("float32")
        static = [g["category"].iloc[0], g["region"].iloc[0]]
        for t in range(ENC, n_hist - MAX_HORIZON + 1, stride):
            Xe.append(arr[t - ENC:t]); Xf.append(fut_cols[t:t + MAX_HORIZON])
            Y.append(g["sales"].values[t:t + MAX_HORIZON] / scale_all); SC.append(scale_all)
            S.append(static); meta.append((sku, g["date"].iloc[t]))
    return np.array(Xe), np.array(Xf), S, np.array(Y, dtype="float32"), np.array(SC, dtype="float32"), meta


def main(epochs: int = 15, hidden: int = 64, val_days: int = 56):
    import torch
    import torch.nn as nn
    from .config import CATEGORIES, REGIONS

    if not DATA_PATH.exists():
        generate().to_csv(DATA_PATH, index=False)
    df = pd.read_csv(DATA_PATH)
    Xe, Xf, S, Y, SC, meta = build_windows(df)
    cat = np.array([CATEGORIES.index(c) for c, _ in S]); reg = np.array([REGIONS.index(r) for _, r in S])
    dates = np.array([m[1] for m in meta])
    cutoff = np.sort(dates)[-1] - pd.Timedelta(days=val_days + MAX_HORIZON)
    tr, va = dates <= cutoff, dates > cutoff

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.ec, self.er = nn.Embedding(len(CATEGORIES), 4), nn.Embedding(len(REGIONS), 3)
            self.lstm = nn.LSTM(len(CH), hidden, num_layers=2, batch_first=True, dropout=0.1)
            self.head = nn.Sequential(nn.Linear(hidden + 7 + MAX_HORIZON * 3, 128), nn.ReLU(),
                                      nn.Linear(128, MAX_HORIZON))

        def forward(self, xe, xf, c, r):
            _, (h, _) = self.lstm(xe)
            z = torch.cat([h[-1], self.ec(c), self.er(r), xf.flatten(1)], 1)
            return torch.relu(self.head(z))

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net, opt = Net().to(dev), None
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=dev)
    data = {k: (T(Xe[m]), T(Xf[m]), T(cat[m], torch.long), T(reg[m], torch.long), T(Y[m])) for k, m in (("tr", tr), ("va", va))}
    n = len(data["tr"][0])
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n, device=dev); tot = 0.0
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            xe, xf, c, r, y = (a[idx] for a in data["tr"])
            loss = nn.functional.smooth_l1_loss(net(xe, xf, c, r), y)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        print(f"epoch {ep + 1}/{epochs} loss={tot / n:.4f}")
    net.eval()
    with torch.no_grad():
        pred = net(*data["va"][:4]).cpu().numpy() * SC[va][:, None]
    true = Y[va] * SC[va][:, None]
    res = {h: report(true[:, h - 1], pred[:, h - 1]) for h in (1, 7, 14, 28)}
    torch.save({"state": net.state_dict(), "hidden": hidden}, LSTM_PATH)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    metrics["lstm"] = res
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print("LSTM validation:", res)


if __name__ == "__main__":
    main()
