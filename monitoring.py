"""Data drift (PSI) and live forecast-accuracy monitoring -> automated retraining trigger."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import features as F
from .config import DATA_PATH, DRIFT_STATE, HORIZONS, PSI_THRESHOLD, WMAPE_DEGRADATION
from .forecast import load_bundle
from .metrics import wmape


def psi(expected, actual, bins: int = 10) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.2 moderate, >0.2 significant drift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(df: pd.DataFrame, recent_days: int = 28) -> dict:
    """PSI on stationary transforms (SKU-normalised sales, daily change in web trend)."""
    hist = df[df["sales"].notna()].sort_values(["sku_id", "date"]).copy()
    g = hist.groupby("sku_id")
    hist["sales_rel"] = hist["sales"] / g["sales"].transform("mean")
    hist["web_diff"] = g["web_trend"].diff()
    cutoff = hist["date"].max() - pd.Timedelta(days=recent_days)
    ref, cur = hist[hist["date"] <= cutoff], hist[hist["date"] > cutoff]
    return {c: round(psi(ref[c], cur[c]), 4) for c in ("sales_rel", "web_diff")}


def live_wmape(df: pd.DataFrame, bundle) -> float:
    """Backtest the deployed model on the most recent days whose actuals are now known."""
    feat = F.build(df)
    feat = feat.dropna(subset=["y"])
    recent = feat[feat["target_date"] > feat["target_date"].max() - pd.Timedelta(days=28)]
    ys, ps = [], []
    for h in HORIZONS:
        r = recent[recent["horizon"] == h]
        if r.empty:
            continue
        ys.append(r["y"].values)
        ps.append(np.clip(bundle["models"][(h, 0.5)].predict(r[bundle["features"]]), 0, None))
    return wmape(np.concatenate(ys), np.concatenate(ps))


def check_retrain(df: pd.DataFrame | None = None) -> dict:
    df = df if df is not None else pd.read_csv(DATA_PATH, parse_dates=["date"])
    bundle = load_bundle()
    drift = drift_report(df)
    live = live_wmape(df, bundle)
    degraded = live > bundle["train_wmape"] * (1 + WMAPE_DEGRADATION)
    drifted = max(drift.values()) > PSI_THRESHOLD
    state = {"psi": drift, "live_wmape": round(live, 4), "train_wmape": bundle["train_wmape"],
             "accuracy_degraded": bool(degraded), "data_drift": bool(drifted), "retrain": bool(degraded or drifted)}
    DRIFT_STATE.write_text(json.dumps(state, indent=2))
    return state
