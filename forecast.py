"""Inference helpers shared by the API, dashboard and notebooks."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from . import features as F
from .config import DATA_PATH, GBM_PATH, HORIZONS, QUANTILES

_cache: dict = {}


def load_bundle(path=GBM_PATH):
    if path not in _cache:
        _cache[path] = joblib.load(path)
    return _cache[path]


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def last_observed_date(df: pd.DataFrame, sku_id: str) -> pd.Timestamp:
    s = df[(df["sku_id"] == sku_id) & df["sales"].notna()]
    if s.empty:
        raise KeyError(f"unknown sku_id {sku_id}")
    return s["date"].max()


def forecast_sku(df: pd.DataFrame, sku_id: str, as_of=None, horizons=None, bundle=None) -> list[dict]:
    bundle = bundle or load_bundle()
    horizons = horizons or HORIZONS
    sub = df[df["sku_id"] == sku_id]
    as_of = pd.Timestamp(as_of) if as_of is not None else last_observed_date(df, sku_id)
    feat = F.build(sub, horizons=horizons)
    feat = feat[feat["origin_date"] == as_of]
    out = []
    for h in horizons:
        row = feat[feat["horizon"] == h]
        if row.empty:
            continue
        X = row[bundle["features"]]
        p = {q: float(max(bundle["models"][(h, q)].predict(X)[0], 0)) for q in QUANTILES}
        lo, med, hi = sorted(p.values())   # repair any quantile crossing
        out.append({"horizon_days": h, "target_date": str(row["target_date"].iloc[0].date()),
                    "p10": round(lo, 2), "p50": round(med, 2), "p90": round(hi, 2)})
    return out
