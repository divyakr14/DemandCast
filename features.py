"""Direct multi-horizon supervised dataset: one row per (SKU, origin date, horizon).

Origin features use only information available at the origin date; target-date covariates
(promo, price, holiday, calendar) are *known inputs*, so using them is not leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CATEGORIES, HORIZONS, REGIONS

LAGS = [1, 7, 14, 21, 28]
ROLLS = [7, 14, 28]

ORIGIN_FEATURES = (
    [f"lag_{k}" for k in LAGS] + [f"roll_mean_{w}" for w in ROLLS] + ["roll_std_7", "web_trend", "web_trend_lag7",
    "macro_index", "origin_dow", "origin_promo", "sku_num", "cat_code", "region_code"]
)
TARGET_FEATURES = ["t_promo", "t_price", "t_price_ratio", "t_comp_ratio", "t_holiday", "t_dow", "t_month", "t_doy"]
ALL_FEATURES = ORIGIN_FEATURES + TARGET_FEATURES + ["horizon"]


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)
    g = df.groupby("sku_id", group_keys=False)
    for k in LAGS:
        df[f"lag_{k}"] = g["sales"].shift(k - 1)          # lag_1 = sales on origin day itself
    for w in ROLLS:
        df[f"roll_mean_{w}"] = g["sales"].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    df["roll_std_7"] = g["sales"].transform(lambda s: s.rolling(7, min_periods=2).std())
    df["web_trend_lag7"] = g["web_trend"].shift(6)
    df["origin_dow"] = df["date"].dt.dayofweek
    df["origin_promo"] = df["promo"]
    df["sku_num"] = df["sku_id"].str.extract(r"(\d+)").astype(int)
    df["cat_code"] = df["category"].map({c: i for i, c in enumerate(CATEGORIES)}).fillna(-1).astype(int)
    df["region_code"] = df["region"].map({r: i for i, r in enumerate(REGIONS)}).fillna(-1).astype(int)
    return df


def build(df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Return long frame with ALL_FEATURES, `y` (NaN where unknown), `origin_date`, `target_date`."""
    d = _prep(df)
    g = d.groupby("sku_id", group_keys=False)
    parts = []
    for h in horizons:
        p = d[["sku_id", "date"] + ORIGIN_FEATURES].copy()
        p["origin_date"] = p.pop("date")
        p["horizon"] = h
        p["target_date"] = p["origin_date"] + pd.Timedelta(days=h)
        p["y"] = g["sales"].shift(-h)
        p["t_promo"] = g["promo"].shift(-h)
        p["t_price"] = g["price"].shift(-h)
        p["t_price_ratio"] = p["t_price"] / d["price"]
        p["t_comp_ratio"] = g["competitor_price"].shift(-h) / p["t_price"]
        p["t_holiday"] = g["holiday"].shift(-h)
        p["t_dow"] = p["target_date"].dt.dayofweek
        p["t_month"] = p["target_date"].dt.month
        p["t_doy"] = p["target_date"].dt.dayofyear
        parts.append(p)
    out = pd.concat(parts, ignore_index=True)
    return out.dropna(subset=["t_promo", "lag_28"]).reset_index(drop=True)
