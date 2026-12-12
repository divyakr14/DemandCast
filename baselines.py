"""Baselines: moving average (the retailer's current system), seasonal-naive, SARIMA."""
from __future__ import annotations

import numpy as np
import pandas as pd


def moving_average(feat: pd.DataFrame, window: int = 28) -> np.ndarray:
    return feat[f"roll_mean_{window}"].values


def seasonal_naive(df: pd.DataFrame, feat: pd.DataFrame) -> np.ndarray:
    """Value 7k days before the target date (smallest k such that it is <= origin)."""
    s = df.assign(date=pd.to_datetime(df["date"])).set_index(["sku_id", "date"])["sales"]
    out = []
    for sku, od, h in zip(feat["sku_id"], feat["origin_date"], feat["horizon"]):
        k = int(np.ceil(h / 7))
        out.append(s.get((sku, od + pd.Timedelta(days=h - 7 * k)), np.nan))
    return np.array(out, dtype=float)


def sarima_forecast(series: pd.Series, steps: int = 28, order=(1, 0, 1), seasonal=(1, 1, 1, 7)) -> np.ndarray:
    """SARIMA for a single SKU (requires statsmodels). Use on a handful of SKUs - it is slow."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    res = SARIMAX(series.astype(float), order=order, seasonal_order=seasonal,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return np.clip(res.forecast(steps).values, 0, None)
