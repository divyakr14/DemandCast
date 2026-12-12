"""Turn a probabilistic forecast into reorder recommendations."""
from __future__ import annotations

import numpy as np

Z_80 = 1.2816   # p10..p90 spans +/-1.2816 sigma for a normal


def recommend_reorder(forecast: list[dict], on_hand: float, lead_time_days: int = 7, service_level_z: float = 1.65) -> dict:
    """Pick the forecast horizon closest to the lead time, convert to daily mean & sigma."""
    f = min(forecast, key=lambda r: abs(r["horizon_days"] - lead_time_days))
    h = max(f["horizon_days"], 1)
    daily_mean = f["p50"]                       # forecasts are per-day demand at that horizon
    sigma = max((f["p90"] - f["p10"]) / (2 * Z_80), 0.0)
    demand_lt = daily_mean * lead_time_days
    safety = service_level_z * sigma * np.sqrt(lead_time_days)
    rop = demand_lt + safety
    return {"daily_demand_p50": round(daily_mean, 2), "safety_stock": round(float(safety), 1),
            "reorder_point": round(float(rop), 1), "on_hand": on_hand,
            "reorder_now": bool(on_hand <= rop), "suggested_order_qty": round(float(max(rop + daily_mean * 14 - on_hand, 0)), 0),
            "basis_horizon_days": h}
