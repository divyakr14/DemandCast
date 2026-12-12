"""Synthetic FMCG sales: static features, promotions, holidays, web trends, macro index, prices.

Future rows (last MAX_HORIZON days) have NaN sales / web_trend / macro (unknown inputs) but keep
promo, price and holiday (known inputs) - exactly the layout TFT expects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CATEGORIES, DATA_PATH, MAX_HORIZON, REGIONS

HOLIDAYS_MD = {(1, 1), (2, 14), (5, 25), (7, 4), (9, 1), (10, 31), (11, 26), (12, 24), (12, 25), (12, 31)}


def generate(n_skus: int = 60, days: int = 730, start: str = "2024-01-01", seed: int = 7,
             future_days: int = MAX_HORIZON) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    total = days + future_days
    dates = pd.date_range(start, periods=total, freq="D")
    doy, dow = dates.dayofyear.values, dates.dayofweek.values
    holiday = np.array([(d.month, d.day) in HOLIDAYS_MD for d in dates], dtype=int)
    macro = np.cumsum(rng.normal(0, 0.15, total)) + 100          # slow-moving macro index (e.g. CPI)
    frames = []
    for i in range(n_skus):
        cat = CATEGORIES[i % len(CATEGORIES)]
        region = REGIONS[(i // len(CATEGORIES)) % len(REGIONS)]
        level = rng.lognormal(3.2, 0.6)
        trend = rng.normal(0.0002, 0.0003)
        yearly = rng.uniform(0.05, 0.35) * np.sin(2 * np.pi * (doy - rng.uniform(0, 365)) / 365)
        weekly = rng.uniform(0.05, 0.25) * np.where(dow >= 5, 1, -0.3)
        promo = np.zeros(total, dtype=int)
        for s in rng.choice(total - 6, size=max(3, total // 60), replace=False):
            promo[s:s + rng.integers(3, 8)] = 1
        base_price = rng.uniform(2, 25)
        price = base_price * (1 - 0.15 * promo) * (1 + 0.002 * (macro - 100))
        comp_price = base_price * (1 + rng.normal(0, 0.03, total).cumsum() * 0.05)
        web = np.clip(50 + np.cumsum(rng.normal(0, 3, total)), 0, 100)
        web = pd.Series(web).rolling(5, min_periods=1).mean().values
        mean = (level * (1 + trend * np.arange(total)) * (1 + yearly + weekly)
                * (1 + 0.45 * promo) * (1 + 0.5 * holiday) * (1 + 0.004 * (web - 50))
                * (price / base_price) ** -0.8 * (comp_price / price) ** 0.3)
        sales = rng.poisson(np.clip(mean, 0.1, None)).astype(float)
        df = pd.DataFrame({
            "sku_id": f"SKU_{i:04d}", "category": cat, "region": region, "date": dates,
            "sales": sales, "promo": promo, "price": price, "competitor_price": comp_price,
            "holiday": holiday, "web_trend": web, "macro_index": macro,
            "inventory": np.maximum(level * rng.uniform(5, 15) - np.cumsum(sales) % (level * 20), 0),
        })
        df.loc[df.index[-future_days:], ["sales", "web_trend", "macro_index", "inventory"]] = np.nan
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(3)
    return out


if __name__ == "__main__":
    d = generate()
    d.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(d):,} rows, {d.sku_id.nunique()} SKUs -> {DATA_PATH}")
