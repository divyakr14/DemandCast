"""Tabular multi-horizon quantile models (XGBoost if installed, else sklearn HistGradientBoosting).

One model per (horizon, quantile). p50 is the point forecast; p10/p90 give a probabilistic band.
"""
from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd

from . import features as F
from .baselines import moving_average
from .config import DATA_PATH, GBM_PATH, HORIZONS, METRICS_PATH, QUANTILES
from .data_generator import generate
from .metrics import pinball, report


def make_model(q: float, backend: str):
    if backend == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, n_estimators=300,
                            learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.85,
                            tree_method="hist", n_jobs=-1, random_state=42)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=250, learning_rate=0.06,
                                         max_leaf_nodes=31, random_state=42)


def pick_backend(requested: str | None = None) -> str:
    if requested in ("xgb", "hgb"):
        return requested
    try:
        import xgboost  # noqa: F401
        return "xgb"
    except ImportError:
        return "hgb"


def main(val_days: int = 56, backend: str | None = None) -> dict:
    backend = pick_backend(backend)
    if not DATA_PATH.exists():
        generate().to_csv(DATA_PATH, index=False)
    raw = pd.read_csv(DATA_PATH)
    feat = F.build(raw).dropna(subset=["y"])
    feat = feat.dropna(subset=["roll_std_7", "web_trend_lag7"])
    last = feat["target_date"].max()
    cutoff = last - pd.Timedelta(days=val_days)
    tr = feat[feat["target_date"] <= cutoff - pd.Timedelta(days=max(HORIZONS))]   # no target overlap with val
    va = feat[feat["target_date"] > cutoff]
    models, results = {}, {"backend": backend, "horizons": {}}
    base_all, model_all, y_all = [], [], []
    for h in HORIZONS:
        trh, vah = tr[tr["horizon"] == h], va[va["horizon"] == h]
        preds = {}
        for q in QUANTILES:
            m = make_model(q, backend).fit(trh[F.ALL_FEATURES], trh["y"])
            models[(h, q)] = m
            preds[q] = np.clip(m.predict(vah[F.ALL_FEATURES]), 0, None)
        y = vah["y"].values
        base = moving_average(vah)
        res_m, res_b = report(y, preds[0.5]), report(y, base)
        res = {"model": res_m, "baseline_moving_avg": res_b,
               "wmape_improvement_pct": round((res_b["wmape"] - res_m["wmape"]) / res_b["wmape"] * 100, 1),
               "pinball_p10": round(pinball(y, preds[0.1], 0.1), 3),
               "pinball_p90": round(pinball(y, preds[0.9], 0.9), 3),
               "p10_p90_coverage": round(float(np.mean((y >= preds[0.1]) & (y <= preds[0.9]))), 3)}
        results["horizons"][h] = res
        base_all.append(base); model_all.append(preds[0.5]); y_all.append(y)
        print(f"h={h:2d}  WMAPE model={res_m['wmape']:.3f} baseline={res_b['wmape']:.3f} "
              f"improvement={res['wmape_improvement_pct']}%  coverage80={res['p10_p90_coverage']}")
    y_all, m_all, b_all = map(np.concatenate, (y_all, model_all, base_all))
    results["overall"] = {"model_wmape": report(y_all, m_all)["wmape"], "baseline_wmape": report(y_all, b_all)["wmape"]}
    results["overall"]["improvement_pct"] = round(
        (results["overall"]["baseline_wmape"] - results["overall"]["model_wmape"])
        / results["overall"]["baseline_wmape"] * 100, 1)
    results["overall"]["target_15_to_20pct_met"] = bool(results["overall"]["improvement_pct"] >= 15)
    joblib.dump({"models": models, "features": F.ALL_FEATURES, "backend": backend,
                 "train_wmape": results["overall"]["model_wmape"]}, GBM_PATH)
    METRICS_PATH.write_text(json.dumps(results, indent=2))
    print("Overall:", results["overall"])
    return results


if __name__ == "__main__":
    main(backend=sys.argv[1] if len(sys.argv) > 1 else None)
