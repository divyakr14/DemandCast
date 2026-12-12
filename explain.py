"""Forecast-driver explainability: SHAP (XGBoost backend) or permutation importance (fallback)."""
from __future__ import annotations

import pandas as pd

from . import features as F
from .config import DATA_PATH, REPORT_DIR
from .forecast import load_bundle


def explain(horizon: int = 7, n: int = 3000) -> pd.DataFrame:
    bundle = load_bundle()
    model = bundle["models"][(horizon, 0.5)]
    feat = F.build(pd.read_csv(DATA_PATH)).dropna(subset=["y"])
    sample = feat[feat["horizon"] == horizon].sample(min(n, (feat["horizon"] == horizon).sum()), random_state=0)
    X, y = sample[bundle["features"]], sample["y"]
    try:
        if bundle["backend"] != "xgb":
            raise ImportError
        import numpy as np
        import shap
        sv = shap.TreeExplainer(model).shap_values(X)
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns, name="mean_abs_shap")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            shap.summary_plot(sv, X, show=False)
            plt.tight_layout(); plt.savefig(REPORT_DIR / f"shap_h{horizon}.png", dpi=130); plt.close()
        except Exception:
            pass
    except ImportError:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(model, X, y, n_repeats=3, random_state=0, scoring="neg_mean_absolute_error")
        imp = pd.Series(r.importances_mean, index=X.columns, name="perm_importance")
    imp = imp.sort_values(ascending=False)
    imp.to_csv(REPORT_DIR / f"feature_importance_h{horizon}.csv")
    return imp


if __name__ == "__main__":
    print(explain().head(15))
