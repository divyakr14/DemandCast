import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from demandcast import features as F
from demandcast.data_generator import generate
from demandcast.inventory import recommend_reorder
from demandcast.metrics import pinball, wmape
from demandcast.monitoring import psi


def test_metrics():
    assert wmape([10, 10], [10, 10]) == 0
    assert abs(wmape([10, 10], [5, 15]) - 0.5) < 1e-9
    assert pinball([10], [10], 0.5) == 0


def test_data_has_future_known_covariates():
    df = generate(n_skus=3, days=120, future_days=28)
    fut = df.groupby("sku_id").tail(28)
    assert fut["sales"].isna().all() and fut["promo"].notna().all()


def test_features_no_leakage_and_future_rows():
    df = generate(n_skus=2, days=120)
    feat = F.build(df, horizons=[7])
    row = feat[(feat["sku_id"] == "SKU_0000") & (feat["origin_date"] == feat["origin_date"].min() + __import__("pandas").Timedelta(days=40))].iloc[0]
    sub = df[df["sku_id"] == "SKU_0000"].reset_index(drop=True)
    i = sub.index[sub["date"] == str(row["origin_date"].date())][0] if sub["date"].dtype == object else sub.index[sub["date"] == row["origin_date"]][0]
    assert row["y"] == sub.loc[i + 7, "sales"]               # target is 7 days ahead
    assert row["lag_1"] == sub.loc[i, "sales"]               # lag_1 is the origin day, never the future
    last_origin = feat[feat["sku_id"] == "SKU_0000"]["origin_date"].max()
    assert last_origin > sub["date"][sub["sales"].notna()].max() - __import__("pandas").Timedelta(days=1)


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.05
    assert psi(a, rng.normal(2, 1, 5000)) > 0.2


def test_reorder():
    f = [{"horizon_days": 7, "p10": 8, "p50": 10, "p90": 14}]
    r = recommend_reorder(f, on_hand=30, lead_time_days=7)
    assert r["reorder_now"] and r["suggested_order_qty"] > 0
