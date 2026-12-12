# DemandCast - Multi-Horizon Demand Forecasting & Inventory Intelligence

Project 4 of the *AI Internship Master Portfolio 2026-2027*. Forecasts SKU demand 1 / 7 / 14 / 28 days
ahead with prediction intervals, explains the drivers, converts forecasts into reorder points,
and retrains automatically when data drifts or accuracy degrades.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # torch + pytorch-forecasting are only needed for LSTM/TFT
export PYTHONPATH=src                       # Windows PowerShell: $env:PYTHONPATH="src"
bash scripts/run_pipeline.sh
uvicorn demandcast.api:app --port 8000      # http://localhost:8000/docs
pytest -q tests
```
Docker: `docker compose up --build` (API on :8000 + daily retrain loop).

## Roadmap coverage
| Level | Item | Where |
|---|---|---|
| Basic | SARIMA, moving-average & seasonal-naive baselines; lags, rolling means, date & holiday features; MAE / RMSE / WMAPE | `baselines.py`, `features.py`, `metrics.py` |
| Intermediate | LSTM with exogenous variables; XGBoost / gradient-boosting tabular model | `train_lstm.py`, `train_gbm.py` |
| Advanced | **Temporal Fusion Transformer** (pytorch-forecasting) with static, known & unknown inputs; SHAP; probabilistic outputs; FastAPI; MLOps retraining | `train_tft.py`, `explain.py`, `api.py`, `monitoring.py`, `retrain.py` |
| Inventory | Safety stock / reorder point from p10-p90 band | `inventory.py` |

## Pipeline design
* **Direct multi-horizon** tabular models: one quantile model (p10/p50/p90) per horizon. Origin features
  use only data up to the origin date; promo / price / holiday / calendar on the target date are
  *known future inputs* (the dataset keeps 28 future rows for them).
* **Validation** is chronological, with a gap so training targets never overlap the validation window.
* **Baseline** = 28-day moving average (the retailer's current system); the headline metric is WMAPE
  improvement vs that baseline (guide target: 15-20%).
* **Monitoring**: PSI drift on SKU-normalised sales and web-trend changes + live back-test WMAPE of the deployed
  model; `python -m demandcast.retrain` retrains if PSI > 0.2 or WMAPE degrades > 15%.

## API
* `GET /forecast/{sku_id}?horizons=7&horizons=28&as_of=2025-11-30` -> p10/p50/p90 per horizon
* `POST /inventory` `{"sku_id":"SKU_0003","on_hand":120,"lead_time_days":7}` -> reorder point, safety stock, order qty
* `GET /monitoring`, `GET /skus`, `GET /health`

## Notes & honesty
* Data is **synthetic** (`data_generator.py`). Reported improvements (e.g. ~30-35% WMAPE gain on the
  synthetic data) will be smaller on real data - evaluate on the M5 (Walmart) or Favorita (Kaggle) datasets by
  mapping them to the same columns (`sku_id, category, region, date, sales, promo, price, competitor_price,
  holiday, web_trend, macro_index`).
* `train_tft.py` and `train_lstm.py` need `torch` / `pytorch-forecasting` / `lightning`; use a GPU (SageMaker
  Studio Lab, Colab, Kaggle). They were written against pytorch-forecasting >= 1.0 - if a minor API differs in your
  version, adjust the import lines at the top of `train_tft.py`.
* SHAP is used when the XGBoost backend is installed; otherwise permutation importance is the fallback.
* SOTA ideas not implemented (listed in the guide): TFT-MTL, GNN product relationships, LLM sentiment features.

## AWS free tier
EC2 t2.micro: `deploy/ec2_setup.sh` | S3 artifacts: `deploy/s3_sync.sh <bucket>` | Lambda retrain check:
`deploy/lambda_handler.py` + EventBridge schedule | CloudWatch for logs.
