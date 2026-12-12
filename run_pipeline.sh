#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=src
python -m demandcast.data_generator
python -m demandcast.train_gbm          # quantile GBM (XGBoost if installed) + WMAPE vs baseline
python -m demandcast.explain            # SHAP / permutation importance
python -m demandcast.retrain            # drift check (+ retrain if needed)
# Deep models (need torch / pytorch-forecasting; GPU recommended):
# python -m demandcast.train_lstm
# python -m demandcast.train_tft --epochs 20
echo "Start API:  uvicorn demandcast.api:app --port 8000"
