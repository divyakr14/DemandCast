from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR, MODEL_DIR, REPORT_DIR = ROOT / "data", ROOT / "models", ROOT / "reports"
for _d in (DATA_DIR, MODEL_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "sales.csv"
GBM_PATH = MODEL_DIR / "gbm_quantile.joblib"
LSTM_PATH = MODEL_DIR / "lstm.pt"
TFT_PATH = MODEL_DIR / "tft.ckpt"
METRICS_PATH = REPORT_DIR / "metrics.json"
DRIFT_STATE = REPORT_DIR / "drift_state.json"

HORIZONS = [1, 7, 14, 28]          # days ahead
MAX_HORIZON = max(HORIZONS)
QUANTILES = [0.1, 0.5, 0.9]
CATEGORIES = ["beverages", "snacks", "dairy", "household", "personal_care", "frozen"]
REGIONS = ["north", "south", "east", "west"]

# retraining triggers
PSI_THRESHOLD = 0.2
WMAPE_DEGRADATION = 0.15           # retrain if live WMAPE is 15% worse than the training WMAPE
