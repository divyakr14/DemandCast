"""FastAPI forecast service.  Run:  uvicorn demandcast.api:app --port 8000"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import forecast as fc
from .config import GBM_PATH, HORIZONS
from .inventory import recommend_reorder

app = FastAPI(title="DemandCast", version="1.0.0")
_state: dict = {}


def _data():
    if "df" not in _state:
        _state["df"] = fc.load_data()
    return _state["df"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": GBM_PATH.exists()}


@app.get("/skus")
def skus():
    return sorted(_data()["sku_id"].unique().tolist())


@app.get("/forecast/{sku_id}")
def forecast(sku_id: str, as_of: str | None = None, horizons: list[int] = Query(default=HORIZONS)):
    bad = [h for h in horizons if h not in HORIZONS]
    if bad:
        raise HTTPException(422, f"unsupported horizons {bad}; choose from {HORIZONS}")
    try:
        return {"sku_id": sku_id, "forecast": fc.forecast_sku(_data(), sku_id, as_of, horizons)}
    except KeyError as e:
        raise HTTPException(404, str(e))


class InventoryRequest(BaseModel):
    sku_id: str
    on_hand: float = Field(..., ge=0)
    lead_time_days: int = Field(7, ge=1, le=28)
    service_level_z: float = 1.65


@app.post("/inventory")
def inventory(req: InventoryRequest):
    try:
        f = fc.forecast_sku(_data(), req.sku_id)
    except KeyError as e:
        raise HTTPException(404, str(e))
    return recommend_reorder(f, req.on_hand, req.lead_time_days, req.service_level_z) | {"sku_id": req.sku_id}


@app.get("/monitoring")
def monitoring_state():
    from . import monitoring
    return monitoring.check_retrain(_data())
