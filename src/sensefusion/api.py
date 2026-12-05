"""FastAPI backend exposing SenseFusion (SNH-AI-04) inference, metrics, and health endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .data import FaultSpec, SENSOR_KEYS, SENSOR_META, apply_sensor_faults
from .model import SenseFusionEngine


def load_config() -> dict:
    cfg_path = Path(os.getenv("SENSEFUSION_CONFIG", "config/config.yaml"))
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


CONFIG = load_config()
MODEL_CFG = CONFIG.get("model", {})

ENGINE = SenseFusionEngine(
    window_size=int(MODEL_CFG.get("window_size", 24)),
    hidden_dim=int(MODEL_CFG.get("hidden_dim", 64)),
    dropout=float(MODEL_CFG.get("dropout", 0.15)),
    mc_samples=int(MODEL_CFG.get("mc_samples", 20)),
    seed=int(os.getenv("SENSEFUSION_SEED", CONFIG.get("project", {}).get("seed", 42))),
    device=os.getenv("SENSEFUSION_DEVICE", CONFIG.get("project", {}).get("device", "cpu")),
)
ENGINE.train_and_evaluate(
    epochs=int(MODEL_CFG.get("epochs", 30)),
    batch_size=int(MODEL_CFG.get("batch_size", 32)),
    lr=float(MODEL_CFG.get("learning_rate", 0.002)),
)

app = FastAPI(
    title="SenseFusion API (SNH-AI-04)",
    description="AI for Missing-Sensor Intelligence — uncertainty-aware cross-sensor reconstruction & adaptive fusion.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path("static")
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


class StepRequest(BaseModel):
    step_index: int = Field(default=320, ge=0, le=1350)
    missing_sensors: List[str] = Field(default_factory=lambda: ["vib_mms"])
    fault_type: str = Field(default="dropout", pattern="^(dropout|stuck|drift|noisy)$")
    drift_rate: float = Field(default=0.05, ge=-1.0, le=1.0)
    stuck_value: Optional[float] = None
    extra_noise_std: float = Field(default=0.5, ge=0.0, le=10.0)


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_file = Path("static/index.html")
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard static/index.html not found.")
    return FileResponse(str(index_file))


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/v1/health")
def health() -> dict:
    return {
        "status": "ok",
        "project_id": "SNH-AI-04",
        "data_source": "SYNTHETIC_LABELED",
        "window_size": ENGINE.window_size,
        "sensors": SENSOR_KEYS,
    }


@app.get("/api/v1/sensors")
def sensors_metadata() -> dict:
    return {
        "data_source": "SYNTHETIC_LABELED",
        "sensors": SENSOR_META,
    }


@app.get("/api/v1/metrics")
def get_metrics() -> dict:
    if ENGINE.metrics is None:
        raise HTTPException(status_code=503, detail="Model metrics not yet computed.")
    return ENGINE.metrics.__dict__


@app.post("/api/v1/infer")
def infer(req: StepRequest) -> dict:
    for s in req.missing_sensors:
        if s not in SENSOR_KEYS:
            raise HTTPException(status_code=400, detail=f"Unknown sensor '{s}'. Valid: {SENSOR_KEYS}")

    w = ENGINE.window_size
    end = min(req.step_index + w, len(ENGINE.clean_data))
    start = max(0, end - w)
    clean_win = ENGINE.clean_data[start:end]

    fault = FaultSpec(
        missing_sensors=req.missing_sensors,
        fault_type=req.fault_type,
        drift_rate=req.drift_rate,
        stuck_value=req.stuck_value,
        extra_noise_std=req.extra_noise_std,
    )
    obs_win, mask_win = apply_sensor_faults(clean_win, fault=fault, step_offset=start)
    result = ENGINE.infer_window(clean_win, obs_win, mask_win)
    result["step_index"] = start
    result["fault_config"] = req.model_dump()
    return result
