# SenseFusion — AI for Missing-Sensor Intelligence (`SNH-AI-04`)

SenseFusion is an end-to-end missing-sensor reconstruction and adaptive sensor-fusion system backed by a PyTorch neural network (`CrossSensorFusionNet`), Monte Carlo uncertainty estimation, a FastAPI inference service, and an interactive dark-industrial web telemetry dashboard.

> **Data Source Notice:** Telemetry streams in this repository are **explicitly labeled `SYNTHETIC_LABELED`** and generated mathematically with coupled multi-sensor dynamics for reproducible development, failure injection, and model evaluation.

---

## Repository Structure

```text
.
├── .env.example              # Example environment variables (no secrets)
├── .gitignore                # Excludes venv, node_modules, checkpoints, caches, .env
├── config/
│   └── config.yaml           # Sensor definitions, window size, and training hyperparameters
├── src/
│   └── sensefusion/
│       ├── __init__.py       # Package metadata
│       ├── data.py           # SYNTHETIC_LABELED telemetry generator & fault injector
│       ├── model.py          # PyTorch CrossSensorFusionNet, MC uncertainty & metrics
│       └── api.py            # FastAPI server & REST endpoints
├── static/
│   └── index.html            # Dark-industrial web dashboard (Chart.js + live API)
├── tests/
│   └── test_sensefusion.py   # Unit & API integration tests
├── requirements.txt          # Python dependencies
└── README.md                 # Setup, architecture & API documentation
```

---

## Setup Instructions

1. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```

4. **Run tests:**
   ```bash
   PYTHONPATH=src pytest -v
   ```

5. **Start the FastAPI backend & dashboard:**
   ```bash
   PYTHONPATH=src uvicorn sensefusion.api:app --host 0.0.0.0 --port 8000 --reload
   ```
   Open `http://localhost:8000` in your browser to view the live dashboard.

---

## API Documentation

### `GET /api/v1/health`
Returns service status, project ID (`SNH-AI-04`), data source tag (`SYNTHETIC_LABELED`), window size, and sensor keys.

### `GET /api/v1/sensors`
Returns metadata (`label`, `unit`, nominal `mean`, `std`, `noise`) for each sensor channel (`temp_c`, `vib_mms`, `current_a`, `pressure_bar`).

### `GET /api/v1/metrics`
Returns real evaluation metrics computed from the trained PyTorch model on the held-out `SYNTHETIC_LABELED` test split:
- `overall_mae`, `overall_rmse`
- `mae_per_sensor`, `rmse_per_sensor`
- `mean_uncertainty`, `mean_fusion_weights`
- `num_test_windows`, `data_source`

### `POST /api/v1/infer`
Injects a specified sensor fault over a telemetry window and runs live PyTorch inference + Monte Carlo uncertainty & adaptive fusion weight calculation.

**Request Body:**
```json
{
  "step_index": 320,
  "missing_sensors": ["vib_mms"],
  "fault_type": "dropout",
  "drift_rate": 0.05,
  "stuck_value": null,
  "extra_noise_std": 0.5
}
```
Supported `fault_type` values: `"dropout"`, `"stuck"`, `"drift"`, `"noisy"`. A stuck sensor retains its frozen reading and is marked with reduced confidence so fusion can down-weight it rather than treating it as a dropout.
