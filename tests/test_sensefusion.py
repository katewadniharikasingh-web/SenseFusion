"""End-to-end verification tests for SenseFusion (SNH-AI-04)."""

import numpy as np
from fastapi.testclient import TestClient
from sensefusion.api import app
from sensefusion.data import SENSOR_KEYS, FaultSpec, apply_sensor_faults, generate_synthetic_telemetry
from sensefusion.model import SenseFusionEngine


def test_synthetic_data_and_fault_injection():
    clean, stats = generate_synthetic_telemetry(num_steps=200, seed=42)
    assert clean.shape == (200, 4)
    assert stats["mean"].shape == (4,)

    obs, mask = apply_sensor_faults(clean[:24], FaultSpec(missing_sensors=["vib_mms"], fault_type="dropout"))
    assert mask[:, 1].sum() == 0.0
    assert mask[:, 0].sum() == 24.0


def test_stuck_sensor_retains_frozen_reading_with_reduced_confidence():
    clean, _ = generate_synthetic_telemetry(num_steps=24, seed=42)
    stuck_value = 123.0

    for sensor_index, sensor_key in enumerate(SENSOR_KEYS):
        observed, mask = apply_sensor_faults(
            clean,
            FaultSpec(
                missing_sensors=[sensor_key],
                fault_type="stuck",
                stuck_value=stuck_value,
            ),
        )

        assert (observed[:, sensor_index] == stuck_value).all()
        assert (mask[:, sensor_index] == 0.35).all()
        other_channels = [i for i in range(len(SENSOR_KEYS)) if i != sensor_index]
        assert (mask[:, other_channels] == 1.0).all()


def test_fusion_weights_change_fused_output():
    observed = np.full((1, 1, 4), 2.0, dtype=np.float32)
    predicted = np.zeros_like(observed)
    mask = np.ones_like(observed)
    balanced_weights = np.full_like(observed, 0.25)
    adjusted_weights = np.array([[[0.4, 0.2, 0.2, 0.2]]], dtype=np.float32)

    balanced = SenseFusionEngine._fuse_normalized(observed, predicted, mask, balanced_weights)
    adjusted = SenseFusionEngine._fuse_normalized(observed, predicted, mask, adjusted_weights)

    assert adjusted[0, 0, 0] > balanced[0, 0, 0]
    assert adjusted[0, 0, 1] < balanced[0, 0, 1]


def test_api_health_metrics_and_infer():
    client = TestClient(app)
    assert client.get("/favicon.ico").status_code == 204

    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 200
    assert r_health.json()["project_id"] == "SNH-AI-04"
    assert r_health.json()["data_source"] == "SYNTHETIC_LABELED"

    r_metrics = client.get("/api/v1/metrics")
    assert r_metrics.status_code == 200
    metrics = r_metrics.json()
    assert metrics["overall_mae"] >= 0.0
    assert metrics["overall_rmse"] >= 0.0

    r_infer = client.post(
        "/api/v1/infer",
        json={"step_index": 120, "missing_sensors": ["vib_mms", "temp_c"], "fault_type": "dropout"},
    )
    assert r_infer.status_code == 200
    body = r_infer.json()
    assert body["data_source"] == "SYNTHETIC_LABELED"
    assert set(body["sensors"]) == set(SENSOR_KEYS)
    for sensor in body["sensors"].values():
        assert len(sensor["ground_truth"]) == 24
        assert len(sensor["reconstructed"]) == 24
        assert len(sensor["fused"]) == 24
        assert len(sensor["uncertainty_std"]) == 24
    assert abs(sum(sensor["mean_fusion_weight"] for sensor in body["sensors"].values()) - 1.0) < 0.01
