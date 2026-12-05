"""Synthetic multi-sensor industrial telemetry generator & failure injector.

All generated streams are explicitly tagged as SYNTHETIC_LABELED so downstream
UI and API consumers never confuse synthetic telemetry with physical plant sensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


SENSOR_KEYS: List[str] = ["temp_c", "vib_mms", "current_a", "pressure_bar"]

SENSOR_META: Dict[str, Dict[str, object]] = {
    "temp_c": {"label": "Bearing Temp", "unit": "°C", "mean": 68.0, "std": 5.5, "noise": 0.45},
    "vib_mms": {"label": "Vibration RMS", "unit": "mm/s", "mean": 2.85, "std": 0.65, "noise": 0.08},
    "current_a": {"label": "Phase Current", "unit": "A", "mean": 14.20, "std": 1.85, "noise": 0.18},
    "pressure_bar": {"label": "Line Pressure", "unit": "bar", "mean": 6.40, "std": 0.52, "noise": 0.06},
}


@dataclass
class FaultSpec:
    missing_sensors: List[str]
    fault_type: str = "dropout"  # "dropout" | "stuck" | "drift" | "noisy"
    drift_rate: float = 0.0
    stuck_value: Optional[float] = None
    extra_noise_std: float = 0.0


def generate_synthetic_telemetry(
    num_steps: int = 1200,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Generate coupled multi-sensor industrial time-series (SYNTHETIC_LABELED).

    Returns:
        clean_data: array of shape (num_steps, 4) in physical units
        stats: dict with 'mean' and 'std' arrays of shape (4,)
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 24 * np.pi, num_steps)

    # Shared latent operating load regime (slow cycle + harmonic load modulation)
    load_regime = (
        0.65 * np.sin(t * 0.12)
        + 0.25 * np.cos(t * 0.37 + 0.5)
        + 0.15 * np.sin(t * 1.15)
    )
    transient_pulse = np.zeros(num_steps)
    for center in [260, 590, 910]:
        transient_pulse += 0.85 * np.exp(-0.5 * ((np.arange(num_steps) - center) / 14.0) ** 2)

    latent = load_regime + transient_pulse

    # Physically coupled sensor channels + sensor-specific dynamics
    current_a = (
        14.20
        + 1.65 * latent
        + 0.35 * np.sin(t * 0.7 + 0.2)
        + rng.normal(0.0, 0.18, size=num_steps)
    )
    vib_mms = (
        2.85
        + 0.52 * latent
        + 0.22 * np.gradient(current_a)
        + 0.12 * np.cos(t * 1.6)
        + rng.normal(0.0, 0.08, size=num_steps)
    )
    temp_c = (
        68.0
        + 4.40 * np.convolve(np.maximum(latent, -1.5), np.ones(12) / 12.0, mode="same")
        + 0.65 * (vib_mms - 2.85)
        + rng.normal(0.0, 0.45, size=num_steps)
    )
    pressure_bar = (
        6.40
        - 0.34 * latent
        + 0.18 * np.sin(t * 0.45 - 0.8)
        + rng.normal(0.0, 0.06, size=num_steps)
    )

    clean_data = np.column_stack([temp_c, vib_mms, current_a, pressure_bar]).astype(np.float32)
    mean = clean_data.mean(axis=0)
    std = np.maximum(clean_data.std(axis=0), 1e-6)
    return clean_data, {"mean": mean, "std": std}


def apply_sensor_faults(
    clean_window: np.ndarray,
    fault: FaultSpec,
    step_offset: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply sensor missingness/faults to a window of shape (W, 4).

    Returns:
        observed_window: array (W, 4) with NaN on missing/invalid readings
        mask_window: float32 confidence array (W, 4), 1.0 = valid, 0.0 = missing
    """
    obs = clean_window.copy().astype(np.float32)
    mask = np.ones_like(obs, dtype=np.float32)
    win_len = obs.shape[0]

    for idx, key in enumerate(SENSOR_KEYS):
        if key not in fault.missing_sensors:
            continue

        if fault.fault_type == "dropout":
            obs[:, idx] = np.nan
            mask[:, idx] = 0.0
        elif fault.fault_type == "stuck":
            val = fault.stuck_value if fault.stuck_value is not None else float(obs[0, idx])
            obs[:, idx] = val
            mask[:, idx] = 0.35
        elif fault.fault_type == "drift":
            ramp = fault.drift_rate * (np.arange(win_len) + step_offset)
            obs[:, idx] = obs[:, idx] + ramp
            # Late-window severe drift treated as missing/unreliable
            severe = np.abs(ramp) > (0.6 * float(SENSOR_META[key]["std"]))
            mask[severe, idx] = 0.0
            obs[severe, idx] = np.nan
        elif fault.fault_type == "noisy":
            rng = np.random.default_rng(100 + step_offset + idx)
            sigma = fault.extra_noise_std if fault.extra_noise_std > 0 else float(SENSOR_META[key]["std"]) * 0.9
            obs[:, idx] = obs[:, idx] + rng.normal(0.0, sigma, size=win_len)
            mask[:, idx] = 0.35  # partial confidence weight

    return obs, mask
