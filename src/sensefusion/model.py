"""Uncertainty-aware cross-sensor reconstruction & adaptive fusion model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn

from .data import SENSOR_KEYS, generate_synthetic_telemetry


class CrossSensorFusionNet(nn.Module):
    """MLP/Temporal fusion network predicting normalized sensor values & log-variance.

    Input vector per timestep: [x_masked (4), mask (4)] -> 8 features.
    Outputs per timestep:
      - pred_mean: (B, W, 4) normalized predicted sensor state
      - pred_log_var: (B, W, 4) aleatoric log-variance for uncertainty & adaptive weighting
    """

    def __init__(self, window_size: int = 24, num_sensors: int = 4, hidden_dim: int = 64, dropout: float = 0.15):
        super().__init__()
        self.window_size = window_size
        self.num_sensors = num_sensors
        in_features = num_sensors * 2

        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden_dim, num_sensors * 2)

    def forward(self, x_masked: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_masked, mask: (B, W, C)
        h = torch.cat([x_masked, mask], dim=-1)
        h = self.input_proj(h)
        # Conv1d expects (B, C_hidden, W)
        h_t = self.temporal_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + h_t
        out = self.head(h)
        pred_mean, pred_log_var = torch.chunk(out, 2, dim=-1)
        pred_log_var = torch.clamp(pred_log_var, min=-6.0, max=3.0)
        return pred_mean, pred_log_var


@dataclass
class EvaluationMetrics:
    data_source: str
    num_test_windows: int
    mae_per_sensor: Dict[str, float]
    rmse_per_sensor: Dict[str, float]
    overall_mae: float
    overall_rmse: float
    mean_uncertainty: Dict[str, float]
    mean_fusion_weights: Dict[str, float]


class SenseFusionEngine:
    """Trains, evaluates, and runs uncertainty-aware inference for SenseFusion."""

    def __init__(
        self,
        window_size: int = 24,
        hidden_dim: int = 64,
        dropout: float = 0.15,
        mc_samples: int = 20,
        seed: int = 42,
        device: str = "cpu",
    ):
        self.window_size = window_size
        self.mc_samples = mc_samples
        self.seed = seed
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

        torch.manual_seed(seed)
        np.random.seed(seed)

        self.clean_data, self.stats = generate_synthetic_telemetry(num_steps=1400, seed=seed)
        self.norm_data = (self.clean_data - self.stats["mean"]) / self.stats["std"]

        self.model = CrossSensorFusionNet(
            window_size=window_size,
            num_sensors=len(SENSOR_KEYS),
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(self.device)

        self.metrics: EvaluationMetrics | None = None

    def _build_dataset(self, start_idx: int, end_idx: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, masks, targets = [], [], []
        for i in range(start_idx, end_idx - self.window_size):
            win = self.norm_data[i : i + self.window_size].copy()
            # Randomly drop 0, 1, or 2 sensors across the window during training
            drop_count = int(rng.choice([0, 1, 1, 2]))
            mask = np.ones_like(win, dtype=np.float32)
            if drop_count > 0:
                dropped = rng.choice(len(SENSOR_KEYS), size=drop_count, replace=False)
                for c in dropped:
                    mask[:, c] = 0.0
            masked_win = np.where(mask > 0.5, win, 0.0).astype(np.float32)
            xs.append(masked_win)
            masks.append(mask)
            targets.append(win.astype(np.float32))
        return np.stack(xs), np.stack(masks), np.stack(targets)

    def train_and_evaluate(self, epochs: int = 30, batch_size: int = 32, lr: float = 2e-3) -> EvaluationMetrics:
        rng = np.random.default_rng(self.seed)
        split = int(len(self.norm_data) * 0.75)

        x_train, m_train, y_train = self._build_dataset(0, split, rng)
        x_val, m_val, y_val = self._build_dataset(split, len(self.norm_data), rng)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        loss_fn = nn.GaussianNLLLoss(reduction="none")

        n_samples = len(x_train)
        self.model.train()
        for _ in range(epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                bx = torch.tensor(x_train[idx], device=self.device)
                bm = torch.tensor(m_train[idx], device=self.device)
                by = torch.tensor(y_train[idx], device=self.device)

                optimizer.zero_grad()
                pred_mean, pred_log_var = self.model(bx, bm)
                var = torch.exp(pred_log_var)
                # Emphasize reconstruction on missing sensors while keeping observed consistency
                weight = torch.where(bm < 0.5, 2.0, 0.5)
                nll = loss_fn(pred_mean, by, var) * weight
                loss = nll.mean()
                loss.backward()
                optimizer.step()

        self.metrics = self.evaluate_on_arrays(x_val, m_val, y_val)
        return self.metrics

    @staticmethod
    def _fuse_normalized(
        observed: np.ndarray,
        predicted: np.ndarray,
        mask: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        reliable = mask >= 0.99
        alpha = np.where(reliable, np.clip(weights * 2.2, 0.35, 0.92), mask * 0.5)
        return np.where(mask > 0.0, alpha * observed + (1.0 - alpha) * predicted, predicted)

    def evaluate_on_arrays(
        self,
        x_norm_masked: np.ndarray,
        mask_arr: np.ndarray,
        y_norm_clean: np.ndarray,
    ) -> EvaluationMetrics:
        self.model.train()  # enable dropout for MC uncertainty estimation
        pred_samples = []
        var_samples = []

        with torch.no_grad():
            bx = torch.tensor(x_norm_masked, device=self.device)
            bm = torch.tensor(mask_arr, device=self.device)
            for _ in range(self.mc_samples):
                m_out, lv_out = self.model(bx, bm)
                pred_samples.append(m_out.cpu().numpy())
                var_samples.append(np.exp(lv_out.cpu().numpy()))

        preds = np.stack(pred_samples, axis=0)      # (S, N, W, C)
        aleatoric = np.stack(var_samples, axis=0)   # (S, N, W, C)

        mean_norm_pred = preds.mean(axis=0)
        epistemic_var = preds.var(axis=0)
        total_std_norm = np.sqrt(np.clip(aleatoric.mean(axis=0) + epistemic_var, 1e-6, None))

        # Adaptive fusion weights: combine availability mask with inverse-uncertainty precision
        precision = 1.0 / (total_std_norm ** 2 + 1e-4)
        raw_score = precision * (0.25 + 0.75 * mask_arr)
        norm_weights = raw_score / np.maximum(raw_score.sum(axis=-1, keepdims=True), 1e-8)

        # Fuse observed & reconstructed in normalized space, then unscale to physical units
        fused_norm = self._fuse_normalized(x_norm_masked, mean_norm_pred, mask_arr, norm_weights)
        fused_phys = fused_norm * self.stats["std"] + self.stats["mean"]
        target_phys = y_norm_clean * self.stats["std"] + self.stats["mean"]
        unc_phys = total_std_norm * self.stats["std"]

        err = fused_phys - target_phys
        mae_arr = np.abs(err).mean(axis=(0, 1))
        rmse_arr = np.sqrt((err ** 2).mean(axis=(0, 1)))
        unc_arr = unc_phys.mean(axis=(0, 1))
        w_arr = norm_weights.mean(axis=(0, 1))

        mae_per_sensor = {k: round(float(mae_arr[i]), 4) for i, k in enumerate(SENSOR_KEYS)}
        rmse_per_sensor = {k: round(float(rmse_arr[i]), 4) for i, k in enumerate(SENSOR_KEYS)}
        unc_per_sensor = {k: round(float(unc_arr[i]), 4) for i, k in enumerate(SENSOR_KEYS)}
        w_per_sensor = {k: round(float(w_arr[i]), 4) for i, k in enumerate(SENSOR_KEYS)}

        return EvaluationMetrics(
            data_source="SYNTHETIC_LABELED",
            num_test_windows=int(len(x_norm_masked)),
            mae_per_sensor=mae_per_sensor,
            rmse_per_sensor=rmse_per_sensor,
            overall_mae=round(float(np.abs(err).mean()), 4),
            overall_rmse=round(float(np.sqrt((err ** 2).mean())), 4),
            mean_uncertainty=unc_per_sensor,
            mean_fusion_weights=w_per_sensor,
        )

    def infer_window(
        self,
        clean_window: np.ndarray,
        observed_window: np.ndarray,
        mask_window: np.ndarray,
    ) -> Dict[str, object]:
        """Run inference on a single window of shape (W, 4) and return detailed series."""
        norm_obs = np.where(
            np.isnan(observed_window),
            0.0,
            (np.nan_to_num(observed_window, nan=0.0) - self.stats["mean"]) / self.stats["std"],
        ).astype(np.float32)
        norm_clean = ((clean_window - self.stats["mean"]) / self.stats["std"]).astype(np.float32)

        self.model.train()  # MC dropout samples
        preds, vars_ = [], []
        with torch.no_grad():
            bx = torch.tensor(norm_obs[None, ...], device=self.device)
            bm = torch.tensor(mask_window[None, ...], device=self.device)
            for _ in range(self.mc_samples):
                m_out, lv_out = self.model(bx, bm)
                preds.append(m_out.squeeze(0).cpu().numpy())
                vars_.append(np.exp(lv_out.squeeze(0).cpu().numpy()))

        preds_arr = np.stack(preds, axis=0)        # (S, W, 4)
        ale_arr = np.stack(vars_, axis=0)         # (S, W, 4)
        mean_norm = preds_arr.mean(axis=0)
        epi_var = preds_arr.var(axis=0)
        std_norm = np.sqrt(np.clip(ale_arr.mean(axis=0) + epi_var, 1e-6, None))

        # Adaptive fusion weights across sensors at each step, averaged per sensor
        precision = 1.0 / (std_norm ** 2 + 1e-4)
        score = precision * (0.20 + 0.80 * mask_window)
        weights = score / np.maximum(score.sum(axis=-1, keepdims=True), 1e-8)

        # Reconstructed & fused values in physical units
        reconstructed_phys = mean_norm * self.stats["std"] + self.stats["mean"]
        unc_phys = std_norm * self.stats["std"]

        fused_norm = self._fuse_normalized(norm_obs, mean_norm, mask_window, weights)
        fused_phys = fused_norm * self.stats["std"] + self.stats["mean"]

        # Window-level MAE & RMSE on available ground truth
        win_mae = float(np.abs(fused_phys - clean_window).mean())
        win_rmse = float(np.sqrt(((fused_phys - clean_window) ** 2).mean()))

        sensors_payload: Dict[str, Dict[str, object]] = {}
        for i, key in enumerate(SENSOR_KEYS):
            obs_list = [None if np.isnan(v) else round(float(v), 3) for v in observed_window[:, i]]
            sensors_payload[key] = {
                "ground_truth": [round(float(v), 3) for v in clean_window[:, i]],
                "observed": obs_list,
                "reconstructed": [round(float(v), 3) for v in reconstructed_phys[:, i]],
                "fused": [round(float(v), 3) for v in fused_phys[:, i]],
                "uncertainty_std": [round(float(v), 3) for v in unc_phys[:, i]],
                "mean_fusion_weight": round(float(weights[:, i].mean()), 4),
                "mean_uncertainty_std": round(float(unc_phys[:, i].mean()), 4),
                "mae": round(float(np.abs(fused_phys[:, i] - clean_window[:, i]).mean()), 4),
            }

        benchmark_metrics = self.metrics
        if benchmark_metrics is None:
            benchmark_metrics = self.evaluate_on_arrays(
                norm_obs[None, ...], mask_window[None, ...], norm_clean[None, ...]
            )

        return {
            "data_source": "SYNTHETIC_LABELED",
            "window_mae": round(win_mae, 4),
            "window_rmse": round(win_rmse, 4),
            "model_benchmark_metrics": benchmark_metrics.__dict__,
            "sensors": sensors_payload,
        }
