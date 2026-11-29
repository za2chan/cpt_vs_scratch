"""
MOMENT anomaly detection backend.

Uses reconstruction error as anomaly score.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.models.moment.base import MOMENTBackend


class MOMENTAnomalyDetection(MOMENTBackend):
    """MOMENT anomaly detection via reconstruction error."""

    @staticmethod
    def _fill_uncovered_with_nearest(scores: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Fill timesteps not covered by any window using nearest covered score."""
        covered_idx = np.flatnonzero(counts > 0)
        if len(covered_idx) == 0:
            return np.zeros_like(scores, dtype=np.float32)

        filled = scores.copy().astype(np.float32)
        uncovered_idx = np.flatnonzero(counts == 0)
        if len(uncovered_idx) == 0:
            return filled

        nearest_pos = np.searchsorted(covered_idx, uncovered_idx)
        nearest_pos = np.clip(nearest_pos, 0, len(covered_idx) - 1)

        left_pos = np.clip(nearest_pos - 1, 0, len(covered_idx) - 1)
        right_pos = nearest_pos
        left_idx = covered_idx[left_pos]
        right_idx = covered_idx[right_pos]

        choose_left = np.abs(uncovered_idx - left_idx) <= np.abs(uncovered_idx - right_idx)
        nearest_idx = np.where(choose_left, left_idx, right_idx)
        filled[uncovered_idx] = filled[nearest_idx]
        return filled

    def load_pretrained(self, task_name: str = "reconstruction", **kwargs) -> None:
        """Load pretrained model, defaulting to reconstruction for anomaly detection."""
        super().load_pretrained(task_name=task_name, **kwargs)

    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune MOMENT for anomaly detection using reconstruction objective."""
        if self.model is None or self._task_name != "reconstruction":
            self.load_pretrained(task_name="reconstruction")

        # Avoid repeated torch checkpoint warnings when encoder is frozen / inputs do not require grad.
        disabled_checkpointing = False
        if hasattr(self.model, "gradient_checkpointing_disable"):
            try:
                self.model.gradient_checkpointing_disable()
                disabled_checkpointing = True
            except Exception:
                pass
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "gradient_checkpointing"):
            if self.model.encoder.gradient_checkpointing:
                self.model.encoder.gradient_checkpointing = False
                disabled_checkpointing = True
        for module in self.model.modules():
            if hasattr(module, "gradient_checkpointing"):
                try:
                    if getattr(module, "gradient_checkpointing"):
                        module.gradient_checkpointing = False
                        disabled_checkpointing = True
                except Exception:
                    pass
            if hasattr(module, "gradient_checkpointing_disable"):
                try:
                    module.gradient_checkpointing_disable()
                    disabled_checkpointing = True
                except Exception:
                    pass
        if disabled_checkpointing:
            print("  Disabled gradient checkpointing for anomaly fine-tuning")

        warnings.filterwarnings(
            "ignore",
            message="None of the inputs have requires_grad=True. Gradients will be None",
            category=UserWarning,
        )

        self.model.train()
        optimizer = self._build_optimizer_with_icm(
            self.config.training.moment_ft_learning_rate,
            self.config.training.moment_ft_weight_decay,
        )
        criterion = nn.MSELoss()
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        train_losses: List[float] = []
        val_losses: List[float] = []

        epoch_steps = len(train_loader)
        total_epoch_iterations = epoch_steps * self.config.training.ft_epochs
        max_iter = self.config.training.ft_max_iterations
        use_iteration_limit = max_iter > 0 and max_iter < total_epoch_iterations
        total_steps = max_iter if use_iteration_limit else total_epoch_iterations
        global_step = 0

        best_val_loss = float("inf")
        best_state_dict = None

        for epoch in range(self.config.training.ft_epochs):
            # ── Train ──
            self.model.train()
            epoch_losses: List[float] = []
            for batch_x, _, input_mask in tqdm(
                train_loader,
                desc=f"Epoch {epoch+1}/{self.config.training.ft_epochs}",
                dynamic_ncols=True,
            ):
                if use_iteration_limit and global_step >= total_steps:
                    break
                optimizer.zero_grad()
                batch_x = batch_x.float().to(self.device)
                input_mask = input_mask.long().to(self.device)

                b, c, l = batch_x.shape

                if self.config.model.use_icm and c > 1:
                    self._set_icm_channels(c)
                    x_enc = batch_x
                    mask_enc = input_mask
                else:
                    self._set_icm_channels(1)
                    x_enc = batch_x.reshape(-1, 1, l)
                    mask_enc = input_mask.repeat_interleave(c, dim=0)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    output = self.model(x_enc=x_enc, input_mask=mask_enc, mask=None)
                    if self.config.model.use_icm and c > 1:
                        reconstruction = output.reconstruction
                    else:
                        reconstruction = output.reconstruction.reshape(b, c, l)
                    loss = criterion(reconstruction, batch_x)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self._get_all_parameters(), self.config.training.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())
                global_step += 1

            train_avg = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            train_losses.append(train_avg)

            # ── Validation ──
            val_avg = float("nan")
            if val_loader is not None and len(val_loader) > 0:
                self.model.eval()
                val_batch_losses: List[float] = []
                with torch.no_grad():
                    for batch_x, _, input_mask in val_loader:
                        batch_x = batch_x.float().to(self.device)
                        input_mask = input_mask.long().to(self.device)
                        b, c, l = batch_x.shape
                        batch_x_reshaped = batch_x.reshape(-1, 1, l)
                        input_mask_reshaped = input_mask.repeat_interleave(c, dim=0)
                        with torch.amp.autocast("cuda", enabled=use_amp):
                            output = self.model(x_enc=batch_x_reshaped, input_mask=input_mask_reshaped, mask=None)
                            reconstruction = output.reconstruction.reshape(b, c, l)
                            vloss = criterion(reconstruction, batch_x)
                        val_batch_losses.append(vloss.item())
                val_avg = float(np.mean(val_batch_losses)) if val_batch_losses else float("nan")

                # Save best model based on val loss
                if val_avg < best_val_loss:
                    best_val_loss = val_avg
                    best_state_dict = {k: v.clone() for k, v in self.model.state_dict().items()}

            val_losses.append(val_avg)
            print(f"Epoch {epoch+1}: train_loss={train_avg:.6f}  val_loss={val_avg:.6f}"
                  + (f"  ★ best" if val_avg == best_val_loss else ""))

            if use_iteration_limit and global_step >= total_steps:
                print(f"Reached max_iterations ({total_steps}). Stopping anomaly fine-tuning.")
                break

        # Restore best model
        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)
            print(f"  Restored best model (val_loss={best_val_loss:.6f})")

        self._is_trained = True
        return {
            "train_loss": train_losses[-1] if train_losses else 0.0,
            "val_loss": best_val_loss if best_state_dict is not None else float("nan"),
            "train_losses": train_losses,
            "val_losses": val_losses,
        }

    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict timestep-level anomaly scores with MOMENT reconstruction error."""
        if self.model is None or self._task_name != "reconstruction":
            self.load_pretrained(task_name="reconstruction")

        self.model.eval()
        all_window_scores: List[np.ndarray] = []
        all_window_labels: List[np.ndarray] = []

        with torch.no_grad():
            for batch_x, labels, input_mask in tqdm(data_loader, desc="Scoring anomalies"):
                batch_x = batch_x.float().to(self.device)
                input_mask = input_mask.long().to(self.device)

                b, c, l = batch_x.shape

                if self.config.model.use_icm and c > 1:
                    self._set_icm_channels(c)
                    output = self.model.detect_anomalies(
                        x_enc=batch_x,
                        input_mask=input_mask,
                        anomaly_criterion=self.config.data.anomaly_criterion,
                    )
                    point_scores = output.anomaly_scores
                else:
                    self._set_icm_channels(1)
                    batch_x_reshaped = batch_x.reshape(-1, 1, l)
                    input_mask_reshaped = input_mask.repeat_interleave(c, dim=0)
                    output = self.model.detect_anomalies(
                        x_enc=batch_x_reshaped,
                        input_mask=input_mask_reshaped,
                        anomaly_criterion=self.config.data.anomaly_criterion,
                    )
                    point_scores = output.anomaly_scores.reshape(b, c, l)
                # Per-window, per-timestep anomaly score: [batch, seq_len]
                window_scores = torch.mean(point_scores, dim=1)

                all_window_scores.append(window_scores.detach().cpu().numpy().astype(np.float32))
                all_window_labels.append(labels.detach().cpu().numpy().astype(np.int64))

        dataset = getattr(data_loader, "dataset", None)
        if (
            dataset is not None
            and hasattr(dataset, "_windows")
            and hasattr(dataset, "sequences")
            and all_window_scores
        ):
            flat_window_scores = np.concatenate(all_window_scores, axis=0)
            windows = list(dataset._windows)
            if len(flat_window_scores) == len(windows):
                run_score_sums: List[np.ndarray] = []
                run_score_counts: List[np.ndarray] = []
                run_labels: List[np.ndarray] = []

                for seq in dataset.sequences:
                    n = int(len(seq["features"]))
                    run_score_sums.append(np.zeros(n, dtype=np.float64))
                    run_score_counts.append(np.zeros(n, dtype=np.int32))
                    run_labels.append(np.asarray(seq["labels"], dtype=np.int64))

                for window_idx, (seq_idx, start) in enumerate(windows):
                    ws = flat_window_scores[window_idx]
                    end = start + len(ws)
                    run_score_sums[seq_idx][start:end] += ws
                    run_score_counts[seq_idx][start:end] += 1

                timestep_scores: List[np.ndarray] = []
                timestep_labels: List[np.ndarray] = []
                for seq_idx in range(len(run_score_sums)):
                    counts = run_score_counts[seq_idx]
                    scores = np.zeros_like(run_score_sums[seq_idx], dtype=np.float32)
                    covered = counts > 0
                    if np.any(covered):
                        scores[covered] = (
                            run_score_sums[seq_idx][covered] / counts[covered]
                        ).astype(np.float32)
                    scores = self._fill_uncovered_with_nearest(scores, counts)
                    timestep_scores.append(scores.astype(np.float32))
                    timestep_labels.append(run_labels[seq_idx])

                return (
                    np.concatenate(timestep_scores, axis=0),
                    np.concatenate(timestep_labels, axis=0),
                )

        # Fallback: window-level behavior
        scores = np.concatenate(all_window_scores, axis=0) if all_window_scores else np.array([])
        labels_arr = np.concatenate(all_window_labels, axis=0) if all_window_labels else np.array([])
        return scores.reshape(-1), labels_arr.reshape(-1)
