"""
MOMENT forecasting task — fine-tune, predict, validate.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from mfm.models.moment.base import MOMENTBackend, _convert_to_moment_format


class MOMENTForecasting(MOMENTBackend):
    """MOMENT forecasting: fine-tune, predict, validate."""

    # ------------------------------------------------------------------
    # Fine-tune
    # ------------------------------------------------------------------

    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """
        Fine-tune the pre-trained MOMENT model for forecasting.

        Encoder and embedder are frozen (freeze_encoder=True, freeze_embedder=True);
        only the forecasting head is trained.

        Techniques:
            - Encoder-frozen transfer learning (head-only training)
            - AdamW optimizer with decoupled weight decay
            - OneCycleLR scheduler (warm-up then cosine anneal)
            - Automatic Mixed Precision (AMP) on CUDA
            - Gradient clipping (max-norm)
            - MSE loss
            - Optional iteration-based early stopping (ft_max_iterations)
        """
        if self.model is None or self._task_name != "forecasting":
            self.load_pretrained(task_name="forecasting")

        print("Starting MOMENT fine-tuning...")
        self.model.train()

        ft_lr = self.config.training.moment_ft_learning_rate
        ft_wd = self.config.training.moment_ft_weight_decay

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=ft_lr, weight_decay=ft_wd
        )
        criterion = nn.MSELoss()

        epoch_steps = len(train_loader)
        total_epoch_iterations = epoch_steps * self.config.training.ft_epochs
        max_iter = self.config.training.ft_max_iterations

        if max_iter > 0 and max_iter < total_epoch_iterations:
            total_steps = max_iter
            use_iteration_limit = True
            print(f"Using max_iterations limit: {max_iter}")
        else:
            total_steps = total_epoch_iterations
            use_iteration_limit = False

        print(f"  Optimizer: AdamW, lr={ft_lr}, weight_decay={ft_wd}")

        scheduler = OneCycleLR(
            optimizer,
            max_lr=ft_lr,
            total_steps=total_steps,
            pct_start=self.config.training.moment_ft_pct_start,
        )

        # Prefer bf16 over fp16: T5-based MOMENT overflows in fp16 with short
        # (padded) sequences, causing NaN loss and silently skipped optimizer steps.
        use_amp = self.device.type == "cuda"
        use_bf16 = use_amp and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        # GradScaler is only needed for fp16 (bf16 doesn't overflow)
        scaler = None if use_bf16 else torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_loss = float("inf")
        train_losses = []
        global_step = 0

        for epoch in range(self.config.training.ft_epochs):
            epoch_losses = []

            for _, batch_data in enumerate(
                tqdm(
                    train_loader,
                    desc=f"Epoch {epoch+1}/{self.config.training.ft_epochs}",
                )
            ):
                if use_iteration_limit and global_step >= total_steps:
                    break

                optimizer.zero_grad()

                if len(batch_data) == 4:
                    seq_x, seq_y, _, _ = batch_data
                    timeseries, forecast, input_mask = _convert_to_moment_format(
                        seq_x, seq_y
                    )
                else:
                    timeseries, forecast, input_mask = batch_data

                timeseries = timeseries.float().to(self.device)
                input_mask = input_mask.long().to(self.device)
                forecast = forecast.float().to(self.device)

                timeseries, input_mask = self._pad_to_seq_len(timeseries, input_mask)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    output = self.model(x_enc=timeseries, input_mask=input_mask)
                    loss = criterion(output.forecast, forecast)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.training.gradient_clip
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config.training.gradient_clip
                    )
                    optimizer.step()
                scheduler.step()

                epoch_losses.append(loss.item())
                global_step += 1

            if use_iteration_limit and global_step >= total_steps:
                avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
                train_losses.append(avg_loss)
                print(f"Reached max_iterations ({total_steps}). Stopping training.")
                break

            avg_loss = np.mean(epoch_losses)
            train_losses.append(avg_loss)

            if val_loader is not None:
                val_loss = self._validate(val_loader, criterion)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                print(
                    f"Epoch {epoch+1}: Train Loss = {avg_loss:.6f}, Val Loss = {val_loss:.6f}"
                )
            else:
                print(f"Epoch {epoch+1}: Train Loss = {avg_loss:.6f}")

        print("Fine-tuning completed.")
        return {"train_loss": train_losses[-1], "val_loss": best_val_loss}

    def _validate(self, val_loader: DataLoader, criterion: nn.Module) -> float:
        use_amp = self.device.type == "cuda"
        use_bf16 = use_amp and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

        self.model.eval()
        val_losses = []

        with torch.no_grad():
            for batch_data in val_loader:
                if len(batch_data) == 4:
                    seq_x, seq_y, _, _ = batch_data
                    timeseries, forecast, input_mask = _convert_to_moment_format(
                        seq_x, seq_y
                    )
                else:
                    timeseries, forecast, input_mask = batch_data

                timeseries = timeseries.float().to(self.device)
                input_mask = input_mask.long().to(self.device)
                forecast = forecast.float().to(self.device)

                timeseries, input_mask = self._pad_to_seq_len(timeseries, input_mask)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    output = self.model(x_enc=timeseries, input_mask=input_mask)
                loss = criterion(output.forecast.float(), forecast)
                val_losses.append(loss.item())

        self.model.train()
        return np.mean(val_losses)

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None or self._task_name != "forecasting":
            self.load_pretrained(task_name="forecasting")

        self.model.eval()
        all_predictions = []
        all_ground_truth = []

        target_idx = -1
        if hasattr(data_loader.dataset, "get_target_index"):
            target_idx = data_loader.dataset.get_target_index()

        print("Generating predictions with MOMENT...")

        with torch.no_grad():
            for batch_data in tqdm(data_loader, desc="Predicting"):
                if len(batch_data) == 4:
                    seq_x, seq_y, _, _ = batch_data
                    timeseries, forecast_gt, input_mask = _convert_to_moment_format(
                        seq_x, seq_y
                    )
                else:
                    timeseries, forecast_gt, input_mask = batch_data

                timeseries = timeseries.float().to(self.device)
                input_mask = input_mask.long().to(self.device)

                timeseries, input_mask = self._pad_to_seq_len(timeseries, input_mask)

                output = self.model(x_enc=timeseries, input_mask=input_mask)
                pred = output.forecast.cpu().numpy()  # [batch, n_features, pred_len]
                gt = forecast_gt.numpy()

                pred_target = pred[:, target_idx, :]
                gt_target = gt[:, target_idx, :]

                all_predictions.append(pred_target)
                all_ground_truth.append(gt_target)

        predictions = np.concatenate(all_predictions, axis=0)
        ground_truth = np.concatenate(all_ground_truth, axis=0)

        # Inverse transform
        if (
            hasattr(data_loader.dataset, "y_scaler")
            and data_loader.dataset.y_scaler is not None
        ):
            scaler = data_loader.dataset.y_scaler
            predictions = scaler.inverse_transform(
                predictions.reshape(-1, 1)
            ).reshape(predictions.shape)
            ground_truth = scaler.inverse_transform(
                ground_truth.reshape(-1, 1)
            ).reshape(ground_truth.shape)

        return predictions, ground_truth
