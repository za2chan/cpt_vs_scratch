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

        When encoder and embedder are frozen (default), uses embedding cache:
        encoder output is computed once and reused across epochs, giving 5-10x speedup.
        """
        if self.model is None or self._task_name != "forecasting":
            self.load_pretrained(task_name="forecasting")

        # Use cached training when encoder is frozen
        if self.config.model.freeze_encoder and self.config.model.freeze_embedder:
            return self._fine_tune_cached(train_loader, val_loader)

        return self._fine_tune_full(train_loader, val_loader)

    def _fine_tune_cached(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune with embedding cache (head-only, encoder skipped after 1st pass)."""
        from mfm.models.moment.embedding_cache import (
            extract_forecasting_cache,
            CachedForecastingDataset,
            cleanup_cache,
        )

        print("Starting MOMENT fine-tuning (embedding cache mode)...")
        print(f"  Hyperparams: lr={self.config.training.moment_ft_learning_rate}, "
              f"batch_size={train_loader.batch_size or self.config.training.batch_size}, "
              f"epochs={self.config.training.ft_epochs}, "
              f"head_type={self.config.model.head_type}")
        cache_paths = []

        # Step 1: Cache encoder outputs to disk
        train_cache_path = extract_forecasting_cache(
            self.model, train_loader, self.device,
            self._pad_to_seq_len, _convert_to_moment_format,
        )
        cache_paths.append(train_cache_path)
        cached_train_ds = CachedForecastingDataset(train_cache_path)
        cached_train_loader = DataLoader(
            cached_train_ds,
            batch_size=train_loader.batch_size or self.config.training.batch_size,
            shuffle=True, num_workers=0,
        )

        cached_val_loader = None
        if val_loader is not None:
            val_cache_path = extract_forecasting_cache(
                self.model, val_loader, self.device,
                self._pad_to_seq_len, _convert_to_moment_format,
            )
            cache_paths.append(val_cache_path)
            cached_val_ds = CachedForecastingDataset(val_cache_path)
            cached_val_loader = DataLoader(
                cached_val_ds,
                batch_size=val_loader.batch_size or self.config.training.batch_size,
                shuffle=False, num_workers=0,
            )

        # Step 2: Train head only
        self.model.train()
        head = self.model.head
        normalizer = self.model.normalizer

        ft_lr = self.config.training.moment_ft_learning_rate
        ft_wd = self.config.training.moment_ft_weight_decay

        # Only optimize head parameters
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=ft_lr, weight_decay=ft_wd,
        )
        criterion = nn.MSELoss()

        epoch_steps = len(cached_train_loader)
        total_epoch_iterations = epoch_steps * self.config.training.ft_epochs
        max_iter = self.config.training.ft_max_iterations
        if max_iter > 0 and max_iter < total_epoch_iterations:
            total_steps = max_iter
            use_iteration_limit = True
        else:
            total_steps = total_epoch_iterations
            use_iteration_limit = False

        print(f"  Optimizer: AdamW, lr={ft_lr}, weight_decay={ft_wd}")

        scheduler = OneCycleLR(
            optimizer, max_lr=ft_lr, total_steps=total_steps,
            pct_start=self.config.training.moment_ft_pct_start,
        )

        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_loss = float("inf")
        train_losses = []
        global_step = 0

        # Milestone checkpointing
        milestone = None
        if self.config.training.ft_save_milestones and hasattr(self, '_milestone_dir'):
            from mfm.models.moment.milestone import MilestoneTracker
            milestone = MilestoneTracker(
                total_steps, self.config.training.ft_milestone_pcts, self._milestone_dir,
            )

        for epoch in range(self.config.training.ft_epochs):
            epoch_losses = []

            for enc_out, norm_mean, norm_std, forecast in tqdm(
                cached_train_loader,
                desc=f"Epoch {epoch+1}/{self.config.training.ft_epochs}",
            ):
                if use_iteration_limit and global_step >= total_steps:
                    break

                optimizer.zero_grad()

                enc_out = enc_out.to(self.device)
                norm_mean = norm_mean.to(self.device)
                norm_std = norm_std.to(self.device)
                forecast = forecast.to(self.device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    dec_out = head(enc_out)
                    # Denormalize: restore normalizer state then denorm
                    normalizer.mean = norm_mean
                    normalizer.stdev = norm_std
                    dec_out = normalizer(x=dec_out, mode="denorm")
                    loss = criterion(dec_out, forecast)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), self.config.training.gradient_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                epoch_losses.append(loss.item())
                global_step += 1

                if milestone:
                    milestone.check_and_save(global_step, head)

            if use_iteration_limit and global_step >= total_steps:
                avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
                train_losses.append(avg_loss)
                print(f"Reached max_iterations ({total_steps}). Stopping training.")
                break

            avg_loss = np.mean(epoch_losses)
            train_losses.append(avg_loss)

            if cached_val_loader is not None:
                val_loss = self._validate_cached(cached_val_loader, criterion)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                print(f"Epoch {epoch+1}: Train Loss = {avg_loss:.6f}, Val Loss = {val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}: Train Loss = {avg_loss:.6f}")

        if milestone:
            milestone.save_final(head)

        print("Fine-tuning completed.")
        cleanup_cache(*cache_paths)
        return {"train_loss": train_losses[-1], "val_loss": best_val_loss}

    def _validate_cached(self, cached_val_loader: DataLoader, criterion: nn.Module) -> float:
        """Validate using cached embeddings."""
        self.model.eval()
        head = self.model.head
        normalizer = self.model.normalizer
        val_losses = []

        with torch.no_grad():
            for enc_out, norm_mean, norm_std, forecast in cached_val_loader:
                enc_out = enc_out.to(self.device)
                norm_mean = norm_mean.to(self.device)
                norm_std = norm_std.to(self.device)
                forecast = forecast.to(self.device)

                dec_out = head(enc_out)
                normalizer.mean = norm_mean
                normalizer.stdev = norm_std
                dec_out = normalizer(x=dec_out, mode="denorm")
                loss = criterion(dec_out, forecast)
                val_losses.append(loss.item())

        self.model.train()
        return np.mean(val_losses)

    def _fine_tune_full(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune with full forward pass (when encoder is not frozen)."""
        print("Starting MOMENT fine-tuning...")
        print(f"  Hyperparams: lr={self.config.training.moment_ft_learning_rate}, "
              f"batch_size={train_loader.batch_size or self.config.training.batch_size}, "
              f"epochs={self.config.training.ft_epochs}, "
              f"head_type={self.config.model.head_type}")
        self.model.train()

        ft_lr = self.config.training.moment_ft_learning_rate
        ft_wd = self.config.training.moment_ft_weight_decay

        optimizer = self._build_optimizer_with_icm(ft_lr, ft_wd)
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

        milestone = None
        if self.config.training.ft_save_milestones and hasattr(self, '_milestone_dir'):
            from mfm.models.moment.milestone import MilestoneTracker
            milestone = MilestoneTracker(
                total_steps, self.config.training.ft_milestone_pcts, self._milestone_dir,
            )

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
                self._set_icm_channels(timeseries.shape[1])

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

                if milestone:
                    milestone.check_and_save(global_step, self.model.head)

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

        if milestone:
            milestone.save_final(self.model.head)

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
                self._set_icm_channels(timeseries.shape[1])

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
        inverse_transform: bool = True,
        channel_independent: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None or self._task_name != "forecasting":
            self.load_pretrained(task_name="forecasting")

        self.model.eval()
        all_predictions = []
        all_ground_truth = []

        target_idx = -1
        if not channel_independent and hasattr(data_loader.dataset, "get_target_index"):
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
                self._set_icm_channels(timeseries.shape[1])

                output = self.model(x_enc=timeseries, input_mask=input_mask)
                pred = output.forecast.cpu().numpy()  # [batch, n_features, pred_len]
                gt = forecast_gt.numpy()

                if channel_independent:
                    # Return all channels: [batch, n_channels, pred_len]
                    all_predictions.append(pred)
                    all_ground_truth.append(gt)
                else:
                    pred_target = pred[:, target_idx, :]
                    gt_target = gt[:, target_idx, :]
                    all_predictions.append(pred_target)
                    all_ground_truth.append(gt_target)

        predictions = np.concatenate(all_predictions, axis=0)
        ground_truth = np.concatenate(all_ground_truth, axis=0)

        # Inverse transform (skip for channel-independent or normalized-space evaluation)
        if (
            not channel_independent
            and inverse_transform
            and hasattr(data_loader.dataset, "y_scaler")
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
