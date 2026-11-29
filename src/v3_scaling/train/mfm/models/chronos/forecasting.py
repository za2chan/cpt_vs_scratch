"""
Chronos-2 forecasting task — fine-tune and predict.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.models.chronos.base import ChronosBackend
from mfm.data.dataset import TimeSeriesDataset, ChronosDatasetWrapper


class ChronosForecasting(ChronosBackend):
    """Chronos-2 forecasting: fine-tune and predict."""

    def __init__(self, config):
        super().__init__(config)
        self.pred_quantiles_: Dict[str, Optional[np.ndarray]] = {
            "lower": None,
            "upper": None,
        }

    # ------------------------------------------------------------------
    # Fine-tune
    # ------------------------------------------------------------------

    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        if self.pipeline is None:
            self.load_pretrained()

        train_dataset = train_loader.dataset
        val_dataset = val_loader.dataset if val_loader else None

        # Select covariates
        if hasattr(train_dataset, "data"):
            self.select_covariates(
                train_dataset.data, self.config.model.cov_corr_threshold
            )

        print("Preparing data for fine-tuning...")
        train_inputs = self._prepare_chronos_inputs(train_dataset)
        val_inputs = (
            self._prepare_chronos_inputs(val_dataset) if val_dataset else None
        )

        print(f"Fine-tuning on {len(train_inputs)} samples...")
        if val_inputs:
            print(f"Validating on {len(val_inputs)} samples...")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Compute num_steps
        ft_batch_size = min(self.config.training.batch_size, 8)
        total_epoch_iterations = self.config.training.ft_epochs * (
            len(train_inputs) // ft_batch_size + 1
        )
        max_iter = self.config.training.ft_max_iterations

        if max_iter > 0 and max_iter < total_epoch_iterations:
            num_steps = max_iter
            print(f"Using max_iterations limit: {max_iter}")
        else:
            num_steps = total_epoch_iterations

        finetune_mode = "lora" if self.config.model.use_lora else "full"
        print(
            f"Starting fine-tuning: mode={finetune_mode}, "
            f"batch_size={ft_batch_size}, num_steps={num_steps}"
        )

        # Early stopping setup
        fit_kwargs: Dict[str, Any] = {}
        callbacks: list = []

        if self.config.training.ft_early_stopping and val_inputs:
            from transformers import EarlyStoppingCallback

            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=self.config.training.ft_early_stopping_patience,
                )
            )
            fit_kwargs.update(
                eval_strategy="steps",
                eval_steps=self.config.training.ft_eval_steps,
                save_strategy="steps",
                save_steps=self.config.training.ft_eval_steps,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )
            print(
                f"Early stopping enabled: patience={self.config.training.ft_early_stopping_patience}, "
                f"eval_steps={self.config.training.ft_eval_steps}"
            )

        self.pipeline = self.pipeline.fit(
            inputs=train_inputs,
            validation_inputs=val_inputs,
            prediction_length=self.config.data.pred_len,
            num_steps=num_steps,
            learning_rate=self.config.training.ft_learning_rate,
            batch_size=ft_batch_size,
            logging_steps=100,
            finetune_mode=finetune_mode,
            callbacks=callbacks or None,
            **fit_kwargs,
        )

        print("Fine-tuning completed.")
        return {"status": "completed", "num_steps": num_steps}

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.pipeline is None:
            self.load_pretrained()

        dataset = data_loader.dataset

        wrapper = ChronosDatasetWrapper(dataset, self.covariate_list)
        context_df, _, y_true_df = wrapper.build_dataframes()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        unique_ids = context_df["id"].unique()
        chunk_size = 100
        pred_dfs = []

        print(f"Generating predictions with Chronos on {len(unique_ids)} sequences...")

        for i in tqdm(range(0, len(unique_ids), chunk_size), desc="Predicting"):
            batch_ids = unique_ids[i : i + chunk_size]
            batch_context = context_df[context_df["id"].isin(batch_ids)].copy()

            batch_pred = self.pipeline.predict_df(
                batch_context,
                future_df=None,
                prediction_length=self.config.data.pred_len,
                quantile_levels=[0.1, 0.5, 0.9],
                cross_learning=self.config.model.use_cross_learning,
                id_column="id",
                timestamp_column="TimeStamp",
                target=self.config.data.target,
                batch_size=16,
            )
            pred_dfs.append(batch_pred)

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        pred_df = pd.concat(pred_dfs, ignore_index=True)

        # Extract predictions, quantiles, and ground truth
        pred_col = "0.5" if "0.5" in pred_df.columns else "median"
        lower_col = "0.1" if "0.1" in pred_df.columns else None
        upper_col = "0.9" if "0.9" in pred_df.columns else None
        target_col = self.config.data.target

        predictions = []
        pred_lower = []
        pred_upper = []
        ground_truth = []

        for sid in y_true_df["id"].unique():
            sid_mask = pred_df["id"] == sid
            predictions.append(pred_df[sid_mask][pred_col].values)
            if lower_col:
                pred_lower.append(pred_df[sid_mask][lower_col].values)
            if upper_col:
                pred_upper.append(pred_df[sid_mask][upper_col].values)
            ground_truth.append(
                y_true_df[y_true_df["id"] == sid][target_col].values
            )

        predictions = np.array(predictions)
        ground_truth = np.array(ground_truth)
        pred_lower = np.array(pred_lower) if pred_lower else None
        pred_upper = np.array(pred_upper) if pred_upper else None

        # Inverse transform
        if hasattr(dataset, "y_scaler") and dataset.y_scaler is not None:
            scaler = dataset.y_scaler
            predictions = (
                scaler.inverse_transform(predictions.reshape(-1, 1))
                .flatten()
                .reshape(predictions.shape)
            )
            ground_truth = (
                scaler.inverse_transform(ground_truth.reshape(-1, 1))
                .flatten()
                .reshape(ground_truth.shape)
            )
            if pred_lower is not None:
                pred_lower = (
                    scaler.inverse_transform(pred_lower.reshape(-1, 1))
                    .flatten()
                    .reshape(pred_lower.shape)
                )
            if pred_upper is not None:
                pred_upper = (
                    scaler.inverse_transform(pred_upper.reshape(-1, 1))
                    .flatten()
                    .reshape(pred_upper.shape)
                )

        self.pred_quantiles_ = {"lower": pred_lower, "upper": pred_upper}
        return predictions, ground_truth

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _prepare_chronos_inputs(self, dataset: TimeSeriesDataset) -> List[Dict]:
        """Prepare inputs in Chronos format."""
        inputs = []
        seq_len = self.config.data.seq_len
        pred_len = self.config.data.pred_len
        total_len = seq_len + pred_len
        target_col = self.config.data.target
        df = dataset.data

        for end in dataset.using_index_list:
            start = end - total_len
            if start < 0:
                continue
            window = df.iloc[start:end]
            if "outlier" in window.columns and window["outlier"].any():
                continue

            item: Dict[str, Any] = {"target": window[target_col].values}

            if self.config.model.use_covariates and self.covariate_list:
                item["past_covariates"] = {
                    c: window[c].values for c in self.covariate_list
                }
                item["future_covariates"] = {
                    c: None for c in self.covariate_list
                }

            inputs.append(item)
        return inputs
