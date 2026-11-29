"""
Unified Forecasting Model for MFM.

Supports multiple backends:
- 'chronos': Chronos-2 time series foundation model
- 'moment': MOMENT time series foundation model
"""

from __future__ import annotations

import copy
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import OneCycleLR
from tqdm import tqdm

from mfm.config import MFMConfig
from mfm.models.base import BaseForecaster
from mfm.data.dataset import TimeSeriesDataset, ChronosDatasetWrapper, PretrainDataset

warnings.filterwarnings("ignore", category=FutureWarning)


def _convert_to_moment_format(
    seq_x: torch.Tensor,
    seq_y: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert dataset output to MOMENT format.
    
    Dataset returns: [batch, seq_len, n_features]
    MOMENT expects: [batch, n_features, seq_len]
    """
    timeseries = seq_x.transpose(1, 2)
    forecast = seq_y.transpose(1, 2)
    batch_size, seq_len = seq_x.shape[0], seq_x.shape[1]
    input_mask = torch.ones(batch_size, seq_len)
    return timeseries, forecast, input_mask


class ForecastingModel(BaseForecaster):
    """
    Unified Forecasting Model supporting multiple backends.
    
    Args:
        config: MFMConfig object
        model_type: 'chronos' or 'moment' (default: from config.model.model_type)
    
    Example:
        >>> config = MFMConfig()
        >>> model = ForecastingModel(config, model_type='chronos')
        >>> model.load_pretrained()
        >>> model.fine_tune(train_loader, val_loader)
        >>> predictions, ground_truth = model.predict(test_loader)
        >>> metrics = model.evaluate(predictions, ground_truth)
    """
    
    SUPPORTED_MODELS = ['chronos', 'moment']
    
    def __init__(self, config: MFMConfig, model_type: Optional[str] = None):
        super().__init__(config)
        
        # Determine model type
        self.model_type = model_type or config.model.model_type
        if self.model_type not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"model_type must be one of {self.SUPPORTED_MODELS}, got '{self.model_type}'"
            )
        
        # Model-specific attributes
        self.pipeline = None  # For Chronos
        self.model = None     # For MOMENT
        self.importance: Dict[str, torch.Tensor] = {}  # DAS importance (shared by both models)
        self._task_name = "forecasting"

    def _is_anomaly_task(self) -> bool:
        # Added: central task switch helper
        return self.config.data.task_type == "anomaly_detection"

    def _is_classification_task(self) -> bool:
        return self.config.data.task_type == "classification"
    
    def load_pretrained(self, **kwargs) -> None:
        """Load pretrained model."""
        if self.model_type == 'chronos':
            self._load_chronos()
        else:
            # Added: anomaly task uses reconstruction mode by default
            if "task_name" not in kwargs:
                if self._is_anomaly_task():
                    kwargs["task_name"] = "reconstruction"
                elif self._is_classification_task():
                    kwargs["task_name"] = "classification"
                else:
                    kwargs["task_name"] = "forecasting"
            self._load_moment(**kwargs)
    
    def _load_chronos(self) -> None:
        """Load Chronos-2 pretrained model."""
        try:
            from chronos import BaseChronosPipeline
        except ImportError:
            raise ImportError(
                "chronos-forecasting is required. Install with: pip install chronos-forecasting"
            )
        
        print(f"Loading Chronos-2 from {self.config.model.chronos_model_name}...")
        
        self.pipeline = BaseChronosPipeline.from_pretrained(
            self.config.model.chronos_model_name,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            dtype=torch.bfloat16,
        )
        
        print("Chronos-2 loaded successfully.")
    
    def _load_moment(self, task_name: str = "forecasting") -> None:
        """Load MOMENT pretrained model.

        If switching from reconstruction → forecasting and encoder has been
        trained (e.g. via continual_pretrain), the encoder/embedder weights
        are preserved and only the head is replaced.
        """
        # Check if we can preserve CL-pretrained encoder weights
        if (
            self.model is not None
            and self._task_name == "reconstruction"
            and task_name == "forecasting"
        ):
            self._switch_moment_to_forecasting()
            return

        try:
            from momentfm import MOMENTPipeline
        except ImportError:
            raise ImportError(
                "momentfm is required. Install with: pip install momentfm"
            )

        model_name = self.config.model.moment_model_name
        self._task_name = task_name
        print(f"Loading MOMENT from {model_name} for {task_name}...")

        model_kwargs = {
            "task_name": task_name,
            "head_dropout": self.config.model.head_dropout,
            "weight_decay": self.config.training.weight_decay,
            "freeze_encoder": self.config.model.freeze_encoder,
            "freeze_embedder": self.config.model.freeze_embedder,
            "freeze_head": self.config.model.freeze_head,
        }

        if task_name == "forecasting":
            model_kwargs["forecast_horizon"] = self.config.data.pred_len
        elif task_name == "classification":
            n_channels = self.config.model.classification_n_channels
            n_classes = self.config.model.classification_num_classes
            if n_channels is None or n_classes is None:
                raise ValueError(
                    "classification_n_channels and classification_num_classes must be set before loading MOMENT classification model."
                )
            model_kwargs["n_channels"] = int(n_channels)
            model_kwargs["num_class"] = int(n_classes)

        self.model = MOMENTPipeline.from_pretrained(
            model_name,
            model_kwargs=model_kwargs,
        )
        self.model.init()
        self.model = self.model.to(self.device)

        print("MOMENT loaded successfully.")

    def _disable_moment_gradient_checkpointing(self, reason: str = "") -> None:
        """Disable MOMENT encoder gradient checkpointing to avoid no-grad checkpoint warnings."""
        if self.model is None:
            return
        if hasattr(self.model, "encoder") and hasattr(self.model.encoder, "gradient_checkpointing"):
            if self.model.encoder.gradient_checkpointing:
                self.model.encoder.gradient_checkpointing = False
                msg = "Disabled gradient checkpointing"
                if reason:
                    msg += f" ({reason})"
                print(f"  {msg}")

    def _switch_moment_to_forecasting(self) -> None:
        """Switch MOMENT from reconstruction to forecasting, preserving encoder weights."""
        print("Switching MOMENT from reconstruction → forecasting (preserving encoder)...")

        # Save encoder/embedder weights from CL-pretrained model
        encoder_state = {
            k: v.clone() for k, v in self.model.state_dict().items()
            if not k.startswith("head.")
        }
        print(f"  Saved {len(encoder_state)} encoder/embedder parameter tensors")

        try:
            from momentfm import MOMENTPipeline
        except ImportError:
            raise ImportError("momentfm is required.")

        # Load fresh model with forecasting head
        model_name = self.config.model.moment_model_name
        self.model = MOMENTPipeline.from_pretrained(
            model_name,
            model_kwargs={
                "task_name": "forecasting",
                "forecast_horizon": self.config.data.pred_len,
                "head_dropout": self.config.model.head_dropout,
                "weight_decay": self.config.training.weight_decay,
                "freeze_encoder": self.config.model.freeze_encoder,
                "freeze_embedder": self.config.model.freeze_embedder,
                "freeze_head": self.config.model.freeze_head,
            },
        )
        self.model.init()

        # Restore CL-pretrained encoder weights
        missing, _ = self.model.load_state_dict(encoder_state, strict=False)
        print(f"  Restored encoder weights (new head params: {len(missing)})")

        self.model = self.model.to(self.device)
        self._task_name = "forecasting"
        print("  MOMENT forecasting model ready with CL-pretrained encoder.")
    
    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Fine-tune model on target data."""
        # Added: anomaly-detection fine-tune path (MOMENT reconstruction)
        if self._is_anomaly_task():
            if self.model_type != "moment":
                raise NotImplementedError("Anomaly detection task is currently supported for MOMENT only.")
            return self._fine_tune_moment_anomaly(train_loader, val_loader)
        if self._is_classification_task():
            if self.model_type != "moment":
                raise NotImplementedError("Classification task is currently supported for MOMENT only.")
            return self._fine_tune_moment_classification(train_loader, val_loader)

        if self.model_type == 'chronos':
            return self._fine_tune_chronos(train_loader, val_loader)
        else:
            return self._fine_tune_moment(train_loader, val_loader)
    
    def _fine_tune_chronos(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Fine-tune Chronos-2."""
        if self.pipeline is None:
            self._load_chronos()
        
        train_dataset = train_loader.dataset
        val_dataset = val_loader.dataset if val_loader else None
        
        # Select covariates
        if hasattr(train_dataset, 'data'):
            self.select_covariates(
                train_dataset.data,
                self.config.model.cov_corr_threshold
            )
        
        print("Preparing data for fine-tuning...")
        train_inputs = self._prepare_chronos_inputs(train_dataset)
        val_inputs = self._prepare_chronos_inputs(val_dataset) if val_dataset else None
        
        print(f"Fine-tuning on {len(train_inputs)} samples...")
        if val_inputs:
            print(f"Validating on {len(val_inputs)} samples...")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Compute num_steps
        ft_batch_size = min(self.config.training.batch_size, 8)
        total_epoch_iterations = self.config.training.ft_epochs * (len(train_inputs) // ft_batch_size + 1)
        max_iter = self.config.training.ft_max_iterations
        
        if max_iter > 0 and max_iter < total_epoch_iterations:
            num_steps = max_iter
            print(f"Using max_iterations limit: {max_iter}")
        else:
            num_steps = total_epoch_iterations
        
        finetune_mode = "lora" if self.config.model.use_lora else "full"
        print(f"Starting fine-tuning: mode={finetune_mode}, batch_size={ft_batch_size}, num_steps={num_steps}")

        # Early stopping setup
        fit_kwargs = {}
        callbacks = []

        if self.config.training.ft_early_stopping and val_inputs:
            from transformers import EarlyStoppingCallback

            callbacks.append(EarlyStoppingCallback(
                early_stopping_patience=self.config.training.ft_early_stopping_patience,
            ))
            fit_kwargs.update(
                eval_strategy="steps",
                eval_steps=self.config.training.ft_eval_steps,
                save_strategy="steps",
                save_steps=self.config.training.ft_eval_steps,
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
            )
            print(f"Early stopping enabled: patience={self.config.training.ft_early_stopping_patience}, "
                  f"eval_steps={self.config.training.ft_eval_steps}")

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

        self._is_trained = True
        print("Fine-tuning completed.")
        
        return {"status": "completed", "num_steps": num_steps}
    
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
            
            item = {"target": window[target_col].values}
            
            if self.config.model.use_covariates and self.covariate_list:
                item["past_covariates"] = {
                    c: window[c].values for c in self.covariate_list
                }
                item["future_covariates"] = {
                    c: None for c in self.covariate_list
                }
            
            inputs.append(item)
        
        return inputs
    
    def _fine_tune_moment(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Fine-tune MOMENT."""
        if self.model is None or self._task_name != "forecasting":
            self._load_moment(task_name="forecasting")
        
        print("Starting MOMENT fine-tuning...")
        self.model.train()

        ft_lr = self.config.training.moment_ft_learning_rate
        ft_wd = self.config.training.moment_ft_weight_decay

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=ft_lr,
            weight_decay=ft_wd,
        )

        criterion = nn.MSELoss() if self.config.data.anomaly_criterion == "mse" else nn.L1Loss()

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
        
        use_amp = self.device.type == 'cuda'
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        best_val_loss = float('inf')
        train_losses = []
        global_step = 0

        for epoch in range(self.config.training.ft_epochs):
            epoch_losses = []

            for _, batch_data in enumerate(
                tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.training.ft_epochs}")
            ):
                if use_iteration_limit and global_step >= total_steps:
                    break

                optimizer.zero_grad()

                if len(batch_data) == 4:
                    seq_x, seq_y, _, _ = batch_data
                    timeseries, forecast, input_mask = _convert_to_moment_format(seq_x, seq_y)
                else:
                    timeseries, forecast, input_mask = batch_data

                timeseries = timeseries.float().to(self.device)
                input_mask = input_mask.long().to(self.device)
                forecast = forecast.float().to(self.device)

                timeseries, input_mask = self._pad_to_seq_len(timeseries, input_mask)

                with torch.amp.autocast('cuda', enabled=use_amp):
                    output = self.model(x_enc=timeseries, input_mask=input_mask)
                    loss = criterion(output.forecast, forecast)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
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
                val_loss = self._validate_moment(val_loader, criterion)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                print(f"Epoch {epoch+1}: Train Loss = {avg_loss:.6f}, Val Loss = {val_loss:.6f}")
            else:
                print(f"Epoch {epoch+1}: Train Loss = {avg_loss:.6f}")
        
        self._is_trained = True
        return {"train_loss": train_losses[-1], "val_loss": best_val_loss}
    
    def _validate_moment(
        self,
        val_loader: DataLoader,
        criterion: nn.Module,
    ) -> float:
        """Validate MOMENT model."""
        self.model.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch_data in val_loader:
                if len(batch_data) == 4:
                    seq_x, seq_y, _, _ = batch_data
                    timeseries, forecast, input_mask = _convert_to_moment_format(seq_x, seq_y)
                else:
                    timeseries, forecast, input_mask = batch_data
                
                timeseries = timeseries.float().to(self.device)
                input_mask = input_mask.long().to(self.device)
                forecast = forecast.float().to(self.device)
                
                timeseries, input_mask = self._pad_to_seq_len(timeseries, input_mask)
                
                output = self.model(x_enc=timeseries, input_mask=input_mask)
                loss = criterion(output.forecast, forecast)
                val_losses.append(loss.item())
        
        self.model.train()
        return np.mean(val_losses)
    
    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions.
        
        Args:
            data_loader: DataLoader returning (seq_x, seq_y, seq_x_mark, seq_y_mark)
        
        Returns:
            predictions: Array of shape [n_samples, pred_len]
            ground_truth: Array of shape [n_samples, pred_len]
        """
        # Added: anomaly task returns (anomaly_scores, labels)
        if self._is_anomaly_task():
            if self.model_type != "moment":
                raise NotImplementedError("Anomaly detection task is currently supported for MOMENT only.")
            return self._predict_moment_anomaly(data_loader)
        if self._is_classification_task():
            if self.model_type != "moment":
                raise NotImplementedError("Classification task is currently supported for MOMENT only.")
            return self._predict_moment_classification(data_loader)
        if self.model_type == 'chronos':
            return self._predict_chronos(data_loader)
        else:
            return self._predict_moment(data_loader)

    def _fine_tune_moment_classification(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Fine-tune MOMENT for multiclass classification."""
        if self.model is None or self._task_name != "classification":
            self._load_moment(task_name="classification")
        self._disable_moment_gradient_checkpointing("classification fine-tuning")

        self.model.train()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.moment_ft_learning_rate,
            weight_decay=self.config.training.moment_ft_weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        epoch_steps = len(train_loader)
        total_epoch_iterations = epoch_steps * self.config.training.ft_epochs
        max_iter = self.config.training.ft_max_iterations
        use_iteration_limit = max_iter > 0 and max_iter < total_epoch_iterations
        total_steps = max_iter if use_iteration_limit else total_epoch_iterations
        global_step = 0
        losses: List[float] = []

        for epoch in range(self.config.training.ft_epochs):
            epoch_losses: List[float] = []
            for batch_x, labels, input_mask in tqdm(train_loader, desc=f"Cls Epoch {epoch+1}/{self.config.training.ft_epochs}"):
                if use_iteration_limit and global_step >= total_steps:
                    break
                optimizer.zero_grad()
                batch_x = batch_x.float().to(self.device)
                labels = labels.long().to(self.device)
                input_mask = input_mask.long().to(self.device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    output = self.model(x_enc=batch_x, input_mask=input_mask)
                    loss = criterion(output.logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())
                global_step += 1

            avg = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            losses.append(avg)
            print(f"Epoch {epoch+1}: Classification Loss = {avg:.6f}")
            if use_iteration_limit and global_step >= total_steps:
                print(f"Reached max_iterations ({total_steps}). Stopping classification fine-tuning.")
                break

        self._is_trained = True
        return {"train_loss": losses[-1] if losses else 0.0}

    def _predict_moment_classification(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict class labels using MOMENT classification head."""
        if self.model is None or self._task_name != "classification":
            self._load_moment(task_name="classification")
        self._disable_moment_gradient_checkpointing("classification inference")

        self.model.eval()
        all_pred: List[np.ndarray] = []
        all_true: List[np.ndarray] = []
        with torch.no_grad():
            for batch_x, labels, input_mask in tqdm(data_loader, desc="Predicting classes"):
                batch_x = batch_x.float().to(self.device)
                labels = labels.long().to(self.device)
                input_mask = input_mask.long().to(self.device)
                output = self.model(x_enc=batch_x, input_mask=input_mask)
                pred = torch.argmax(output.logits, dim=-1)
                all_pred.append(pred.cpu().numpy())
                all_true.append(labels.cpu().numpy())

        preds = np.concatenate(all_pred, axis=0) if all_pred else np.array([])
        trues = np.concatenate(all_true, axis=0) if all_true else np.array([])
        return preds, trues

    def _fine_tune_moment_anomaly(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        # Added: temporary anomaly training baseline before custom head integration
        """Fine-tune MOMENT for anomaly detection using reconstruction objective."""
        if self.model is None or self._task_name != "reconstruction":
            self._load_moment(task_name="reconstruction")
        self._disable_moment_gradient_checkpointing("anomaly fine-tuning")

        self.model.train()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.training.moment_ft_learning_rate,
            weight_decay=self.config.training.moment_ft_weight_decay,
        )
        criterion = nn.MSELoss()
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        losses: List[float] = []

        epoch_steps = len(train_loader)
        total_epoch_iterations = epoch_steps * self.config.training.ft_epochs
        max_iter = self.config.training.ft_max_iterations
        use_iteration_limit = max_iter > 0 and max_iter < total_epoch_iterations
        total_steps = max_iter if use_iteration_limit else total_epoch_iterations
        global_step = 0

        for epoch in range(self.config.training.ft_epochs):
            epoch_losses: List[float] = []
            for batch_x, _, input_mask in tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.config.training.ft_epochs}"):
                if use_iteration_limit and global_step >= total_steps:
                    break
                optimizer.zero_grad()
                batch_x = batch_x.float().to(self.device)
                input_mask = input_mask.long().to(self.device)

                b, c, l = batch_x.shape
                batch_x_reshaped = batch_x.reshape(-1, 1, l)
                input_mask_reshaped = input_mask.repeat_interleave(c, dim=0)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    output = self.model(x_enc=batch_x_reshaped, input_mask=input_mask_reshaped, mask=None)
                    reconstruction = output.reconstruction.reshape(b, c, l)
                    loss = criterion(reconstruction, batch_x)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())
                global_step += 1

            avg = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            losses.append(avg)
            print(f"Epoch {epoch+1}: Reconstruction Loss = {avg:.6f}")
            if use_iteration_limit and global_step >= total_steps:
                print(f"Reached max_iterations ({total_steps}). Stopping anomaly fine-tuning.")
                break

        self._is_trained = True
        return {"train_loss": losses[-1] if losses else 0.0}

    def _predict_moment_anomaly(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Added: anomaly score = reconstruction MSE per window
        """Predict anomaly scores with MOMENT reconstruction error."""
        if self.model is None or self._task_name != "reconstruction":
            self._load_moment(task_name="reconstruction")
        self._disable_moment_gradient_checkpointing("anomaly inference")

        self.model.eval()
        all_scores: List[np.ndarray] = []
        all_labels: List[np.ndarray] = []

        with torch.no_grad():
            for batch_x, labels, input_mask in tqdm(data_loader, desc="Scoring anomalies"):
                batch_x = batch_x.float().to(self.device)
                input_mask = input_mask.long().to(self.device)

                b, c, l = batch_x.shape
                batch_x_reshaped = batch_x.reshape(-1, 1, l)
                input_mask_reshaped = input_mask.repeat_interleave(c, dim=0)

                output = self.model.detect_anomalies(
                    x_enc=batch_x_reshaped,
                    input_mask=input_mask_reshaped,
                    anomaly_criterion=self.config.data.anomaly_criterion,
                )
                point_scores = output.anomaly_scores.reshape(b, c, l)
                score = torch.mean(point_scores, dim=(1, 2))

                all_scores.append(score.detach().cpu().numpy())
                all_labels.append(labels.detach().cpu().numpy().astype(np.int64))

        scores = np.concatenate(all_scores, axis=0) if all_scores else np.array([])
        labels = np.concatenate(all_labels, axis=0) if all_labels else np.array([])
        return scores, labels
    
    def _predict_chronos(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions using Chronos-2 via predict_df (same as ChronosForecaster)."""
        if self.pipeline is None:
            self._load_chronos()

        dataset = data_loader.dataset

        # Build dataframes using the same wrapper as ChronosForecaster
        wrapper = ChronosDatasetWrapper(dataset, self.covariate_list)
        context_df, _, y_true_df = wrapper.build_dataframes() 

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Process in chunks
        unique_ids = context_df['id'].unique()
        chunk_size = 100
        pred_dfs = []

        print(f"Generating predictions with Chronos on {len(unique_ids)} sequences...")

        for i in tqdm(range(0, len(unique_ids), chunk_size), desc="Predicting"):
            batch_ids = unique_ids[i:i + chunk_size]
            batch_context = context_df[context_df['id'].isin(batch_ids)].copy()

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
        pred_col = '0.5' if '0.5' in pred_df.columns else 'median'
        lower_col = '0.1' if '0.1' in pred_df.columns else None
        upper_col = '0.9' if '0.9' in pred_df.columns else None
        target_col = self.config.data.target

        predictions = []
        pred_lower = []
        pred_upper = []
        ground_truth = []
        for sid in y_true_df['id'].unique():
            sid_mask = pred_df['id'] == sid
            predictions.append(pred_df[sid_mask][pred_col].values)
            if lower_col:
                pred_lower.append(pred_df[sid_mask][lower_col].values)
            if upper_col:
                pred_upper.append(pred_df[sid_mask][upper_col].values)
            ground_truth.append(y_true_df[y_true_df['id'] == sid][target_col].values)

        predictions = np.array(predictions)
        ground_truth = np.array(ground_truth)
        pred_lower = np.array(pred_lower) if pred_lower else None
        pred_upper = np.array(pred_upper) if pred_upper else None

        # Inverse transform if scaler is available
        if hasattr(dataset, 'y_scaler') and dataset.y_scaler is not None:
            scaler = dataset.y_scaler
            predictions = scaler.inverse_transform(
                predictions.reshape(-1, 1)
            ).flatten().reshape(predictions.shape)
            ground_truth = scaler.inverse_transform(
                ground_truth.reshape(-1, 1)
            ).flatten().reshape(ground_truth.shape)
            if pred_lower is not None:
                pred_lower = scaler.inverse_transform(
                    pred_lower.reshape(-1, 1)
                ).flatten().reshape(pred_lower.shape)
            if pred_upper is not None:
                pred_upper = scaler.inverse_transform(
                    pred_upper.reshape(-1, 1)
                ).flatten().reshape(pred_upper.shape)

        # Store quantiles for downstream use (e.g. plotting)
        self.pred_quantiles_ = {"lower": pred_lower, "upper": pred_upper}

        return predictions, ground_truth
    
    def _predict_moment(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions using MOMENT."""
        if self.model is None or self._task_name != "forecasting":
            self._load_moment(task_name="forecasting")
        
        self.model.eval()
        
        all_predictions = []
        all_ground_truth = []
        
        target_idx = -1
        if hasattr(data_loader.dataset, 'get_target_index'):
            target_idx = data_loader.dataset.get_target_index()
        
        print("Generating predictions with MOMENT...")
        
        with torch.no_grad():
            for batch_data in tqdm(data_loader, desc="Predicting"):
                if len(batch_data) == 4:
                    seq_x, seq_y, _, _ = batch_data
                    timeseries, forecast_gt, input_mask = _convert_to_moment_format(seq_x, seq_y)
                else:
                    timeseries, forecast_gt, input_mask = batch_data
                
                timeseries = timeseries.float().to(self.device)
                input_mask = input_mask.long().to(self.device)
                
                timeseries, input_mask = self._pad_to_seq_len(timeseries, input_mask)
                
                output = self.model(x_enc=timeseries, input_mask=input_mask)
                pred = output.forecast.cpu().numpy()  # [batch, n_features, pred_len]
                gt = forecast_gt.numpy()  # [batch, n_features, pred_len]
                
                # Extract target feature
                pred_target = pred[:, target_idx, :]  # [batch, pred_len]
                gt_target = gt[:, target_idx, :]  # [batch, pred_len]
                
                all_predictions.append(pred_target)
                all_ground_truth.append(gt_target)
        
        predictions = np.concatenate(all_predictions, axis=0)
        ground_truth = np.concatenate(all_ground_truth, axis=0)
        
        # Inverse transform if scaler is available
        if hasattr(data_loader.dataset, 'y_scaler') and data_loader.dataset.y_scaler is not None:
            scaler = data_loader.dataset.y_scaler
            predictions = scaler.inverse_transform(predictions.reshape(-1, 1)).reshape(predictions.shape)
            ground_truth = scaler.inverse_transform(ground_truth.reshape(-1, 1)).reshape(ground_truth.shape)
        
        return predictions, ground_truth
    
    def continual_pretrain(
        self,
        pretrain_data: List[np.ndarray],
        strategy: str = "none",
    ) -> Dict[str, float]:
        """
        Continual pretraining with optional strategy.
        
        Args:
            pretrain_data: List of numpy arrays [T, F]
            strategy: 'none', 'das' (Chronos), 'fisher', or 'ewc' (MOMENT)
        """
        if self.model_type == 'chronos':
            return self._continual_pretrain_chronos(pretrain_data, strategy)
        else:
            return self._continual_pretrain_moment(pretrain_data, strategy)
    
    def _continual_pretrain_chronos(
        self,
        pretrain_data: List[np.ndarray],
        strategy: str = "none",
    ) -> Dict[str, float]:
        """Continual pretraining for Chronos with optional DAS strategy."""
        if self.pipeline is None:
            self._load_chronos()
        
        print(f"Starting continual pretraining with strategy: {strategy}")
        
        use_das = strategy == "das"
        pt_batch_size = min(self.config.training.get_pt_batch_size(), 8)
        
        if use_das:
            print("DAS Enabled: Initializing importance...")
            self.importance = {}
            for name, param in self.pipeline.model.named_parameters():
                if param.requires_grad:
                    self.importance[name] = torch.zeros_like(param).detach().cpu()
        
        losses = []
        
        for idx, data in enumerate(pretrain_data):
            print(f"\nProcessing dataset {idx + 1}/{len(pretrain_data)}...")
            
            train_inputs = []
            for i in range(data.shape[1]):
                series = data[:, i]
                train_inputs.append({"target": series})
            
            print(f"  Dataset {idx + 1}: {len(train_inputs)} time series")
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            mask_hooks = []
            if use_das and self.importance:
                print("  Applying DAS Soft-Masking...")
                mask_hooks = self._register_das_hooks()
            
            total_epoch_iterations = self.config.training.pt_epochs * (len(train_inputs) // pt_batch_size + 1)
            max_iter = self.config.training.pt_max_iterations
            
            if max_iter > 0 and max_iter < total_epoch_iterations:
                num_steps = max_iter
                print(f"  Using max_iterations limit: {max_iter}")
            else:
                num_steps = total_epoch_iterations
            
            self._custom_fit_chronos(
                inputs=train_inputs,
                num_steps=num_steps,
                learning_rate=self.config.training.pt_learning_rate,
                batch_size=pt_batch_size,
            )
            
            for h in mask_hooks:
                h.remove()
            
            if use_das:
                print(f"  Calculating importance for dataset {idx + 1}...")
                self._compute_das_importance(train_inputs, pt_batch_size)
            
            losses.append(0.0)
        
        self._is_trained = True
        print("\nContinual pretraining completed.")
        
        return {"average_loss": np.mean(losses) if losses else 0.0}
    
    def _register_das_hooks(self, model: nn.Module = None) -> List:
        """Register gradient masking hooks for DAS (works with both Chronos and MOMENT)."""
        if model is None:
            model = self.pipeline.model if self.model_type == 'chronos' else self.model

        hooks = []

        def get_mask_hook(name: str):
            imp_cpu = self.importance[name]

            def hook(grad):
                with torch.no_grad():
                    imp = imp_cpu.to(grad.device)
                    mean = imp.mean()
                    std = imp.std() + 1e-6
                    standardized = (imp - mean) / std

                    temperature = self.config.continual_learning.das_temperature
                    soft_mask_val = (torch.tanh(standardized / temperature) + 1) / 2

                    strength = self.config.continual_learning.das_strength
                    mask = 1.0 - (soft_mask_val * strength)

                return grad * mask

            return hook

        for name, param in model.named_parameters():
            if param.requires_grad and name in self.importance:
                hooks.append(param.register_hook(get_mask_hook(name)))

        return hooks
    
    def _compute_das_importance(
        self, train_inputs: List[Dict], batch_size: int
    ) -> None:
        """Compute and accumulate importance scores for DAS."""
        trained_state = copy.deepcopy(self.pipeline.model.state_dict())
        accumulated_grads = {}
        probe_hooks = []
        
        def get_acc_hook(name: str):
            def hook(grad):
                with torch.no_grad():
                    if name not in accumulated_grads:
                        accumulated_grads[name] = torch.zeros_like(grad.detach().cpu())
                    accumulated_grads[name] += grad.detach().cpu().abs()
                return grad
            return hook
        
        for name, param in self.pipeline.model.named_parameters():
            if param.requires_grad:
                probe_hooks.append(param.register_hook(get_acc_hook(name)))
        
        try:
            probe_steps = self.config.continual_learning.probe_steps
            self._custom_fit_chronos(
                inputs=train_inputs,
                num_steps=probe_steps,
                learning_rate=self.config.training.pt_learning_rate,
                batch_size=batch_size,
            )
        except Exception as e:
            print(f"  Warning: Probe failed: {e}")
        
        for h in probe_hooks:
            h.remove()
        
        self.pipeline.model.load_state_dict(trained_state)
        
        for name, current_imp in accumulated_grads.items():
            if name in self.importance:
                self.importance[name] = torch.maximum(
                    self.importance[name], current_imp
                )
            else:
                self.importance[name] = current_imp
    
    def _custom_fit_chronos(
        self,
        inputs: List[Dict],
        num_steps: int,
        learning_rate: float,
        batch_size: int,
    ) -> None:
        """Custom fit for Chronos that uses existing model instance."""
        try:
            from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode
            from chronos.chronos2.trainer import Chronos2Trainer
            from transformers import TrainingArguments
        except ImportError:
            self.pipeline = self.pipeline.fit(
                inputs=inputs,
                prediction_length=self.config.data.pred_len,
                num_steps=num_steps,
                learning_rate=learning_rate,
                batch_size=batch_size,
            )
            return
        
        import time
        from pathlib import Path
        
        context_length = self.pipeline.model.chronos_config.context_length
        prediction_length = self.config.data.pred_len
        
        train_dataset = Chronos2Dataset.convert_inputs(
            inputs=inputs,
            context_length=context_length,
            prediction_length=prediction_length,
            batch_size=batch_size,
            output_patch_size=self.pipeline.model_output_patch_size,
            min_past=prediction_length,
            mode=DatasetMode.TRAIN,
        )
        
        output_dir = Path("chronos-2-finetuned") / time.strftime("%Y-%m-%d_%H-%M-%S")
        
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=batch_size,
            learning_rate=learning_rate,
            lr_scheduler_type="linear",
            warmup_ratio=0.0,
            optim="adamw_torch_fused",
            logging_steps=100,
            max_steps=num_steps,
            gradient_accumulation_steps=1,
            dataloader_num_workers=0,
            bf16=True,
            save_strategy="no",
            report_to="none",
            use_cpu=not torch.cuda.is_available(),
        )
        
        trainer = Chronos2Trainer(
            model=self.pipeline.model,
            args=training_args,
            train_dataset=train_dataset,
        )
        
        trainer.train()
    
    def _continual_pretrain_moment(
        self,
        pretrain_data: List[np.ndarray],
        strategy: str = "none",
    ) -> Dict[str, float]:
        """Continual pretraining for MOMENT with optional DAS strategy.

        Strategies 'das', 'fisher', and 'ewc' all use DAS soft-masking hooks.
        """
        if self.model is None:
            self._load_moment(task_name="reconstruction")

        # Unfreeze ALL parameters for continual pretraining.
        # Config freeze settings (freeze_encoder=True, freeze_embedder=True) are for
        # fine-tuning only. During CL pretraining (reconstruction task), the encoder
        # must be trainable so it can adapt to new domain data.
        unfrozen_count = 0
        for param in self.model.parameters():
            if not param.requires_grad:
                param.requires_grad = True
                unfrozen_count += 1
        if unfrozen_count > 0:
            print(f"  Unfroze {unfrozen_count} parameters for continual pretraining")

        # Disable gradient checkpointing in T5 encoder.
        # MOMENT's T5Stack has gradient_checkpointing=True by default, which uses
        # torch.utils.checkpoint.checkpoint() for each layer. This requires at least
        # one INPUT tensor with requires_grad=True, but our batch data comes from
        # numpy (requires_grad=False). Without this fix, ALL encoder gradients are
        # None — meaning CL pretraining can't update the encoder and DAS importance
        # stays zero for encoder params.
        if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'gradient_checkpointing'):
            self.model.encoder.gradient_checkpointing = False
            print("  Disabled gradient checkpointing for CL pretraining")

        print(f"Starting MOMENT continual pretraining with strategy: {strategy}")

        use_das = strategy in ("das", "fisher", "ewc")
        if strategy in ("fisher", "ewc"):
            print(f"  Note: '{strategy}' strategy uses DAS soft-masking for MOMENT.")

        # MOMENT-specific training settings
        pt_lr = self.config.training.moment_pt_learning_rate
        pt_wd = self.config.training.moment_pt_weight_decay
        pt_batch_size = self.config.training.moment_pt_batch_size
        pt_grad_clip = self.config.training.moment_pt_grad_clip

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=pt_lr,
            weight_decay=pt_wd,
        )
        print(f"  Optimizer: AdamW, lr={pt_lr}, weight_decay={pt_wd}, batch_size={pt_batch_size}")

        criterion = nn.MSELoss(reduction='none')
        all_losses = []

        # Initialize DAS importance
        if use_das:
            print("  DAS: Initializing importance...")
            self.importance = {}
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.importance[name] = torch.zeros_like(param).detach().cpu()

        # AMP setup
        use_amp = self.config.training.use_amp and self.device.type == 'cuda'
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

        for idx, data in enumerate(pretrain_data):
            print(f"\nProcessing dataset {idx + 1}/{len(pretrain_data)}...")

            dataset = PretrainDataset(data, context_length=self.config.data.seq_len)
            loader = DataLoader(
                dataset,
                batch_size=pt_batch_size,
                shuffle=True,
                drop_last=True,
            )

            self.model.train()

            total_epoch_iterations = len(loader) * self.config.training.pt_epochs
            max_iter = self.config.training.pt_max_iterations

            if max_iter > 0 and max_iter < total_epoch_iterations:
                use_iteration_limit = True
                max_steps = max_iter
                print(f"  Using max_iterations limit: {max_iter}")
            else:
                use_iteration_limit = False
                max_steps = total_epoch_iterations

            # Create LR scheduler per dataset
            scheduler = self._create_moment_pt_scheduler(optimizer, max_steps)

            # Apply DAS hooks if importance exists from previous datasets
            mask_hooks = []
            if use_das and any(v.abs().sum() > 0 for v in self.importance.values()):
                print("  Applying DAS Soft-Masking...")
                mask_hooks = self._register_das_hooks(model=self.model)

            global_step = 0

            for epoch in range(self.config.training.pt_epochs):
                epoch_losses = []

                for batch_x, input_mask in tqdm(loader, desc=f"Epoch {epoch+1}"):
                    if use_iteration_limit and global_step >= max_steps:
                        break

                    optimizer.zero_grad()

                    batch_x = batch_x.float().to(self.device)
                    input_mask = input_mask.long().to(self.device)

                    b, c, l = batch_x.shape
                    batch_x_reshaped = batch_x.reshape(-1, 1, l)
                    input_mask_reshaped = input_mask.repeat_interleave(c, dim=0)

                    with torch.amp.autocast('cuda', enabled=use_amp):
                        output = self.model(
                            x_enc=batch_x_reshaped,
                            input_mask=input_mask_reshaped,
                            mask=None,
                        )
                        reconstruction = output.reconstruction.reshape(b, c, l)
                        loss = criterion(reconstruction, batch_x).mean()

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), pt_grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()

                    epoch_losses.append(loss.item())
                    global_step += 1

                avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
                all_losses.append(avg_loss)
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Epoch {epoch+1}: Loss = {avg_loss:.6f}, LR = {current_lr:.2e}")

                if use_iteration_limit and global_step >= max_steps:
                    print(f"  Reached max_iterations ({max_steps}). Stopping.")
                    break

            # Remove DAS hooks
            for h in mask_hooks:
                h.remove()

            # Compute DAS importance for this dataset
            if use_das:
                print(f"  Computing DAS importance for dataset {idx + 1}...")
                self._compute_das_importance_moment(loader, criterion)

        self._is_trained = True
        print("\nContinual pretraining completed.")

        return {"average_loss": np.mean(all_losses) if all_losses else 0.0}

    def _create_moment_pt_scheduler(
        self, optimizer: torch.optim.Optimizer, total_steps: int
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """Create LinearWarmup + CosineAnnealing LR scheduler for MOMENT pretraining."""
        import math

        warmup_steps = self.config.training.moment_pt_warmup_steps
        warmup_lr = self.config.training.moment_pt_warmup_lr
        base_lr = self.config.training.moment_pt_learning_rate
        min_lr = self.config.training.moment_pt_min_lr

        def lr_lambda(step):
            if step < warmup_steps:
                # Linear warmup from warmup_lr to base_lr
                return warmup_lr / base_lr + (1.0 - warmup_lr / base_lr) * step / warmup_steps
            else:
                # Cosine decay from base_lr to min_lr
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                return max(min_lr / base_lr, cosine_decay)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def _compute_das_importance_moment(
        self, loader: DataLoader, criterion: nn.Module
    ) -> None:
        """Compute and accumulate DAS importance scores for MOMENT via probe training."""
        trained_state = copy.deepcopy(self.model.state_dict())
        accumulated_grads = {}
        probe_hooks = []

        def get_acc_hook(name: str):
            def hook(grad):
                with torch.no_grad():
                    if name not in accumulated_grads:
                        accumulated_grads[name] = torch.zeros_like(grad.detach().cpu())
                    accumulated_grads[name] += grad.detach().cpu().abs()
                return grad
            return hook

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                probe_hooks.append(param.register_hook(get_acc_hook(name)))

        # Run probe training steps (gradient checkpointing already disabled
        # in _continual_pretrain_moment, but ensure it here too for safety)
        self.model.train()
        if hasattr(self.model, 'encoder') and hasattr(self.model.encoder, 'gradient_checkpointing'):
            self.model.encoder.gradient_checkpointing = False

        pt_lr = self.config.training.moment_pt_learning_rate
        probe_optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=pt_lr,
            weight_decay=self.config.training.moment_pt_weight_decay,
        )

        probe_steps = self.config.continual_learning.probe_steps
        step = 0

        try:
            for batch_x, input_mask in loader:
                if step >= probe_steps:
                    break

                probe_optimizer.zero_grad()

                batch_x = batch_x.float().to(self.device)
                input_mask = input_mask.long().to(self.device)

                b, c, l = batch_x.shape
                batch_x_reshaped = batch_x.reshape(-1, 1, l)
                input_mask_reshaped = input_mask.repeat_interleave(c, dim=0)

                output = self.model(
                    x_enc=batch_x_reshaped,
                    input_mask=input_mask_reshaped,
                    mask=None,
                )

                reconstruction = output.reconstruction.reshape(b, c, l)
                loss = criterion(reconstruction, batch_x).mean()
                loss.backward()
                probe_optimizer.step()
                step += 1
        except Exception as e:
            print(f"  Warning: Probe failed: {e}")

        for h in probe_hooks:
            h.remove()

        # Restore model state (undo probe training)
        self.model.load_state_dict(trained_state)

        # Accumulate importance via max pooling
        for name, current_imp in accumulated_grads.items():
            if name in self.importance:
                self.importance[name] = torch.maximum(
                    self.importance[name], current_imp
                )
            else:
                self.importance[name] = current_imp
    
    def _get_transformer_config(self) -> Dict[str, int]:
        """Extract transformer configuration."""
        if hasattr(self.model.encoder, 'config'):
            config = self.model.encoder.config
            return {
                'n_layers': config.num_layers,
                'n_heads': config.num_heads,
                'd_model': config.d_model,
                'd_ff': config.d_ff,
            }
        return {
            'n_layers': 8,
            'n_heads': 6,
            'd_model': 512,
            'd_ff': 2048,
        }
    
    def _pad_to_seq_len(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        seq_len: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pad or truncate to expected sequence length."""
        b, c, l = x.shape
        
        if l == seq_len:
            return x, mask
        
        if l > seq_len:
            return x[..., -seq_len:], mask[..., -seq_len:]
        
        pad = seq_len - l
        x_pad = torch.zeros((b, c, pad), device=x.device, dtype=x.dtype)
        m_pad = torch.zeros((b, pad), device=mask.device, dtype=torch.long)
        
        return torch.cat([x_pad, x], dim=-1), torch.cat([m_pad, mask], dim=-1)
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = {
            "model_type": self.model_type,
            "is_trained": self._is_trained,
        }
        
        if self.model_type == 'chronos':
            info["model_name"] = self.config.model.chronos_model_name
            info["pipeline_loaded"] = self.pipeline is not None
        else:
            info["model_name"] = self.config.model.moment_model_name
            info["task_name"] = self._task_name
            info["model_loaded"] = self.model is not None
        
        return info
