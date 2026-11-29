"""
MOMENT classification backend.

Uses MOMENT's classification head for multiclass time series classification.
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


class MOMENTClassification(MOMENTBackend):
    """MOMENT multiclass classification."""

    def load_pretrained(self, task_name: str = "classification", **kwargs) -> None:
        """Load pretrained model, defaulting to classification."""
        super().load_pretrained(task_name=task_name, **kwargs)

    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune MOMENT for multiclass classification."""
        if self.model is None or self._task_name != "classification":
            self.load_pretrained(task_name="classification")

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
            print("  Disabled gradient checkpointing for classification fine-tuning")

        warnings.filterwarnings(
            "ignore",
            message="None of the inputs have requires_grad=True. Gradients will be None",
            category=UserWarning,
        )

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

    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict class labels using MOMENT classification head."""
        if self.model is None or self._task_name != "classification":
            self.load_pretrained(task_name="classification")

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
