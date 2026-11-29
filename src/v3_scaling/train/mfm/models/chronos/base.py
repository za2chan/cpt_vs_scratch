"""
Chronos-2 model backend — common logic (load, CL, probe, save).
"""

from __future__ import annotations

import copy
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mfm.models.base import BaseBackend
from mfm.config import MFMConfig

warnings.filterwarnings("ignore", category=FutureWarning)


class ChronosBackend(BaseBackend):
    """Chronos-2 model backend — common functionality.

    Supports:
    - Loading pretrained weights
    - Continual pretraining step (strategy-agnostic)
    - Importance probing for CL strategies

    Task-specific operations (fine_tune, predict) are in subclasses.
    """

    def __init__(self, config: MFMConfig):
        super().__init__(config)
        self.pipeline = None

    @property
    def backend_name(self) -> str:
        return "chronos"

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_pretrained(self, task_name: str = "forecasting", **kwargs) -> None:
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
        self._is_loaded = True
        print("Chronos-2 loaded successfully.")

    def get_model(self) -> nn.Module:
        if self.pipeline is None:
            return None
        return self.pipeline.model

    def named_parameters(self) -> Iterator[Tuple[str, nn.Parameter]]:
        model = self.get_model()
        if model is not None:
            yield from model.named_parameters()

    # ------------------------------------------------------------------
    # Continual pretraining step (no strategy logic)
    # ------------------------------------------------------------------

    def continual_pretrain_step(
        self,
        data: np.ndarray,
        num_steps: int,
        learning_rate: float,
        batch_size: int,
    ) -> Dict[str, Any]:
        """Train on one pretraining dataset (strategy hooks are external)."""
        if self.pipeline is None:
            self.load_pretrained()

        # Prepare inputs: each feature column as univariate series
        train_inputs = []
        for i in range(data.shape[1]):
            train_inputs.append({"target": data[:, i]})

        print(f"  {len(train_inputs)} time series, {num_steps} steps")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._custom_fit(
            inputs=train_inputs,
            num_steps=num_steps,
            learning_rate=learning_rate,
            batch_size=batch_size,
        )
        # Chronos HF Trainer doesn't expose per-step loss easily
        return {"avg_loss": 0.0, "train_losses": [], "val_losses": []}

    # ------------------------------------------------------------------
    # Backend-specific pretraining config
    # ------------------------------------------------------------------

    def _get_pt_batch_size(self) -> int:
        return min(self.config.training.get_pt_batch_size(), 8)

    def _get_pt_lr(self) -> float:
        return self.config.training.pt_learning_rate

    def _compute_num_steps(self, data: np.ndarray, batch_size: int) -> int:
        n_series = data.shape[1]
        total = self.config.training.pt_epochs * (n_series // batch_size + 1)
        max_iter = self.config.training.pt_max_iterations
        if max_iter > 0 and max_iter < total:
            return max_iter
        return total

    # ------------------------------------------------------------------
    # Importance probing (Chronos-specific)
    # ------------------------------------------------------------------

    def _compute_probe_importance(
        self,
        strategy,
        data: np.ndarray,
        batch_size: int,
    ) -> None:
        """Chronos-specific importance probing via HF Trainer.

        Registers gradient accumulation hooks, runs a few training steps
        through the Chronos pipeline, then collects accumulated gradients
        as importance scores.
        """
        model = self.pipeline.model
        saved_state = copy.deepcopy(model.state_dict())
        accumulated_grads = {}
        probe_hooks = []

        def get_acc_hook(name):
            def hook(grad):
                with torch.no_grad():
                    if name not in accumulated_grads:
                        accumulated_grads[name] = torch.zeros_like(grad).cpu()
                    accumulated_grads[name] += grad.detach().cpu().abs()
                return grad
            return hook

        for name, param in model.named_parameters():
            if param.requires_grad:
                probe_hooks.append(param.register_hook(get_acc_hook(name)))

        # Prepare Chronos-format inputs and run probe training
        train_inputs = [{"target": data[:, i]} for i in range(data.shape[1])]
        probe_steps = getattr(strategy, 'probe_steps', 10)

        try:
            self._custom_fit(
                inputs=train_inputs,
                num_steps=probe_steps,
                learning_rate=self.config.training.pt_learning_rate,
                batch_size=batch_size,
            )
        except Exception as e:
            print(f"  Warning: Probe failed: {e}")

        # Cleanup hooks and restore state
        for h in probe_hooks:
            h.remove()
        model.load_state_dict(saved_state)

        # Accumulate importance (max pooling)
        for name, grad_acc in accumulated_grads.items():
            if name in strategy.importance:
                strategy.importance[name] = torch.maximum(
                    strategy.importance[name], grad_acc,
                )
            else:
                strategy.importance[name] = grad_acc

        summary = strategy.get_importance_summary()
        print(f"  DAS: Importance computed - min: {summary['min']:.6f}, "
              f"max: {summary['max']:.6f}, mean: {summary['mean']:.6f}")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _custom_fit(
        self,
        inputs: List[Dict],
        num_steps: int,
        learning_rate: float,
        batch_size: int,
    ) -> None:
        """Custom fit using existing model instance (preserves DAS hooks)."""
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
