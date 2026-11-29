"""
Abstract base class for model backends.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from mfm.config import MFMConfig


class BaseBackend(ABC):
    """Abstract base for model backends (Chronos, MOMENT, etc.).

    Backends handle model-specific operations:
    - Loading pretrained weights
    - Fine-tuning on target data
    - Generating predictions
    - Running continual pretraining (with optional CL strategy)

    Backends do NOT know about tasks directly.
    """

    def __init__(self, config: MFMConfig):
        self.config = config
        self.device = self._get_device()
        self.covariate_list: List[str] = []
        self._is_loaded = False

    def _get_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return backend identifier, e.g. 'chronos' or 'moment'."""

    @abstractmethod
    def load_pretrained(self, task_name: str = "forecasting", **kwargs) -> None:
        """Load pretrained model weights."""

    @abstractmethod
    def get_model(self) -> nn.Module:
        """Return the underlying PyTorch model (for CL strategies)."""

    @abstractmethod
    def named_parameters(self) -> Iterator[Tuple[str, nn.Parameter]]:
        """Yield (name, param) for the underlying model."""

    @abstractmethod
    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune on target data."""

    @abstractmethod
    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions. Returns (predictions, ground_truth)."""

    @abstractmethod
    def continual_pretrain_step(
        self,
        data: np.ndarray,
        num_steps: int,
        learning_rate: float,
        batch_size: int,
    ) -> Dict[str, Any]:
        """Run one CL training pass on a single dataset.

        This is a *pure training step* -- no strategy logic (hooks, importance).
        The continual_pretrain() method handles strategy orchestration.

        Returns:
            Dict with at least 'avg_loss'. May also contain:
            - 'train_losses': per-epoch training losses
            - 'val_losses': per-epoch validation losses
        """

    @abstractmethod
    def _get_pt_batch_size(self) -> int:
        """Return pretraining batch size for this backend."""

    @abstractmethod
    def _get_pt_lr(self) -> float:
        """Return pretraining learning rate for this backend."""

    @abstractmethod
    def _compute_num_steps(self, data: np.ndarray, batch_size: int) -> int:
        """Compute number of pretraining steps for a dataset."""

    # ------------------------------------------------------------------
    # Concrete: Continual pretraining with strategy orchestration
    # ------------------------------------------------------------------

    def continual_pretrain(
        self,
        pretrain_data: List[np.ndarray],
        strategy=None,
    ) -> Dict[str, Any]:
        """Orchestrate continual pretraining over multiple datasets.

        Calls strategy.before_training() / strategy.after_dataset() around
        each dataset's training step.

        Args:
            pretrain_data: List of numpy arrays [T, F]
            strategy: A BaseCLStrategy instance (or None for no CL protection)

        Returns:
            Dict with average_loss and per_dataset metrics.
        """
        model = self.get_model()
        if model is None:
            self.load_pretrained(task_name="reconstruction")
            model = self.get_model()

        print(f"Starting continual pretraining ({len(pretrain_data)} datasets)")

        pt_batch_size = self._get_pt_batch_size()
        losses: List[float] = []
        per_dataset_metrics: List[Dict[str, Any]] = []

        for idx, data in enumerate(pretrain_data):
            print(f"\nProcessing dataset {idx + 1}/{len(pretrain_data)}...")

            num_steps = self._compute_num_steps(data, pt_batch_size)

            # 1. Strategy: register hooks (for domains after the first)
            if strategy is not None:
                strategy.before_training(idx)

            # 2. Backend: pure training step
            step_result = self.continual_pretrain_step(
                data=data,
                num_steps=num_steps,
                learning_rate=self._get_pt_lr(),
                batch_size=pt_batch_size,
            )

            # Normalise return value (backward compat with float returns)
            if isinstance(step_result, (int, float)):
                step_result = {
                    "avg_loss": float(step_result),
                    "train_losses": [],
                    "val_losses": [],
                }
            losses.append(step_result.get("avg_loss", 0.0))
            per_dataset_metrics.append(step_result)

            # 3. Strategy: after-dataset processing via lifecycle hook
            if strategy is not None:
                loader = self._build_cl_loader(data, pt_batch_size)
                criterion = nn.MSELoss(reduction="none")
                strategy.after_dataset(
                    loader,
                    criterion,
                    self.device,
                    importance_fn=lambda _d=data: self._compute_probe_importance(
                        strategy, _d, pt_batch_size
                    ),
                )

        # 4. Strategy: post-CL hook (e.g. PN summary)
        if strategy is not None and hasattr(strategy, "after_all_datasets"):
            strategy.after_all_datasets(self.device)

        # 5. Plot loss curves if step-level data is available
        self._plot_cl_losses(per_dataset_metrics)

        print("\nContinual pretraining completed.")
        return {
            "average_loss": float(np.mean(losses)) if losses else 0.0,
            "per_dataset": per_dataset_metrics,
        }

    def _plot_cl_losses(
        self,
        per_dataset_metrics: List[Dict[str, Any]],
    ) -> None:
        """Plot train/val loss curves across all CL datasets.

        Saves to both the experiment output dir and scripts/result/.
        """
        # Check if step-level data exists
        has_steps = any(
            m.get("step_train_losses") for m in per_dataset_metrics
        )
        if not has_steps:
            return

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("  matplotlib not available — skipping loss curve plot.")
            return

        # Gather step-level losses across datasets
        all_train = []
        all_val_steps = []
        all_val_losses_plot = []
        dataset_boundaries = []
        offset = 0

        for i, m in enumerate(per_dataset_metrics):
            steps = m.get("step_train_losses", [])
            val_ckpts = m.get("step_val_checkpoints", [])

            all_train.extend(steps)
            for s, v in val_ckpts:
                all_val_steps.append(s + offset)
                all_val_losses_plot.append(v)

            offset += len(steps)
            dataset_boundaries.append(offset)

        if not all_train:
            return

        n = len(all_train)
        train_steps = list(range(1, n + 1))

        # Smoothed train loss (exponential moving average, per-dataset reset)
        smoothed = []
        ds_start = 0
        for i, m in enumerate(per_dataset_metrics):
            ds_len = len(m.get("step_train_losses", []))
            ds_end = ds_start + ds_len
            alpha = min(0.3, 10.0 / max(ds_len, 1))  # faster EMA for short datasets
            ema = all_train[ds_start] if ds_start < len(all_train) else 0.0
            for j in range(ds_start, ds_end):
                ema = alpha * all_train[j] + (1 - alpha) * ema
                smoothed.append(ema)
            ds_start = ds_end

        fig, ax = plt.subplots(figsize=(12, 5))

        # Raw train (faint)
        ax.plot(train_steps, all_train, color="#1f77b4", alpha=0.15, linewidth=0.5)
        # Smoothed train
        ax.plot(train_steps, smoothed, color="#1f77b4", linewidth=1.8, label="Train (smoothed)")
        # Val checkpoints
        if all_val_steps:
            ax.plot(
                all_val_steps, all_val_losses_plot,
                "o-", color="#d62728", markersize=4, linewidth=1.5,
                label="Validation",
            )

        # Dataset boundaries (with staggered labels to avoid overlap)
        boundary_color = "#888888"
        for i, boundary in enumerate(dataset_boundaries[:-1]):
            ax.axvline(
                x=boundary, color=boundary_color,
                linestyle="--", linewidth=1.0, alpha=0.6,
            )
            # Stagger vertical position to avoid overlapping labels
            y_frac = 0.95 - 0.08 * i
            ax.text(
                boundary + 1, ax.get_ylim()[1] * y_frac,
                f"DS{i+1}",
                fontsize=8, color=boundary_color,
                fontweight="bold", va="top",
            )

        ax.set_xlabel("Training Step (global)")
        ax.set_ylabel("Reconstruction Loss (MSE)")
        ax.set_title("Continual Pretraining — Train / Val Loss Curve")
        ax.legend(loc="upper right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        # Save to experiment output dir
        from pathlib import Path

        output_dir = Path(self.config.output.output_dir) / self.config.output.experiment_name
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(plots_dir / "cl_loss_curve.png", dpi=150)

        # Also save to scripts/result/ if it exists
        scripts_result = Path("scripts/result")
        if not scripts_result.exists():
            # Try from project root
            for candidate in [Path("scripts/result"), Path("../scripts/result")]:
                if candidate.exists():
                    scripts_result = candidate
                    break
            else:
                scripts_result.mkdir(parents=True, exist_ok=True)
        fig.savefig(scripts_result / "cl_loss_curve.png", dpi=150)

        plt.close(fig)
        print(f"  Loss curve saved to {plots_dir / 'cl_loss_curve.png'}")

    def _build_cl_loader(self, data: np.ndarray, batch_size: int) -> DataLoader:
        """Build a DataLoader from raw pretrain data for strategy use."""
        from mfm.data.dataset import PretrainDataset

        dataset = PretrainDataset(data, context_length=self.config.data.seq_len)
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    def _compute_probe_importance(
        self,
        strategy,
        data: np.ndarray,
        batch_size: int,
    ) -> None:
        """Compute importance via probe training for CL strategies.

        Default implementation uses a PretrainDataset loader and delegates
        to strategy.compute_importance(). Override in subclasses for
        model-specific probing (e.g. Chronos uses HF Trainer).
        """
        from mfm.data.dataset import PretrainDataset
        dataset = PretrainDataset(data, context_length=self.config.data.seq_len)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        criterion = nn.MSELoss(reduction="none")
        strategy.compute_importance(loader, criterion, self.device)

    # ------------------------------------------------------------------
    # Concrete: Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate predictions against ground truth.

        Per-sample MSE -> per-sample RMSE -> average.

        Returns:
            Dictionary with MSE, RMSE, MAE metrics
        """
        error = predictions - ground_truth

        # Per-sample metrics, then average across samples
        sample_mse = np.mean(error ** 2, axis=-1)
        sample_rmse = np.sqrt(sample_mse)
        sample_mae = np.mean(np.abs(error), axis=-1)

        return {
            "mse": float(np.mean(sample_mse)),
            "rmse": float(np.mean(sample_rmse)),
            "mae": float(np.mean(sample_mae)),
        }

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def select_covariates(
        self,
        data,
        threshold: float = 0.5,
    ) -> List[str]:
        """Select covariates by correlation with target."""
        import pandas as pd

        if not self.config.model.use_covariates:
            self.covariate_list = []
            return []

        target = self.config.data.target
        exclude = ["TimeStamp", "outlier", target]
        candidates = [c for c in data.columns if c not in exclude]
        if not candidates:
            self.covariate_list = []
            return []

        correlations = data[candidates].corrwith(data[target], numeric_only=True)
        correlations = correlations.fillna(0)
        self.covariate_list = [
            c for c in candidates if abs(correlations.get(c, 0)) >= threshold
        ]
        print(f"Selected {len(self.covariate_list)} covariates: {self.covariate_list}")
        return self.covariate_list

    def save(self, path: str) -> None:
        model = self.get_model()
        if model is not None:
            torch.save(model.state_dict(), path)

    def load(self, path: str, strict: bool = True) -> None:
        model = self.get_model()
        if model is not None:
            checkpoint = torch.load(path, map_location=self.device)
            # Support both raw state_dict checkpoints and wrapped training checkpoints.
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
                print("  Detected wrapped checkpoint format; using 'model_state_dict'.")
            else:
                state_dict = checkpoint
            if not strict:
                # Filter out keys with shape mismatches (e.g. forecasting head → reconstruction head)
                model_state = model.state_dict()
                skipped = []
                for key in list(state_dict.keys()):
                    if key in model_state and state_dict[key].shape != model_state[key].shape:
                        skipped.append(key)
                        del state_dict[key]
                if skipped:
                    print(f"  Skipped {len(skipped)} shape-mismatched keys: {skipped}")
            result = model.load_state_dict(state_dict, strict=strict)
            if not strict:
                if result.missing_keys:
                    print(f"  Partial load: {len(result.missing_keys)} missing keys (kept current init)")
                if result.unexpected_keys:
                    print(f"  Partial load: {len(result.unexpected_keys)} unexpected keys (ignored)")
