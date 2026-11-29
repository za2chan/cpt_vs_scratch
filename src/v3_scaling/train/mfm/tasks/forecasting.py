"""
Forecasting task for MFM.

Orchestrates fine-tuning, prediction, evaluation, and continual
pretraining with pluggable CL strategies.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from torch.utils.data import DataLoader

from mfm.models.base import BaseBackend
from mfm.config import MFMConfig
from mfm.tasks.base import BaseTask


class ForecastingTask(BaseTask):
    """Time series forecasting task.

    Works with any BaseBackend (Chronos, MOMENT, etc.).
    Uses BaseCLStrategy objects from mfm/strategies/ for CL.
    """

    def __init__(self, backend: BaseBackend, config: MFMConfig):
        super().__init__(backend, config)

    # ------------------------------------------------------------------
    # Fine-tune
    # ------------------------------------------------------------------

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        metrics = self.backend.fine_tune(train_loader, val_loader)
        self._is_trained = True
        return metrics

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, data_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        return self.backend.predict(data_loader)

    # ------------------------------------------------------------------
    # Evaluate (per-sample MSE -> per-sample RMSE -> average)
    # ------------------------------------------------------------------

    def evaluate(
        self, predictions: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        return self.backend.evaluate(predictions, ground_truth)

    # ------------------------------------------------------------------
    # Continual pretraining with pluggable CL strategy
    # ------------------------------------------------------------------

    def continual_pretrain(
        self,
        pretrain_data: List[np.ndarray],
        strategy: str = "none",
    ) -> Dict[str, Any]:
        """Orchestrate continual pretraining with optional CL strategy.

        Creates the strategy object and delegates to backend.continual_pretrain().
        Per-dataset loaders are passed to the strategy via after_dataset() in
        the backend CL loop — no global injection needed.

        For the PN strategy, rare-label samples are loaded automatically so that
        PND/PNO operates on low-frequency events rather than the full dataset.

        Args:
            pretrain_data: List of numpy arrays [T, F]
            strategy: 'none', 'das', 'fisher', 'ewc', or 'pn'

        Returns:
            Dict with average_loss and per_dataset metrics.
        """
        from mfm.strategies import create_strategy

        model = self.backend.get_model()
        if model is None:
            self.backend.load_pretrained(task_name="reconstruction")
            model = self.backend.get_model()

        print(f"Starting continual pretraining with strategy: {strategy}")

        cl_strategy = create_strategy(strategy, model, self.config.continual_learning)

        # For PN: inject per-dataset rare-sample arrays
        if strategy == "pn" and cl_strategy is not None:
            from mfm.data.preprocessing import load_rare_samples

            rare_arrays = load_rare_samples(
                self.config.data.data_dir,
                self.config.data.pretrain_files,
            )
            cl_strategy.set_rare_data(rare_arrays)

        metrics = self.backend.continual_pretrain(pretrain_data, cl_strategy)

        if cl_strategy is not None:
            cl_strategy.cleanup()

        self._is_trained = True
        return metrics
