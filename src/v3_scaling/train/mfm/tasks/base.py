"""
Abstract base class for tasks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np
from torch.utils.data import DataLoader

from mfm.models.base import BaseBackend
from mfm.config import MFMConfig


class BaseTask(ABC):
    """Abstract base for all tasks (forecasting, anomaly detection, etc.).

    A task combines a model backend with optional CL strategy
    and defines the train/evaluate/predict workflow.
    """

    def __init__(self, backend: BaseBackend, config: MFMConfig):
        self.backend = backend
        self.config = config
        self._is_trained = False

    @abstractmethod
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Train (fine-tune) the model for this task."""

    @abstractmethod
    def predict(self, data_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions."""

    @abstractmethod
    def evaluate(
        self, predictions: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """Evaluate predictions against ground truth."""

    def run(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        test_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Run the full task pipeline: train, predict, evaluate."""
        results: Dict[str, Any] = {}

        # Train
        train_metrics = self.train(train_loader, val_loader)
        results["train"] = train_metrics

        # Predict + evaluate
        if test_loader is not None:
            predictions, ground_truth = self.predict(test_loader)
            eval_metrics = self.evaluate(predictions, ground_truth)
            results["eval"] = eval_metrics
            results["predictions"] = predictions
            results["ground_truth"] = ground_truth

        return results

    @property
    def is_trained(self) -> bool:
        return self._is_trained
