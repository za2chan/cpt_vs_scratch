"""
Time series classification task.

Multiclass classification using foundation model classification head.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from torch.utils.data import DataLoader

from mfm.tasks.base import BaseTask


class ClassificationTask(BaseTask):
    """Time series classification.

    - train(): delegates to backend.fine_tune()
    - predict(): delegates to backend.predict() → (pred_labels, true_labels)
    - evaluate(): accuracy, macro-F1, weighted-F1
    """

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        metrics = self.backend.fine_tune(train_loader, val_loader)
        self._is_trained = True
        return metrics

    def predict(self, data_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        return self.backend.predict(data_loader)

    def evaluate(
        self, predictions: np.ndarray, ground_truth: np.ndarray
    ) -> Dict[str, float]:
        from sklearn.metrics import accuracy_score, f1_score

        pred_labels = predictions.reshape(-1).astype(int)
        true_labels = ground_truth.reshape(-1).astype(int)
        return {
            "accuracy": float(accuracy_score(true_labels, pred_labels)),
            "macro_f1": float(f1_score(true_labels, pred_labels, average="macro")),
            "weighted_f1": float(f1_score(true_labels, pred_labels, average="weighted")),
        }
