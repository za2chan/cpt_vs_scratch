"""
Anomaly detection task.

Uses reconstruction error based anomaly scoring with quantile thresholding.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from torch.utils.data import DataLoader

from mfm.tasks.base import BaseTask


class AnomalyDetectionTask(BaseTask):
    """Anomaly detection via reconstruction error thresholds.

    - train(): delegates to backend.fine_tune()
    - predict(): delegates to backend.predict() → (anomaly_scores, labels)
    - evaluate(): quantile thresholding, precision/recall/F1/ROC-AUC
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
        from sklearn.metrics import accuracy_score

        from mfm.evaluation.metrics import compute_adjusted_f1, compute_best_f1, compute_vus_roc, compute_vus_pr

        scores = predictions.reshape(-1)
        labels = ground_truth.reshape(-1).astype(int)
        threshold = float(np.quantile(scores, self.config.data.anomaly_threshold_quantile))
        pred_labels = (scores >= threshold).astype(int)

        f1_metrics = compute_adjusted_f1(labels, pred_labels)
        metrics: Dict[str, float] = {
            **f1_metrics,
            "accuracy": float(accuracy_score(labels, pred_labels)),
            "threshold": threshold,
        }
        if self.config.data.report_vus_roc:
            metrics["vus_roc"] = compute_vus_roc(labels, scores)
            metrics["vus_pr"] = compute_vus_pr(labels, scores)
        if self.config.data.report_best_f1:
            metrics.update(compute_best_f1(labels, scores))
        return metrics
