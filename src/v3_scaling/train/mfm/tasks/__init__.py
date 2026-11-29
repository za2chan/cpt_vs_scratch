"""
Task layer for MFM.

Tasks define WHAT to do (forecast, detect anomalies, classify).
They use model backends for HOW to do it.
"""

from mfm.tasks.base import BaseTask
from mfm.tasks.forecasting import ForecastingTask
from mfm.tasks.anomaly_detection import AnomalyDetectionTask
from mfm.tasks.classification import ClassificationTask

__all__ = [
    "BaseTask",
    "ForecastingTask",
    "AnomalyDetectionTask",
    "ClassificationTask",
]
