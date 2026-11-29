"""
MFM Models Module

Model backends for time series foundation models (MOMENT).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mfm.models.base import BaseBackend
from mfm.models.moment import MOMENTBackend, MOMENTForecasting

if TYPE_CHECKING:
    from mfm.config import MFMConfig


def create_backend(model_type: str, config: "MFMConfig", task: str = "forecasting") -> "BaseBackend":
    """Create a model backend by type and task.

    Args:
        model_type: 'moment'
        config: MFM configuration
        task: 'forecasting', 'anomaly_detection', or 'classification'

    Returns:
        BaseBackend instance
    """
    model_type = model_type.lower()

    if model_type == "moment":
        if task == "forecasting":
            return MOMENTForecasting(config)
        elif task == "anomaly_detection":
            from mfm.models.moment.anomaly_detection import MOMENTAnomalyDetection
            return MOMENTAnomalyDetection(config)
        elif task == "classification":
            from mfm.models.moment.classification import MOMENTClassification
            return MOMENTClassification(config)
        raise ValueError(f"Unknown task: {task}")
    raise ValueError(f"Unknown backend: {model_type}. Available: ['moment']")


__all__ = [
    "BaseBackend",
    "MOMENTBackend",
    "MOMENTForecasting",
    "create_backend",
]
