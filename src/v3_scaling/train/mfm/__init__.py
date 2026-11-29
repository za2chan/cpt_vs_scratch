"""
MFM - Manufacturing Foundation Models

Unified Time Series Forecasting with Continual Learning
Supporting Chronos-2 and MOMENT foundation models.
"""

__version__ = "0.1.0"
__author__ = "MFM Team"

from mfm.config import MFMConfig, load_config
from mfm.runner import MFMRunner

__all__ = [
    "MFMConfig",
    "load_config",
    "MFMRunner",
    "__version__",
]
