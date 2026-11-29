"""
Reconstruction task for MFM.

Wraps model backends for time series reconstruction (e.g., masked reconstruction).
Currently supports MOMENT backend only.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from torch.utils.data import DataLoader

from mfm.config import MFMConfig
from mfm.models.base import BaseBackend
from mfm.tasks.base import BaseTask


class ReconstructionTask(BaseTask):
    """Reconstruction task using a model backend.

    Delegates reconstruction logic to the backend (currently MOMENT only).

    Args:
        backend: Model backend instance
        config: MFM configuration
    """

    def __init__(self, backend: BaseBackend, config: MFMConfig):
        super().__init__(backend, config)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Train reconstruction model.

        Delegates to backend's continual_pretrain_step (reconstruction mode).
        """
        raise NotImplementedError(
            "Standalone reconstruction training is not yet implemented. "
            "Use ForecastingTask.continual_pretrain() for MOMENT reconstruction-based CL."
        )

    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate reconstructions.

        Returns:
            (reconstructions, originals) arrays of shape [n_samples, n_features, seq_len]
        """
        if not hasattr(self.backend, "reconstruct"):
            raise NotImplementedError(
                f"Backend {type(self.backend).__name__} does not support reconstruction."
            )
        return self.backend.reconstruct(data_loader)

    def evaluate(
        self,
        reconstructions: np.ndarray,
        originals: np.ndarray,
    ) -> Dict[str, float]:
        """Evaluate reconstruction quality."""
        mse = float(np.mean((reconstructions - originals) ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(reconstructions - originals)))
        return {"mse": mse, "rmse": rmse, "mae": mae}
