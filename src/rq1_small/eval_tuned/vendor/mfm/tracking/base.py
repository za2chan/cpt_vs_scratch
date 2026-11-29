"""
Base tracker class for experiment tracking.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np


class BaseTracker(ABC):
    """
    Abstract base class for experiment tracking.
    
    All trackers (WandB, MLflow, TensorBoard) should inherit from this.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize tracker.
        
        Args:
            config: Tracker configuration
        """
        self.config = config or {}
        self._run_id: Optional[str] = None
        self._is_initialized = False
    
    @abstractmethod
    def init(
        self,
        project: str,
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Initialize a tracking run.
        
        Args:
            project: Project name
            run_name: Run name (optional)
            tags: Run tags
            config: Run configuration to log
        """
        pass
    
    @abstractmethod
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        """
        Log metrics.
        
        Args:
            metrics: Dictionary of metric name -> value
            step: Training step (optional)
        """
        pass
    
    @abstractmethod
    def log_params(self, params: Dict[str, Any]) -> None:
        """
        Log parameters.
        
        Args:
            params: Dictionary of parameter name -> value
        """
        pass
    
    @abstractmethod
    def log_artifact(
        self,
        local_path: str | Path,
        artifact_name: Optional[str] = None,
    ) -> None:
        """
        Log an artifact (file or directory).
        
        Args:
            local_path: Path to local file or directory
            artifact_name: Name for the artifact
        """
        pass
    
    @abstractmethod
    def log_figure(
        self,
        figure: Any,
        name: str,
    ) -> None:
        """
        Log a figure/plot.
        
        Args:
            figure: Matplotlib figure or similar
            name: Figure name
        """
        pass
    
    @abstractmethod
    def finish(self) -> None:
        """Finish the tracking run."""
        pass
    
    @property
    def run_id(self) -> Optional[str]:
        """Get current run ID."""
        return self._run_id
    
    @property
    def is_initialized(self) -> bool:
        """Check if tracker is initialized."""
        return self._is_initialized
    
    def log_table(
        self,
        name: str,
        columns: List[str],
        data: List[List[Any]],
    ) -> None:
        """
        Log a table.
        
        Args:
            name: Table name
            columns: Column names
            data: Table data as list of rows
        """
        # Default implementation - can be overridden
        pass
    
    def log_histogram(
        self,
        name: str,
        values: Union[List[float], np.ndarray],
        step: Optional[int] = None,
    ) -> None:
        """
        Log a histogram.
        
        Args:
            name: Histogram name
            values: Values to plot
            step: Training step
        """
        # Default implementation - can be overridden
        pass


class DummyTracker(BaseTracker):
    """
    Dummy tracker that does nothing.
    
    Used when tracking is disabled.
    """
    
    def init(
        self,
        project: str,
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._is_initialized = True
        self._run_id = "dummy"
    
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        pass
    
    def log_params(self, params: Dict[str, Any]) -> None:
        pass
    
    def log_artifact(
        self,
        local_path: str | Path,
        artifact_name: Optional[str] = None,
    ) -> None:
        pass
    
    def log_figure(
        self,
        figure: Any,
        name: str,
    ) -> None:
        pass
    
    def finish(self) -> None:
        self._is_initialized = False


def create_tracker(config: Dict[str, Any]) -> BaseTracker:
    """
    Create a tracker based on configuration.
    
    Args:
        config: Configuration with 'enabled' and 'backend' keys
    
    Returns:
        Tracker instance
    """
    if not config.get("enabled", False):
        return DummyTracker()
    
    backend = config.get("backend", "wandb")
    
    if backend == "wandb":
        from mfm.tracking.wandb_tracker import WandBTracker
        return WandBTracker(config)
    
    elif backend == "mlflow":
        from mfm.tracking.mlflow_tracker import MLflowTracker
        return MLflowTracker(config)
    
    else:
        print(f"Warning: Unknown tracking backend '{backend}'. Using dummy tracker.")
        return DummyTracker()
