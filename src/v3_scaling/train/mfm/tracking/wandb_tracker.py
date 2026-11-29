"""
Weights & Biases tracker implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from mfm.tracking.base import BaseTracker


class WandBTracker(BaseTracker):
    """
    Weights & Biases (WandB) tracker.
    
    Provides rich experiment tracking with:
    - Real-time metric visualization
    - Artifact versioning
    - Hyperparameter search integration
    - Team collaboration features
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self._wandb = None
        self._run = None
    
    def init(
        self,
        project: str,
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize WandB run."""
        try:
            import wandb
            self._wandb = wandb
        except ImportError:
            raise ImportError(
                "wandb is required for WandB tracking. "
                "Install with: pip install wandb"
            )
        
        # Get entity from config
        entity = self.config.get("wandb_entity")
        
        # Merge configs
        run_config = {}
        if self.config:
            run_config.update(self.config)
        if config:
            run_config.update(config)
        
        # Initialize run
        self._run = wandb.init(
            project=project,
            name=run_name,
            entity=entity,
            tags=tags or [],
            config=run_config,
            reinit=True,
        )
        
        self._run_id = self._run.id
        self._is_initialized = True
        
        print(f"WandB run initialized: {self._run.url}")
    
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        """Log metrics to WandB."""
        if not self._is_initialized:
            return
        
        if step is not None:
            self._wandb.log(metrics, step=step)
        else:
            self._wandb.log(metrics)
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters to WandB config."""
        if not self._is_initialized:
            return
        
        self._wandb.config.update(params)
    
    def log_artifact(
        self,
        local_path: str | Path,
        artifact_name: Optional[str] = None,
    ) -> None:
        """Log artifact to WandB."""
        if not self._is_initialized:
            return
        
        local_path = Path(local_path)
        
        if artifact_name is None:
            artifact_name = local_path.name
        
        # Create artifact
        artifact = self._wandb.Artifact(
            name=artifact_name,
            type="model" if local_path.suffix in ['.pt', '.pth', '.ckpt'] else "file"
        )
        
        if local_path.is_dir():
            artifact.add_dir(str(local_path))
        else:
            artifact.add_file(str(local_path))
        
        self._run.log_artifact(artifact)
    
    def log_figure(
        self,
        figure: Any,
        name: str,
    ) -> None:
        """Log figure to WandB."""
        if not self._is_initialized:
            return
        
        self._wandb.log({name: self._wandb.Image(figure)})
    
    def log_table(
        self,
        name: str,
        columns: List[str],
        data: List[List[Any]],
    ) -> None:
        """Log table to WandB."""
        if not self._is_initialized:
            return
        
        table = self._wandb.Table(columns=columns, data=data)
        self._wandb.log({name: table})
    
    def log_histogram(
        self,
        name: str,
        values: Union[List[float], np.ndarray],
        step: Optional[int] = None,
    ) -> None:
        """Log histogram to WandB."""
        if not self._is_initialized:
            return
        
        histogram = self._wandb.Histogram(values)
        log_dict = {name: histogram}
        
        if step is not None:
            self._wandb.log(log_dict, step=step)
        else:
            self._wandb.log(log_dict)
    
    def log_model(
        self,
        model: Any,
        name: str = "model",
    ) -> None:
        """Log model to WandB."""
        if not self._is_initialized:
            return
        
        self._wandb.log_artifact(model, name=name, type="model")
    
    def finish(self) -> None:
        """Finish WandB run."""
        if self._run is not None:
            self._run.finish()
            self._run = None
        
        self._is_initialized = False
    
    def alert(
        self,
        title: str,
        text: str,
        level: str = "INFO",
    ) -> None:
        """Send an alert."""
        if not self._is_initialized:
            return
        
        level_map = {
            "INFO": self._wandb.AlertLevel.INFO,
            "WARN": self._wandb.AlertLevel.WARN,
            "ERROR": self._wandb.AlertLevel.ERROR,
        }
        
        self._wandb.alert(
            title=title,
            text=text,
            level=level_map.get(level.upper(), self._wandb.AlertLevel.INFO),
        )
