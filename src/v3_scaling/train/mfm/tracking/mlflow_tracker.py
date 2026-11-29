"""
MLflow tracker implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

from mfm.tracking.base import BaseTracker


class MLflowTracker(BaseTracker):
    """
    MLflow tracker.
    
    Provides experiment tracking with:
    - Local or remote tracking server
    - Model registry
    - Parameter and metric logging
    - Artifact storage
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self._mlflow = None
    
    def init(
        self,
        project: str,
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize MLflow run."""
        try:
            import mlflow
            self._mlflow = mlflow
        except ImportError:
            raise ImportError(
                "mlflow is required for MLflow tracking. "
                "Install with: pip install mlflow"
            )
        
        # Set tracking URI
        tracking_uri = self.config.get("mlflow_tracking_uri", "./mlruns")
        mlflow.set_tracking_uri(tracking_uri)
        
        # Set experiment
        experiment_name = self.config.get("mlflow_experiment_name", project)
        mlflow.set_experiment(experiment_name)
        
        # Start run
        run = mlflow.start_run(run_name=run_name)
        self._run_id = run.info.run_id
        
        # Log tags
        if tags:
            for i, tag in enumerate(tags):
                mlflow.set_tag(f"tag_{i}", tag)
        
        # Log config as params
        if config:
            self._log_params_recursive(config)
        
        self._is_initialized = True
        
        print(f"MLflow run started: {self._run_id}")
    
    def _log_params_recursive(
        self,
        params: Dict[str, Any],
        prefix: str = "",
    ) -> None:
        """Log nested params with dot notation."""
        for key, value in params.items():
            full_key = f"{prefix}.{key}" if prefix else key
            
            if isinstance(value, dict):
                self._log_params_recursive(value, full_key)
            else:
                # MLflow has limits on param values
                str_value = str(value)
                if len(str_value) > 250:
                    str_value = str_value[:250]
                
                try:
                    self._mlflow.log_param(full_key, str_value)
                except Exception:
                    pass  # Skip if param already exists
    
    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        """Log metrics to MLflow."""
        if not self._is_initialized:
            return
        
        self._mlflow.log_metrics(metrics, step=step)
    
    def log_params(self, params: Dict[str, Any]) -> None:
        """Log parameters to MLflow."""
        if not self._is_initialized:
            return
        
        self._log_params_recursive(params)
    
    def log_artifact(
        self,
        local_path: str | Path,
        artifact_name: Optional[str] = None,
    ) -> None:
        """Log artifact to MLflow."""
        if not self._is_initialized:
            return
        
        local_path = Path(local_path)
        
        if local_path.is_dir():
            self._mlflow.log_artifacts(str(local_path), artifact_name)
        else:
            self._mlflow.log_artifact(str(local_path), artifact_name)
    
    def log_figure(
        self,
        figure: Any,
        name: str,
    ) -> None:
        """Log figure to MLflow."""
        if not self._is_initialized:
            return
        
        self._mlflow.log_figure(figure, name)
    
    def log_model(
        self,
        model: Any,
        name: str = "model",
        framework: str = "pytorch",
    ) -> None:
        """Log model to MLflow."""
        if not self._is_initialized:
            return
        
        if framework == "pytorch":
            self._mlflow.pytorch.log_model(model, name)
        else:
            # Generic artifact logging
            import tempfile
            import torch
            
            with tempfile.TemporaryDirectory() as tmpdir:
                model_path = Path(tmpdir) / f"{name}.pt"
                torch.save(model.state_dict(), model_path)
                self._mlflow.log_artifact(str(model_path))
    
    def finish(self) -> None:
        """Finish MLflow run."""
        if self._is_initialized:
            self._mlflow.end_run()
        
        self._is_initialized = False
    
    def log_table(
        self,
        name: str,
        columns: List[str],
        data: List[List[Any]],
    ) -> None:
        """Log table as CSV artifact."""
        if not self._is_initialized:
            return
        
        import tempfile
        import csv
        
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.csv',
            delete=False
        ) as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(data)
            temp_path = f.name
        
        self._mlflow.log_artifact(temp_path, f"tables/{name}.csv")
