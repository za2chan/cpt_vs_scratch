"""
Optional: Hyperparameter tuning module for MFM.

This module is NOT required by the core pipeline (runner, models, tasks, strategies).
It provides Optuna-based hyperparameter optimization as a standalone utility.
Requires: pip install optuna
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Callable

import numpy as np

try:
    import optuna
    from optuna.trial import Trial
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    Trial = Any

from mfm.config import MFMConfig
from mfm.runner import MFMRunner, set_seed


# Default hyperparameter search spaces
DEFAULT_SEARCH_SPACE = {
    "training.ft_learning_rate": {
        "type": "loguniform",
        "low": 1e-6,
        "high": 1e-3,
    },
    "training.batch_size": {
        "type": "categorical",
        "choices": [4, 8, 16, 32],
    },
    "training.ft_epochs": {
        "type": "int",
        "low": 1,
        "high": 10,
    },
    "data.seq_len": {
        "type": "categorical",
        "choices": [256, 512, 1024],
    },
}


class HyperparameterTuner:
    """
    Hyperparameter tuner using Optuna.

    Args:
        base_config: Base MFMConfig to modify
        search_space: Dictionary defining hyperparameter search space
        metric: Metric to optimize ('mse', 'rmse', 'mae')
        direction: 'minimize' or 'maximize'
        n_trials: Number of trials to run
        seed: Random seed for reproducibility

    Example:
        >>> config = MFMConfig()
        >>> tuner = HyperparameterTuner(config, n_trials=20)
        >>> best_params, best_score = tuner.run()
        >>> print(f"Best MSE: {best_score:.4f}")
        >>> print(f"Best params: {best_params}")
    """

    def __init__(
        self,
        base_config: MFMConfig,
        search_space: Optional[Dict[str, Dict]] = None,
        metric: str = "mse",
        direction: str = "minimize",
        n_trials: int = 20,
        seed: int = 42,
        verbose: bool = True,
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError(
                "Optuna is required for hyperparameter tuning. "
                "Install it with: pip install optuna"
            )

        self.base_config = base_config
        self.search_space = search_space or DEFAULT_SEARCH_SPACE
        self.metric = metric
        self.direction = direction
        self.n_trials = n_trials
        self.seed = seed
        self.verbose = verbose

        self.study: Optional[optuna.Study] = None
        self.best_config: Optional[MFMConfig] = None

    def _sample_params(self, trial: Trial) -> Dict[str, Any]:
        """Sample hyperparameters from search space."""
        params = {}

        for param_name, param_config in self.search_space.items():
            param_type = param_config["type"]

            if param_type == "loguniform":
                value = trial.suggest_float(
                    param_name,
                    param_config["low"],
                    param_config["high"],
                    log=True,
                )
            elif param_type == "uniform":
                value = trial.suggest_float(
                    param_name,
                    param_config["low"],
                    param_config["high"],
                )
            elif param_type == "int":
                value = trial.suggest_int(
                    param_name,
                    param_config["low"],
                    param_config["high"],
                )
            elif param_type == "categorical":
                value = trial.suggest_categorical(
                    param_name,
                    param_config["choices"],
                )
            else:
                raise ValueError(f"Unknown param type: {param_type}")

            params[param_name] = value

        return params

    def _apply_params(self, config: MFMConfig, params: Dict[str, Any]) -> MFMConfig:
        """Apply sampled parameters to config."""
        config_dict = config.to_dict()

        for param_name, value in params.items():
            # Parse nested parameter name (e.g., "training.ft_learning_rate")
            parts = param_name.split(".")
            obj = config_dict
            for part in parts[:-1]:
                obj = obj[part]
            obj[parts[-1]] = value

        return MFMConfig.from_dict(config_dict)

    def _objective(self, trial: Trial) -> float:
        """Optuna objective function."""
        # Sample hyperparameters
        params = self._sample_params(trial)

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Trial {trial.number + 1}/{self.n_trials}")
            print(f"{'='*60}")
            for k, v in params.items():
                print(f"  {k}: {v}")

        # Create config with sampled params
        config = self._apply_params(self.base_config, params)

        # Ensure fine-tuning is enabled
        config.training.fine_tune = True

        # Update experiment name for this trial
        config.output.experiment_name = f"hpo_trial_{trial.number}"

        try:
            # Set seed for reproducibility
            set_seed(self.seed + trial.number)

            # Run training and evaluation
            runner = MFMRunner(config)
            runner.load_data()
            runner.init_model()
            runner.fine_tune()
            metrics, _, _ = runner.evaluate()

            score = metrics[self.metric]

            if self.verbose:
                print(f"\nResult: {self.metric}={score:.4f}")

            return score

        except Exception as e:
            print(f"Trial failed with error: {e}")
            # Return worst possible value
            return float("inf") if self.direction == "minimize" else float("-inf")

    def run(self) -> tuple[Dict[str, Any], float]:
        """
        Run hyperparameter optimization.

        Returns:
            Tuple of (best_params, best_score)
        """
        # Create Optuna study
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        self.study = optuna.create_study(
            direction=self.direction,
            sampler=sampler,
        )

        # Suppress Optuna logs if not verbose
        if not self.verbose:
            optuna.logging.set_verbosity(optuna.logging.WARNING)

        print(f"\nStarting Hyperparameter Optimization")
        print(f"  Trials: {self.n_trials}")
        print(f"  Metric: {self.metric} ({self.direction})")
        print(f"  Search space: {list(self.search_space.keys())}")

        # Run optimization
        self.study.optimize(
            self._objective,
            n_trials=self.n_trials,
            show_progress_bar=self.verbose,
        )

        # Get best results
        best_params = self.study.best_params
        best_score = self.study.best_value

        # Create best config
        self.best_config = self._apply_params(self.base_config, best_params)

        print(f"\n{'='*60}")
        print("Optimization Complete!")
        print(f"{'='*60}")
        print(f"Best {self.metric}: {best_score:.4f}")
        print("Best hyperparameters:")
        for k, v in best_params.items():
            print(f"  {k}: {v}")

        return best_params, best_score

    def get_best_config(self) -> MFMConfig:
        """Get the best configuration found."""
        if self.best_config is None:
            raise ValueError("No optimization has been run yet. Call run() first.")
        return self.best_config

    def get_results_dataframe(self):
        """Get optimization results as a pandas DataFrame."""
        if self.study is None:
            raise ValueError("No optimization has been run yet. Call run() first.")
        return self.study.trials_dataframe()


def quick_tune(
    base_config: MFMConfig,
    n_trials: int = 10,
    metric: str = "mse",
    search_space: Optional[Dict[str, Dict]] = None,
) -> tuple[MFMConfig, Dict[str, Any], float]:
    """
    Quick hyperparameter tuning with sensible defaults.

    Args:
        base_config: Base configuration
        n_trials: Number of trials (default: 10)
        metric: Metric to optimize (default: 'mse')
        search_space: Custom search space (optional)

    Returns:
        Tuple of (best_config, best_params, best_score)

    Example:
        >>> config = MFMConfig()
        >>> best_config, best_params, best_score = quick_tune(config, n_trials=5)
        >>> # Use best_config for final training
    """
    tuner = HyperparameterTuner(
        base_config=base_config,
        search_space=search_space,
        metric=metric,
        n_trials=n_trials,
    )

    best_params, best_score = tuner.run()
    best_config = tuner.get_best_config()

    return best_config, best_params, best_score
