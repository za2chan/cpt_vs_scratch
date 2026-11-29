"""
MFM Runner - Main orchestrator for training and evaluation.
"""

from __future__ import annotations

from copy import deepcopy
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from mfm.config import MFMConfig
from mfm.data.preprocessing import load_manufacturing_data, load_target_data, load_noboom_data, load_tep_data, load_sk_chemical_data
from mfm.data.dataloader import (
    create_dataloaders,
    create_noboom_dataloaders,
    create_tep_classification_dataloaders,
    create_sk_classification_dataloaders,
)
from mfm.models import create_backend, BaseBackend
from mfm.tasks.base import BaseTask
from mfm.tasks.forecasting import ForecastingTask
from mfm.tasks.anomaly_detection import AnomalyDetectionTask
from mfm.tasks.classification import ClassificationTask
from mfm.tracking.base import create_tracker, BaseTracker
from mfm.distributed.utils import setup_distributed, is_main_process, get_rank


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class MFMRunner:
    """
    Main runner class for MFM experiments.

    Orchestrates the full pipeline:
    1. Data loading and preprocessing
    2. Model initialization
    3. Continual pretraining (optional)
    4. Fine-tuning (optional)
    5. Evaluation
    6. Result saving and tracking

    Args:
        config: MFM configuration
    """

    def __init__(self, config: MFMConfig):
        self.config = config
        self.backend: Optional[BaseBackend] = None
        self.task: Optional[BaseTask] = None
        self.tracker: Optional[BaseTracker] = None
        self.dataloaders: Dict[str, Any] = {}
        self.results: Dict[str, Any] = {}

        # Setup
        set_seed(config.training.seed)
        self._setup_output_dir()
        self._setup_distributed()
        self._setup_tracking()

    # Backward-compat property
    @property
    def model(self) -> Optional[BaseBackend]:
        return self.backend

    def _setup_output_dir(self) -> None:
        """Create output directory structure."""
        output_dir = Path(self.config.output.output_dir)
        base_exp_name = self.config.output.experiment_name
        timestamp = datetime.now().strftime("%d-%H-%M")
        exp_name = f"{base_exp_name}_{timestamp}"
        self.config.output.experiment_name = exp_name

        self.output_path = output_dir / exp_name
        self.output_path.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        (self.output_path / "models").mkdir(exist_ok=True)
        (self.output_path / "predictions").mkdir(exist_ok=True)
        (self.output_path / "plots").mkdir(exist_ok=True)
        (self.output_path / "metrics").mkdir(exist_ok=True)

    def _setup_distributed(self) -> None:
        """Setup distributed training if enabled."""
        if self.config.distributed.enabled:
            setup_distributed(self.config.distributed.backend)

    def _setup_tracking(self) -> None:
        """Setup experiment tracking."""
        if self.config.tracking.enabled:
            tracker_config = {
                "enabled": True,
                "backend": self.config.tracking.backend,
                "wandb_project": self.config.tracking.wandb_project,
                "wandb_entity": self.config.tracking.wandb_entity,
                "mlflow_tracking_uri": self.config.tracking.mlflow_tracking_uri,
            }
            self.tracker = create_tracker(tracker_config)

            # Initialize tracker
            run_name = self.config.tracking.wandb_run_name or self.config.output.experiment_name
            self.tracker.init(
                project=self.config.tracking.wandb_project,
                run_name=run_name,
                tags=[self.config.model.model_type, self.config.continual_learning.strategy],
                config=self.config.to_dict(),
            )

    def load_data(self) -> None:
        """Load and prepare datasets."""
        if is_main_process():
            print("\n" + "=" * 60)
            print("Loading Data")
            print("=" * 60)

        task_type = self.config.data.task_type

        if task_type == "anomaly_detection":
            noboom_data = load_noboom_data(
                self.config.data.data_dir,
                self.config.data.dataset,
                binary_labels=self.config.data.noboom_binary_labels,
                train_anomalies=self.config.data.noboom_train_anomalies,
                include_misc_faults=self.config.data.noboom_include_misc_faults,
                include_controller_faults=self.config.data.noboom_include_controller_faults,
                anomaly_label_column=self.config.data.anomaly_label_column,
                max_train_runs=self.config.data.noboom_max_train_runs,
                max_test_runs=self.config.data.noboom_max_test_runs,
            )
            self.dataloaders = create_noboom_dataloaders(noboom_data, self.config)
        elif task_type == "classification":
            cls_dataset = self.config.data.classification_dataset
            if cls_dataset == "sk_chemical":
                sk_data = load_sk_chemical_data(
                    self.config.data.data_dir,
                    train_ratio=self.config.data.sk_chemical_train_ratio,
                    val_ratio=self.config.data.sk_chemical_val_ratio,
                    test_ratio=self.config.data.sk_chemical_test_ratio,
                    exclude_labels=self.config.data.sk_chemical_exclude_labels,
                )
                self.dataloaders = create_sk_classification_dataloaders(sk_data, self.config)
            else:
                tep_data = load_tep_data(
                    self.config.data.data_dir,
                    include_faultfree_train=self.config.data.tep_include_faultfree_train,
                    include_faultfree_test=self.config.data.tep_include_faultfree_test,
                    include_fault_ids=self.config.data.tep_include_fault_ids,
                    max_train_runs_per_fault=self.config.data.tep_max_train_runs_per_fault,
                    max_test_runs_per_fault=self.config.data.tep_max_test_runs_per_fault,
                )
                self.dataloaders = create_tep_classification_dataloaders(tep_data, self.config)
            # Auto-set classification dimensions from data
            train_ds = self.dataloaders["_train_dataset"]
            self.config.model.classification_n_channels = int(train_ds.num_channels)
            self.config.model.classification_num_classes = int(self.dataloaders["_num_classes"])
        else:
            # Default: forecasting
            df, target_idx = load_target_data(
                self.config.data.data_dir,
                self.config.data.dataset,
                self.config.data.target,
                cutoff_date=self.config.data.cutoff_date,
            )
            if self.config.data.target_only:
                keep = ["TimeStamp", self.config.data.target]
                if "outlier" in df.columns:
                    keep.append("outlier")
                df = df[keep]
                if is_main_process():
                    print(f"target_only=True: univariate input ({self.config.data.target})")
            self.dataloaders = create_dataloaders(df, self.config)

        if is_main_process():
            train_size = len(self.dataloaders['train'].dataset)
            val_size = len(self.dataloaders['val'].dataset)
            test_size = len(self.dataloaders['test'].dataset)
            print(f"Train: {train_size}, Val: {val_size}, Test: {test_size}")

    def load_pretrain_data(self) -> List[np.ndarray]:
        """Load pretraining datasets."""
        if is_main_process():
            print("\nLoading pretraining datasets...")

        return load_manufacturing_data(
            self.config.data.data_dir,
            self.config.data.pretrain_files,
        )

    def init_model(self) -> None:
        """Initialize the model."""
        if is_main_process():
            print("\n" + "=" * 60)
            print(f"Initializing Model: {self.config.model.model_type}")
            print("=" * 60)

        task_type = self.config.data.task_type
        self.backend = create_backend(self.config.model.model_type, self.config, task=task_type)

        if task_type == "anomaly_detection":
            self.task = AnomalyDetectionTask(self.backend, self.config)
        elif task_type == "classification":
            self.task = ClassificationTask(self.backend, self.config)
        else:
            self.task = ForecastingTask(self.backend, self.config)

        # For MOMENT with CL: skip load_pretrained() here —
        # continual_pretrain() loads the model for reconstruction internally.
        if not (self.config.model.model_type == "moment"
                and self.config.training.continual_pretrain):
            self.backend.load_pretrained()

    def continual_pretrain(self) -> Dict[str, float]:
        """Run continual pretraining."""
        if is_main_process():
            print("\n" + "=" * 60)
            print("Continual Pretraining")
            print("=" * 60)

        # Load pretrain data
        pretrain_data = self.load_pretrain_data()

        # Run pretraining
        metrics = self.task.continual_pretrain(
            pretrain_data,
            strategy=self.config.continual_learning.strategy,
        )

        # Log metrics
        if self.tracker is not None:
            self.tracker.log_metrics({"pretrain_loss": metrics.get("average_loss", 0)})

        return metrics

    def fine_tune(self) -> Dict[str, float]:
        """Run fine-tuning."""
        if is_main_process():
            print("\n" + "=" * 60)
            print("Fine-tuning")
            print("=" * 60)

        metrics = self.backend.fine_tune(
            self.dataloaders['train'],
            self.dataloaders['val'],
        )

        # Log metrics
        if self.tracker is not None:
            self.tracker.log_metrics(metrics)

        return metrics

    def evaluate(self) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        """Run evaluation."""
        if is_main_process():
            print("\n" + "=" * 60)
            print("Evaluation")
            print("=" * 60)

        predictions, ground_truth = self.backend.predict(self.dataloaders['test'])
        metrics = self.task.evaluate(predictions, ground_truth)

        task_type = self.config.data.task_type

        if is_main_process():
            if task_type == "anomaly_detection":
                thr = metrics.get('threshold', float('nan'))
                q = self.config.data.anomaly_threshold_quantile
                print(f"Adjusted F1 (threshold={q}): {metrics.get('adjusted_f1', float('nan')):.4f}")
                print(f"Adjusted Precision: {metrics.get('adjusted_precision', float('nan')):.4f}")
                print(f"Adjusted Recall: {metrics.get('adjusted_recall', float('nan')):.4f}")
                print(f"F1 (raw): {metrics.get('f1', float('nan')):.4f}")
                if self.config.data.report_vus_roc and "vus_roc" in metrics:
                    print(f"VUS-ROC: {metrics.get('vus_roc', float('nan')):.4f}")
                if "best_adjusted_f1" in metrics:
                    print(f"Best Adjusted F1 (threshold={metrics.get('best_threshold_quantile', float('nan')):.4f}): {metrics['best_adjusted_f1']:.4f}")
            elif task_type == "classification":
                print(f"Accuracy: {metrics.get('accuracy', float('nan')):.4f}")
                print(f"Macro-F1: {metrics.get('macro_f1', float('nan')):.4f}")
                print(f"Weighted-F1: {metrics.get('weighted_f1', float('nan')):.4f}")
            else:
                print(f"MSE: {metrics['mse']:.4f}")
                print(f"RMSE: {metrics['rmse']:.4f}")
                print(f"MAE: {metrics['mae']:.4f}")

        # Log metrics
        if self.tracker is not None:
            if task_type == "anomaly_detection":
                log_payload = {
                    "test_adjusted_f1": metrics.get("adjusted_f1"),
                    "test_adjusted_precision": metrics.get("adjusted_precision"),
                    "test_adjusted_recall": metrics.get("adjusted_recall"),
                    "test_f1": metrics.get("f1"),
                    "test_best_adjusted_f1": metrics.get("best_adjusted_f1"),
                }
                if self.config.data.report_vus_roc and "vus_roc" in metrics:
                    log_payload["test_vus_roc"] = metrics.get("vus_roc")
                self.tracker.log_metrics(log_payload)
            elif task_type == "classification":
                self.tracker.log_metrics({
                    "test_accuracy": metrics.get("accuracy"),
                    "test_macro_f1": metrics.get("macro_f1"),
                    "test_weighted_f1": metrics.get("weighted_f1"),
                })
            else:
                self.tracker.log_metrics({
                    "test_mse": metrics['mse'],
                    "test_rmse": metrics['rmse'],
                    "test_mae": metrics['mae'],
                })

        return metrics, predictions, ground_truth

    def save_results(
        self,
        metrics: Dict[str, float],
        predictions: np.ndarray,
        ground_truth: np.ndarray,
    ) -> None:
        """Save results to files."""
        if not is_main_process():
            return

        print("\nSaving results...")

        # Save metrics
        metrics_path = self.output_path / "metrics" / "results.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        # Save predictions
        if self.config.output.save_predictions:
            np.save(self.output_path / "predictions" / "predictions.npy", predictions)
            np.save(self.output_path / "predictions" / "ground_truth.npy", ground_truth)

        # Save config
        self.config.save(self.output_path / "config.json")

        # Log artifacts
        if self.tracker is not None:
            self.tracker.log_artifact(self.output_path / "metrics")

        print(f"Results saved to: {self.output_path}")

    def save_checkpoint(self, name: str = "model") -> None:
        """Save model checkpoint."""
        if not is_main_process():
            return

        checkpoint_path = self.output_path / "models" / f"{name}.pt"
        self.backend.save(str(checkpoint_path))
        print(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, path: str, strict: bool = True) -> None:
        """Load model checkpoint."""
        if self.backend is None:
            self.init_model()

        self.backend.load(path, strict=strict)
        print(f"Checkpoint loaded: {path}")

    def run(self, checkpoint_path: Optional[str] = None) -> Dict[str, float]:
        """
        Run the full experiment pipeline.

        Args:
            checkpoint_path: Optional path to a pre-trained checkpoint.
                If provided, loads weights (with strict=False for cross-task
                transfer) and skips continual pretraining.

        Returns:
            Dictionary of evaluation metrics
        """
        try:
            if (
                self.config.data.task_type == "anomaly_detection"
                and (
                    self.config.data.noboom_run_all_datasets
                    or bool(self.config.data.noboom_dataset_list)
                )
            ):
                return self._run_noboom_all_datasets(checkpoint_path=checkpoint_path)  # type: ignore[return-value]

            # Load data
            self.load_data()

            # Initialize model
            self.init_model()

            # Load checkpoint (replaces continual pretraining step)
            if checkpoint_path:
                self.load_checkpoint(checkpoint_path, strict=False)
            elif self.config.training.continual_pretrain:
                pretrain_metrics = self.continual_pretrain()
                self.results['pretrain'] = pretrain_metrics

            # Save post-CL checkpoint (before fine-tuning)
            if checkpoint_path or self.config.training.continual_pretrain:
                self.save_checkpoint("model_after_cl")

            # Fine-tuning (skip if zero-shot: ft_train_fraction <= 0 or empty train loader)
            ft_fraction = getattr(self.config.data, 'ft_train_fraction', 1.0)
            if self.config.training.fine_tune and ft_fraction > 0:
                ft_metrics = self.fine_tune()
                self.results['fine_tune'] = ft_metrics
            elif ft_fraction <= 0:
                print("Zero-shot mode (ft_train_fraction=0): skipping fine-tuning")

            # Evaluation
            metrics, predictions, ground_truth = self.evaluate()
            self.results['test'] = metrics

            # Save results
            self.save_results(metrics, predictions, ground_truth)

            # Save checkpoint
            self.save_checkpoint("model_after_ft")

            return metrics

        finally:
            # Cleanup tracking
            if self.tracker is not None:
                self.tracker.finish()

    def _run_noboom_all_datasets(
        self,
        checkpoint_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run NoBOOM anomaly detection sequentially over configured dataset list."""
        dataset_list = list(self.config.data.noboom_dataset_list or [])
        if not dataset_list:
            raise ValueError("NoBOOM multi-run requested but noboom_dataset_list is empty.")

        if is_main_process():
            print("\n" + "=" * 60)
            print(f"NoBOOM Multi-Dataset Run ({len(dataset_list)} datasets)")
            print("=" * 60)

        base_exp_name = self.config.output.experiment_name
        rows: List[Dict[str, Any]] = []

        for dataset_name in dataset_list:
            run_cfg = deepcopy(self.config)
            run_cfg.data.dataset = dataset_name
            run_cfg.data.noboom_run_all_datasets = False  # prevent recursion
            run_cfg.data.noboom_dataset_list = []  # force single-dataset execution in sub-runner
            run_cfg.output.experiment_name = f"{base_exp_name}_{dataset_name}"
            run_cfg.tracking.wandb_run_name = None

            if is_main_process():
                print("\n" + "-" * 60)
                print(f"Dataset: {dataset_name}")
                print("-" * 60)

            try:
                sub_runner = MFMRunner(run_cfg)
                sub_metrics = sub_runner.run(checkpoint_path=checkpoint_path)
                row = {
                        "dataset": dataset_name,
                        "status": "ok",
                        "adjusted_f1": sub_metrics.get("adjusted_f1"),
                        "adjusted_precision": sub_metrics.get("adjusted_precision"),
                        "adjusted_recall": sub_metrics.get("adjusted_recall"),
                        "f1": sub_metrics.get("f1"),
                        "precision": sub_metrics.get("precision"),
                        "recall": sub_metrics.get("recall"),
                        "accuracy": sub_metrics.get("accuracy"),
                        "threshold": sub_metrics.get("threshold"),
                        "result_dir": str(sub_runner.output_path),
                    }
                if self.config.data.report_vus_roc and "vus_roc" in sub_metrics:
                    row["vus_roc"] = sub_metrics.get("vus_roc")
                if self.config.data.report_best_f1:
                    row["best_adjusted_f1"] = sub_metrics.get("best_adjusted_f1")
                    row["best_threshold"] = sub_metrics.get("best_threshold")
                rows.append(row)
            except Exception as exc:
                fail_row = {
                        "dataset": dataset_name,
                        "status": f"failed: {type(exc).__name__}",
                        "error": str(exc),
                        "adjusted_f1": None,
                        "adjusted_precision": None,
                        "adjusted_recall": None,
                        "f1": None,
                        "precision": None,
                        "recall": None,
                        "accuracy": None,
                        "threshold": None,
                        "result_dir": None,
                    }
                if self.config.data.report_vus_roc:
                    fail_row["vus_roc"] = None
                if self.config.data.report_best_f1:
                    fail_row["best_adjusted_f1"] = None
                    fail_row["best_threshold"] = None
                rows.append(fail_row)
                if is_main_process():
                    print(f"[FAILED] {dataset_name}: {exc}")

        summary = {
            "mode": "noboom_multi_dataset",
            "num_datasets": len(dataset_list),
            "results": rows,
        }

        if is_main_process():
            summary_df = pd.DataFrame(rows)
            if not summary_df.empty:
                fmt_cols = []
                if self.config.data.report_best_f1:
                    fmt_cols += ["best_adjusted_f1", "best_threshold", "best_threshold_quantile"]
                fmt_cols += ["adjusted_f1", "adjusted_precision", "adjusted_recall", "f1", "precision", "recall", "accuracy", "threshold"]
                if self.config.data.report_vus_roc:
                    fmt_cols.append("vus_roc")
                # Reorder columns: dataset, status, fmt_cols first, then the rest                                                                                                                                                                                                                                                                                                                                          
                ordered = ["dataset", "status"] + [c for c in fmt_cols if c in summary_df.columns]                                                                                                                                                                                                                                                                                                                  
                ordered += [c for c in summary_df.columns if c not in ordered]                                                                                                                                                                                                                                                                                                                                      
                summary_df = summary_df[ordered]

                # Append average row over successful runs (numeric metric columns only).
                ok_df = summary_df[summary_df["status"] == "ok"].copy()
                if not ok_df.empty:
                    avg_row: Dict[str, Any] = {
                        "dataset": f"AVG({len(ok_df)})",
                        "status": "ok_avg",
                    }
                    avg_cols = [c for c in fmt_cols if c in ok_df.columns]
                    for col in avg_cols:
                        avg_row[col] = pd.to_numeric(ok_df[col], errors="coerce").mean()
                    for col in summary_df.columns:
                        if col not in avg_row:
                            avg_row[col] = None
                    summary_df = pd.concat([summary_df, pd.DataFrame([avg_row])], ignore_index=True)

                print("\nSummary Table:")
                print(summary_df.to_string(index=False))

            metrics_path = self.output_path / "metrics" / "noboom_all_results.json"
            with open(metrics_path, "w") as f:
                json.dump(summary, f, indent=2)
            summary_df.to_csv(self.output_path / "metrics" / "noboom_all_results.csv", index=False)
            print(f"\nSaved summary: {metrics_path}")

        return summary

    def run_naive_baseline(self) -> Dict[str, Dict[str, float]]:
        """
        Run naive baselines for comparison.

        Returns:
            Dictionary with 'mean' and 'last' baseline metrics
        """
        if is_main_process():
            print("\n" + "=" * 60)
            print("Naive Baselines")
            print("=" * 60)

        test_dataset = self.dataloaders['test'].dataset

        # Get context and target data
        all_mean_preds = []
        all_last_preds = []
        all_trues = []

        for i in range(len(test_dataset)):
            # Dataset always returns (seq_x, seq_y, seq_x_mark, seq_y_mark)
            seq_x, seq_y, _, _ = test_dataset[i]
            target_idx = test_dataset.get_target_index()

            # Context values
            context = seq_x[:, target_idx]
            # True future values
            true_future = seq_y[:, target_idx]

            # Mean prediction
            mean_pred = np.full_like(true_future, context.mean())
            # Last value prediction
            last_pred = np.full_like(true_future, context[-1])

            all_mean_preds.append(mean_pred)
            all_last_preds.append(last_pred)
            all_trues.append(true_future)

        mean_preds = np.array(all_mean_preds)
        last_preds = np.array(all_last_preds)
        trues = np.array(all_trues)

        # Inverse transform
        if hasattr(test_dataset, 'y_scaler'):
            scaler = test_dataset.y_scaler
            mean_preds = scaler.inverse_transform(mean_preds.reshape(-1, 1)).reshape(mean_preds.shape)
            last_preds = scaler.inverse_transform(last_preds.reshape(-1, 1)).reshape(last_preds.shape)
            trues = scaler.inverse_transform(trues.reshape(-1, 1)).reshape(trues.shape)

        # Compute metrics (per-sample, then average)
        mean_error = mean_preds - trues
        mean_sample_mse = np.mean(mean_error ** 2, axis=-1)
        mean_metrics = {
            'mse': float(np.mean(mean_sample_mse)),
            'rmse': float(np.mean(np.sqrt(mean_sample_mse))),
            'mae': float(np.mean(np.mean(np.abs(mean_error), axis=-1))),
        }

        last_error = last_preds - trues
        last_sample_mse = np.mean(last_error ** 2, axis=-1)
        last_metrics = {
            'mse': float(np.mean(last_sample_mse)),
            'rmse': float(np.mean(np.sqrt(last_sample_mse))),
            'mae': float(np.mean(np.mean(np.abs(last_error), axis=-1))),
        }

        if is_main_process():
            print("\nMean Baseline:")
            print(f"  MSE: {mean_metrics['mse']:.4f}, RMSE: {mean_metrics['rmse']:.4f}, MAE: {mean_metrics['mae']:.4f}")
            print("\nLast Value Baseline:")
            print(f"  MSE: {last_metrics['mse']:.4f}, RMSE: {last_metrics['rmse']:.4f}, MAE: {last_metrics['mae']:.4f}")

        return {'mean': mean_metrics, 'last': last_metrics}


class ExperimentManager:
    """
    Manager for running multiple experiments.

    Useful for ablation studies and hyperparameter search.
    """

    def __init__(self, base_config: MFMConfig):
        self.base_config = base_config
        self.experiments: List[Dict[str, Any]] = []
        self.results: List[Dict[str, Any]] = []

    def add_experiment(
        self,
        name: str,
        config_updates: Dict[str, Any],
    ) -> None:
        """Add an experiment configuration."""
        self.experiments.append({
            "name": name,
            "updates": config_updates,
        })

    def run_all(self) -> pd.DataFrame:
        """Run all experiments and return results as DataFrame."""
        for exp in self.experiments:
            print(f"\n{'='*60}")
            print(f"Running Experiment: {exp['name']}")
            print('='*60)

            # Create config with updates
            config = MFMConfig.from_dict(self.base_config.to_dict())

            # Apply updates (simplified - would need proper nested update)
            for key, value in exp['updates'].items():
                parts = key.split('.')
                obj = config
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                setattr(obj, parts[-1], value)

            # Run experiment
            runner = MFMRunner(config)
            metrics = runner.run()

            self.results.append({
                "experiment": exp['name'],
                **metrics,
            })

        return pd.DataFrame(self.results)
