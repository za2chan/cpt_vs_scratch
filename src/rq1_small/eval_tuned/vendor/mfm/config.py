"""
Unified configuration management for MFM package.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional


@dataclass
class DataConfig:
    """Data configuration."""
    # Task routing: forecasting vs anomaly detection vs classification
    task_type: Literal["forecasting", "anomaly_detection", "classification"] = "forecasting"
    data_dir: str = "./data"
    dataset: str = "SAMYANG_dataset"
    target: str = "SATURATOR_ML_SUPPLY_F_PV.Value"
    minute_interval: float = 15
    # Univariate forecasting: keep only [TimeStamp, target(, outlier)] from the
    # loaded CSV so no covariate channels enter the model (benchmark 정본).
    target_only: bool = False

    # Date filtering (set to None to disable)
    # For SAMYANG, use "2021-04-30"; for other datasets, use None or appropriate date
    cutoff_date: Optional[str] = None

    # Pretrain datasets for continual learning
    pretrain_files: List[str] = field(default_factory=lambda: [
        "ai4i2020.csv", "IoT.csv", "Steel_industry.csv"
    ])

    # Data split ratios
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    # Fine-tuning data fraction (1.0 = use all training data)
    # Used for ablation studies: e.g., 0.01, 0.1, 0.2, 0.5, 1.0
    ft_train_fraction: float = 1.0

    # Sequence parameters
    seq_len: int = 512
    label_len: int = 0
    pred_len: int = 6

    # NoBOOM anomaly-detection configuration
    noboom_dataset: Optional[str] = None
    anomaly_label_column: Optional[str] = None
    noboom_binary_labels: bool = True
    noboom_include_misc_faults: bool = False
    noboom_include_controller_faults: bool = False
    noboom_train_anomalies: bool = False
    anomaly_threshold_quantile: float = 0.99
    report_best_f1: bool = False
    report_vus_roc: bool = False
    anomaly_criterion: Literal["mse", "mae"] = "mse"
    noboom_max_train_runs: Optional[int] = None
    noboom_max_test_runs: Optional[int] = None
    noboom_window_stride: int = 1
    noboom_run_all_datasets: bool = False
    noboom_dataset_list: List[str] = field(default_factory=lambda: [
        "batch_dist_ternary_1_butanol_2_propanol_water",
        "batch_dist_ternary_acetone_1_butanol_methanol",
        "cont_binary_component_n_butanol",
        "cont_reactive_ome",
        "cont_single_component_water",
        "industry_process",
    ])

    # Classification dataset selector: "tep" or "sk_chemical"
    classification_dataset: Literal["tep", "sk_chemical"] = "tep"

    # TEP classification options
    tep_include_faultfree_train: bool = True
    tep_include_faultfree_test: bool = True
    tep_include_fault_ids: Optional[List[int]] = None
    tep_max_train_runs_per_fault: Optional[int] = None
    tep_max_test_runs_per_fault: Optional[int] = None
    tep_window_stride: int = 50

    # SK Chemical classification options
    sk_chemical_window_stride: int = 1
    sk_chemical_train_ratio: float = 0.6
    sk_chemical_val_ratio: float = 0.2
    sk_chemical_test_ratio: float = 0.2
    sk_chemical_exclude_labels: List[int] = field(default_factory=lambda: [3, 6])


@dataclass
class ModelConfig:
    """Model configuration."""
    model_type: Literal["moment"] = "moment"

    # Covariate selection (optional, forecasting)
    use_covariates: bool = False
    cov_corr_threshold: float = 0.5
    
    # MOMENT specific
    moment_model_name: str = "AutonLab/MOMENT-1-small"
    head_dropout: float = 0.1
    head_type: Literal["linear", "mlp"] = "linear"
    head_hidden_dim: int = 1024
    freeze_encoder: bool = True
    freeze_embedder: bool = True
    freeze_head: bool = False

    # MOMENT classification (set automatically from dataset if None)
    classification_n_channels: Optional[int] = None
    classification_num_classes: Optional[int] = None

    # ICM (Infini-Channel Mixer) — cross-channel dependency via compressive memory
    use_icm: bool = False                    # Enable/disable ICM
    icm_n_heads: Optional[int] = None        # ICM attention heads (None = same as T5)
    icm_n_layers: int = 1                    # Number of stacked ICM layers
    icm_init_beta: float = 0.0              # Initial gating parameter (0 → sigmoid=0.5)
    icm_lr_multiplier: float = 1.0          # LR multiplier for ICM parameters


@dataclass
class TrainingConfig:
    """Training configuration."""
    seed: int = 42
    batch_size: int = 8
    
    # Fine-tuning
    fine_tune: bool = False
    ft_epochs: int = 3
    ft_learning_rate: float = 1e-5
    
    # Continual pretraining
    continual_pretrain: bool = False
    pt_epochs: int = 1
    pt_learning_rate: float = 5e-6
    pt_batch_size: Optional[int] = None  # If None, uses batch_size
    
    # Max iterations limit (applies to both fine-tuning and pretraining)
    # -1 or None means no limit (use epoch-based iterations)
    # If set and smaller than epoch-based iterations, use max_iterations instead
    ft_max_iterations: int = -1
    pt_max_iterations: int = -1
    
    # Optimizer (shared)
    weight_decay: float = 0.01
    gradient_clip: float = 0.5
    
    # Early stopping
    ft_early_stopping: bool = False
    ft_early_stopping_patience: int = 3
    ft_eval_steps: int = 50

    # Memory management (shared)
    use_amp: bool = True
    amp_dtype: Literal["fp16", "bf16"] = "bf16"

    # MOMENT-specific pretraining overrides (reconstruction task)
    moment_pt_learning_rate: float = 1e-4
    moment_pt_min_lr: float = 1e-5
    moment_pt_warmup_lr: float = 1e-5
    moment_pt_warmup_steps: int = 1000
    moment_pt_weight_decay: float = 0.05
    moment_pt_lr_scheduler: str = "linearwarmupcosinelr"
    moment_pt_grad_clip: float = 0.5
    moment_pt_batch_size: int = 128

    # MOMENT-specific fine-tuning overrides (forecasting task)
    moment_ft_learning_rate: float = 5e-5
    moment_ft_pct_start: float = 0.3
    moment_ft_weight_decay: float = 0.01

    # Milestone checkpointing during fine-tuning
    ft_save_milestones: bool = False
    ft_milestone_pcts: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.20, 0.50])

    def get_pt_batch_size(self) -> int:
        """Get pretraining batch size, defaulting to batch_size if not set."""
        return self.pt_batch_size if self.pt_batch_size is not None else self.batch_size


@dataclass
class ContinualLearningConfig:
    """Continual learning strategy configuration."""
    strategy: Literal["none", "das", "fisher", "ewc", "pn"] = "das"
    
    # DAS (Difficulty-Aware Soft-masking)
    das_temperature: float = 1.0
    das_strength: float = 1.0
    probe_steps: int = 10
    
    # Fisher Information / Soft-masking - MOMENT style
    layer_to_mask: List[str] = field(default_factory=lambda: ["head", "mlp"])
    importance_samples: int = 1000
    mask_ratio: float = 0.3
    
    # EWC (Elastic Weight Consolidation)
    ewc_lambda: float = 5000.0
    
    # Pattern Neutralization (PN)
    pn_selection_ratio: float = 0.5       # ε — top neuron fraction for detection
    pn_detection_samples: int = 30        # B — number of low-freq samples for PND
    pn_finetune_lr: float = 2e-4          # Higher LR for PNO phase
    pn_finetune_steps: int = 100          # Gradient steps in PNO phase
    pn_low_freq_threshold: float = 0.1    # Auto-detect rare classes below this ratio
    pn_verify: bool = False               # Enable PNV verification phase
    pn_target_layers: List[str] = field(default_factory=lambda: [
        "SelfAttention.q", "SelfAttention.k", "SelfAttention.v", "SelfAttention.o",
        "DenseReluDense.wi_0", "DenseReluDense.wi_1", "DenseReluDense.wo",
    ])

    # Common
    compute_cl_metrics: bool = True


@dataclass
class DistributedConfig:
    """Distributed training configuration."""
    enabled: bool = False
    backend: Literal["ddp", "fsdp", "deepspeed"] = "ddp"
    world_size: int = 1
    local_rank: int = 0
    
    # DeepSpeed specific
    deepspeed_config: Optional[str] = None
    zero_stage: int = 2


@dataclass
class TrackingConfig:
    """Experiment tracking configuration."""
    enabled: bool = False
    backend: Literal["wandb", "mlflow", "tensorboard"] = "wandb"
    
    # WandB
    wandb_project: str = "mfm"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    
    # MLflow
    mlflow_tracking_uri: str = "./mlruns"
    mlflow_experiment_name: str = "mfm"
    
    # Common
    log_interval: int = 100
    save_checkpoints: bool = True
    checkpoint_interval: int = 1000


@dataclass
class OutputConfig:
    """Output configuration."""
    output_dir: str = "./results"
    experiment_name: str = "experiment"
    save_predictions: bool = True
    save_metrics: bool = True
    save_plots: bool = True


@dataclass
class JointPretrainingConfig:
    """
    Configuration for joint (full-random-shuffle) MOMENT pretraining.

    Used by MOMENTBackend.joint_pretrain() and the top-level pretrain_moment.py
    script.  This is separate from the sequential continual-learning path
    (continual_pretrain / ContinualLearningConfig).
    """
    # Data sources
    kamp_data_dir: str = "/home/data/MFM_data/kamp_dataset"
    awesome_data_dir: str = "/data2/kjw_ime23/MFM_data/awesome_industrial_dataset"
    awesome_extra_dir: Optional[str] = None          # MFM_v12/data converted files

    # Sliding-window parameters
    seq_len: int = 512
    stride: int = 256
    min_file_rows: int = 1000
    min_numeric_cols: int = 3
    max_missing_rate: float = 0.3
    min_series_std: float = 1e-6
    max_windows_per_domain: int = -1   # -1 = unlimited

    # Train / validation split (temporal per-column)
    val_split: float = 0.1

    # Masking (MTSM)
    mask_ratio: float = 0.4
    patch_len: int = 8

    # Optimizer
    optimizer: Literal["adamw", "muon_adamw", "schedulefree", "soap"] = "adamw"
    lr: float = 1e-5
    weight_decay: float = 0.01
    muon_lr: float = 3e-4              # Muon LR for 2-D params (muon_adamw only)
    soap_precond_freq: int = 10
    soap_max_precond_dim: int = 10000

    # LR schedule
    lr_schedule: Literal["constant", "cosine", "cosine_warmup"] = "constant"
    warmup_ratio: float = 0.02
    eta_min_ratio: float = 0.1

    # Training loop
    epochs: int = 10
    batch_size: int = 32
    gradient_clip: float = 1.0
    accumulation_steps: int = 1
    max_steps: int = -1                # -1 = no limit
    num_workers: int = 4
    log_interval: int = 100
    save_interval: int = 1             # Save checkpoint every N epochs

    # Mixed precision
    use_amp: bool = False
    amp_dtype: Literal["fp16", "bf16"] = "bf16"

    # Checkpoint resumption
    checkpoint: Optional[str] = None

    # Diagnostics / visualization
    visualize: bool = False
    viz_samples: int = 3
    viz_channels: int = 5
    disable_tqdm: bool = False
    gradient_checkpointing: bool = False


@dataclass
class MFMConfig:
    """Main configuration class for MFM."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    continual_learning: ContinualLearningConfig = field(default_factory=ContinualLearningConfig)
    joint_pretraining: JointPretrainingConfig = field(default_factory=JointPretrainingConfig)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    def save(self, path: str | Path) -> None:
        """Save config to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MFMConfig":
        """Create config from dictionary."""
        return cls(
            data=DataConfig(**d.get("data", {})),
            model=ModelConfig(**d.get("model", {})),
            training=TrainingConfig(**d.get("training", {})),
            continual_learning=ContinualLearningConfig(**d.get("continual_learning", {})),
            joint_pretraining=JointPretrainingConfig(**d.get("joint_pretraining", {})),
            distributed=DistributedConfig(**d.get("distributed", {})),
            tracking=TrackingConfig(**d.get("tracking", {})),
            output=OutputConfig(**d.get("output", {})),
        )
    
    @classmethod
    def from_file(cls, path: str | Path) -> "MFMConfig":
        """Load config from JSON file."""
        with open(path, "r") as f:
            d = json.load(f)
        return cls.from_dict(d)


def load_config(path: Optional[str | Path] = None) -> MFMConfig:
    """Load configuration from file or return default."""
    if path is not None and Path(path).exists():
        return MFMConfig.from_file(path)
    return MFMConfig()


# Backward compatibility with old config style
DEFAULT_CONFIG = {
    "seed": 42,
    "data_dir": "./data",
    "dataset": "SAMYANG_dataset",
    "target": "SATURATOR_ML_SUPPLY_F_PV.Value",
    "minute_interval": 15,
    "seq_len": 512,
    "pred_len": 6,
    "batch_size": 8,
    "model_type": "moment",
    "task_type": "forecasting",
}
