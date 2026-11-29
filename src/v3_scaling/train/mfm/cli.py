"""
MFM Command Line Interface.

Usage:
    mfm train --model chronos --dataset SAMYANG_dataset --target "SATURATOR_ML_SUPPLY_F_PV.Value"
    mfm train --model moment --fine-tune --continual-pretrain --strategy das
    mfm evaluate --model chronos --checkpoint path/to/model.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="mfm",
        description="MFM - Manufacturing Foundation Models for Time Series Forecasting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Zero-shot inference with Chronos
  mfm train --model chronos --dataset SAMYANG_dataset --target "SATURATOR_ML_SUPPLY_F_PV.Value"
  
  # Fine-tuning with MOMENT
  mfm train --model moment --fine-tune --ft-epochs 10
  
  # Continual pretraining with DAS strategy
  mfm train --model chronos --continual-pretrain --strategy das --pretrain-files ai4i2020.csv IoT.csv
  
  # Distributed training
  torchrun --nproc_per_node=4 -m mfm train --model moment --distributed
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train or fine-tune a model")
    _add_train_args(train_parser)
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a trained model")
    _add_eval_args(eval_parser)
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Show model/config information")
    info_parser.add_argument("--model", type=str, choices=["chronos", "moment"], help="Model type")
    
    return parser


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    """Add training arguments."""
    # Task selection
    task_group = parser.add_argument_group("Task")
    task_group.add_argument(
        "--task",
        type=str,
        default="forecasting",
        choices=["forecasting", "anomaly_detection", "classification"],
        help="Task type (default: forecasting)"
    )

    # Model selection
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        choices=["chronos", "moment"],
        help="Model type to use"
    )
    model_group.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Specific model name/path (default: amazon/chronos-2 or AutonLab/MOMENT-1-small)"
    )
    
    # Data
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Data directory"
    )
    data_group.add_argument(
        "--dataset",
        type=str,
        default="SAMYANG_dataset",
        help="Dataset name (without .csv)"
    )
    data_group.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column name (required for forecasting)"
    )
    data_group.add_argument(
        "--minute-interval",
        type=int,
        default=15,
        help="Time interval in minutes"
    )
    data_group.add_argument(
        "--seq-len",
        type=int,
        default=512,
        help="Input sequence length"
    )
    data_group.add_argument(
        "--pred-len",
        type=int,
        default=6,
        help="Prediction horizon"
    )
    data_group.add_argument(
        "--cutoff-date",
        type=str,
        default=None,
        help="Date cutoff for filtering data (e.g. '2021-04-30')"
    )

    # NoBOOM anomaly detection options
    noboom_group = parser.add_argument_group("NoBOOM Anomaly Detection")
    noboom_group.add_argument(
        "--noboom-dataset",
        type=str,
        default=None,
        help="NoBOOM subset name (e.g. industry_process)"
    )
    noboom_group.add_argument(
        "--anomaly-label-column",
        type=str,
        default=None,
        help="Override anomaly label column name for NoBOOM"
    )
    noboom_group.add_argument(
        "--noboom-train-anomalies",
        action="store_true",
        help="Include anomalous runs in NoBOOM training split"
    )
    noboom_group.add_argument(
        "--noboom-include-misc-faults",
        action="store_true",
        help="Treat NoBOOM misc faults as anomalies"
    )
    noboom_group.add_argument(
        "--noboom-include-controller-faults",
        action="store_true",
        help="Treat NoBOOM controller faults as anomalies"
    )
    noboom_group.add_argument(
        "--anomaly-threshold-quantile",
        type=float,
        default=0.99,
        help="Score quantile used as anomaly threshold (default: 0.99)"
    )
    noboom_group.add_argument(
        "--anomaly-criterion",
        type=str,
        default="mse",
        choices=["mse", "mae"],
        help="Anomaly reconstruction criterion (default: mse)"
    )
    noboom_group.add_argument(
        "--noboom-max-train-runs",
        type=int,
        default=None,
        help="Cap number of NoBOOM train runs (for debug/quick tests)"
    )
    noboom_group.add_argument(
        "--noboom-max-test-runs",
        type=int,
        default=None,
        help="Cap number of NoBOOM test runs (for debug/quick tests)"
    )
    noboom_group.add_argument(
        "--noboom-window-stride",
        type=int,
        default=1,
        help="Window stride for NoBOOM dataset (default: 1, increase to reduce samples)"
    )

    # TEP classification options
    tep_group = parser.add_argument_group("TEP Classification")
    tep_group.add_argument(
        "--tep-include-faultfree-train",
        action="store_true",
        help="Include TEP fault-free training file in train set"
    )
    tep_group.add_argument(
        "--tep-include-faultfree-test",
        action="store_true",
        help="Include TEP fault-free testing file in test set"
    )
    tep_group.add_argument(
        "--tep-max-train-runs-per-fault",
        type=int,
        default=None,
        help="Cap TEP train runs per fault class"
    )
    tep_group.add_argument(
        "--tep-max-test-runs-per-fault",
        type=int,
        default=None,
        help="Cap TEP test runs per fault class"
    )
    tep_group.add_argument(
        "--tep-window-stride",
        type=int,
        default=50,
        help="Window stride for TEP classification dataset (default: 50)"
    )

    # Training mode
    mode_group = parser.add_argument_group("Training Mode")
    mode_group.add_argument(
        "--fine-tune",
        action="store_true",
        help="Fine-tune the model on target dataset"
    )
    mode_group.add_argument(
        "--continual-pretrain",
        action="store_true",
        help="Perform continual pretraining before fine-tuning"
    )
    mode_group.add_argument(
        "--evaluate-naive",
        action="store_true",
        help="Also evaluate naive baselines (mean, last value)"
    )
    
    # Continual learning
    cl_group = parser.add_argument_group("Continual Learning")
    cl_group.add_argument(
        "--strategy",
        type=str,
        default="none",
        choices=["none", "das", "fisher", "ewc", "pn"],
        help="Continual learning strategy"
    )
    cl_group.add_argument(
        "--pretrain-files",
        nargs="+",
        default=["ai4i2020.csv", "IoT.csv", "Steel_industry.csv"],
        help="Pretraining dataset files"
    )
    cl_group.add_argument(
        "--das-temperature",
        type=float,
        default=1.0,
        help="DAS soft-mask temperature"
    )
    cl_group.add_argument(
        "--das-strength",
        type=float,
        default=1.0,
        help="DAS masking strength"
    )
    cl_group.add_argument(
        "--ewc-lambda",
        type=float,
        default=5000.0,
        help="EWC regularization strength"
    )
    cl_group.add_argument(
        "--pn-selection-ratio",
        type=float,
        default=0.5,
        help="PN: top neuron fraction for detection (epsilon)"
    )
    cl_group.add_argument(
        "--pn-detection-samples",
        type=int,
        default=30,
        help="PN: number of low-freq samples for detection (B)"
    )
    cl_group.add_argument(
        "--pn-finetune-lr",
        type=float,
        default=2e-4,
        help="PN: learning rate for pattern neuron optimization"
    )
    cl_group.add_argument(
        "--pn-finetune-steps",
        type=int,
        default=100,
        help="PN: gradient steps for pattern neuron optimization"
    )
    cl_group.add_argument(
        "--pn-verify",
        action="store_true",
        default=False,
        help="PN: run verification phase"
    )
    
    # Training hyperparameters
    train_group = parser.add_argument_group("Training")
    train_group.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size"
    )
    train_group.add_argument(
        "--ft-epochs",
        type=int,
        default=10,
        help="Fine-tuning epochs"
    )
    train_group.add_argument(
        "--ft-lr",
        type=float,
        default=1e-6,
        help="Fine-tuning learning rate"
    )
    train_group.add_argument(
        "--pt-epochs",
        type=int,
        default=1,
        help="Pretraining epochs per dataset"
    )
    train_group.add_argument(
        "--pt-lr",
        type=float,
        default=5e-6,
        help="Pretraining learning rate"
    )
    train_group.add_argument(
        "--pt-steps",
        type=int,
        default=400,
        help="Pretraining steps per dataset"
    )
    train_group.add_argument(
        "--pt-warmup-lr",
        type=float,
        default=1e-5,
        help="MOMENT pretraining warmup learning rate"
    )
    train_group.add_argument(
        "--pt-warmup-steps",
        type=int,
        default=1000,
        help="MOMENT pretraining warmup steps"
    )
    train_group.add_argument(
        "--pt-min-lr",
        type=float,
        default=1e-5,
        help="MOMENT pretraining minimum learning rate"
    )
    train_group.add_argument(
        "--pt-lr-scheduler",
        type=str,
        default="linearwarmupcosinelr",
        help="MOMENT pretraining LR scheduler (e.g. linearwarmupcosinelr)"
    )
    train_group.add_argument(
        "--num-steps",
        type=int,
        default=400,
        help="Fine-tuning steps (for Chronos)"
    )
    train_group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    train_group.add_argument(
        "--early-stop",
        action="store_true",
        default=False,
        help="Enable early stopping during fine-tuning"
    )
    train_group.add_argument(
        "--early-stop-patience",
        type=int,
        default=3,
        help="Early stopping patience (number of eval steps without improvement)"
    )
    train_group.add_argument(
        "--eval-steps",
        type=int,
        default=50,
        help="Evaluation interval in steps (for early stopping)"
    )
    
    # Chronos-specific
    chronos_group = parser.add_argument_group("Chronos Options")
    chronos_group.add_argument(
        "--use-lora",
        action="store_true",
        default=False,
        help="Use LoRA for fine-tuning"
    )
    chronos_group.add_argument(
        "--use-covariates",
        action="store_true",
        help="Use covariates for Chronos"
    )
    chronos_group.add_argument(
        "--use-cross-learning",
        action="store_true",
        help="Enable cross-learning for Chronos"
    )
    chronos_group.add_argument(
        "--cov-corr-threshold",
        type=float,
        default=0.5,
        help="Correlation threshold for covariate selection"
    )
    
    # Checkpoint loading
    ckpt_group = parser.add_argument_group("Checkpoint")
    ckpt_group.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a pre-trained checkpoint to load before fine-tuning "
             "(e.g. from continual pretraining). Replaces the CL step."
    )

    # MOMENT-specific
    moment_group = parser.add_argument_group("MOMENT Options")
    moment_group.add_argument(
        "--freeze-encoder",
        action="store_true",
        default=True,
        help="Freeze encoder during fine-tuning"
    )
    moment_group.add_argument(
        "--no-freeze-encoder",
        action="store_false",
        dest="freeze_encoder",
        help="Don't freeze encoder"
    )
    moment_group.add_argument(
        "--head-dropout",
        type=float,
        default=0.1,
        help="Dropout rate for prediction head"
    )
    
    # Distributed training
    dist_group = parser.add_argument_group("Distributed Training")
    dist_group.add_argument(
        "--distributed",
        action="store_true",
        help="Enable distributed training"
    )
    dist_group.add_argument(
        "--dist-backend",
        type=str,
        default="nccl",
        choices=["nccl", "gloo"],
        help="Distributed backend"
    )
    
    # Tracking
    track_group = parser.add_argument_group("Experiment Tracking")
    track_group.add_argument(
        "--track",
        action="store_true",
        help="Enable experiment tracking"
    )
    track_group.add_argument(
        "--tracker",
        type=str,
        default="wandb",
        choices=["wandb", "mlflow"],
        help="Tracking backend"
    )
    track_group.add_argument(
        "--wandb-project",
        type=str,
        default="mfm",
        help="WandB project name"
    )
    track_group.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="WandB entity"
    )
    track_group.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run name for tracking"
    )
    
    # Output
    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Output directory"
    )
    output_group.add_argument(
        "--experiment-name",
        type=str,
        default="experiment",
        help="Experiment name"
    )
    output_group.add_argument(
        "--save-predictions",
        action="store_true",
        default=True,
        help="Save predictions to file"
    )


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    """Add evaluation arguments."""
    parser.add_argument(
        "--model", "-m",
        type=str,
        required=True,
        choices=["chronos", "moment"],
        help="Model type"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Data directory"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name"
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column (required for forecasting)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Output directory"
    )


def args_to_config(args: argparse.Namespace):
    """Convert CLI arguments to MFMConfig."""
    from mfm.config import (
        MFMConfig,
        DataConfig,
        ModelConfig,
        TrainingConfig,
        ContinualLearningConfig,
        DistributedConfig,
        TrackingConfig,
        OutputConfig,
    )
    
    # Resolve dataset: --noboom-dataset overrides --dataset for anomaly_detection
    task_type = getattr(args, "task", "forecasting")
    dataset = getattr(args, "noboom_dataset", None) or getattr(args, "dataset", "SAMYANG_dataset")

    data_config = DataConfig(
        task_type=task_type,
        data_dir=getattr(args, "data_dir", "./data"),
        dataset=dataset,
        target=getattr(args, "target", "") or "",
        minute_interval=getattr(args, "minute_interval", 15),
        pretrain_files=getattr(args, "pretrain_files", ["ai4i2020.csv", "IoT.csv", "Steel_industry.csv"]),
        seq_len=getattr(args, "seq_len", 512),
        pred_len=getattr(args, "pred_len", 6),
        cutoff_date=getattr(args, "cutoff_date", None),
        anomaly_label_column=getattr(args, "anomaly_label_column", None),
        noboom_binary_labels=True,
        noboom_train_anomalies=getattr(args, "noboom_train_anomalies", False),
        noboom_include_misc_faults=getattr(args, "noboom_include_misc_faults", False),
        noboom_include_controller_faults=getattr(args, "noboom_include_controller_faults", False),
        anomaly_threshold_quantile=getattr(args, "anomaly_threshold_quantile", 0.99),
        anomaly_criterion=getattr(args, "anomaly_criterion", "mse"),
        noboom_max_train_runs=getattr(args, "noboom_max_train_runs", None),
        noboom_max_test_runs=getattr(args, "noboom_max_test_runs", None),
        noboom_window_stride=getattr(args, "noboom_window_stride", 1),
        tep_include_faultfree_train=getattr(args, "tep_include_faultfree_train", False),
        tep_include_faultfree_test=getattr(args, "tep_include_faultfree_test", False),
        tep_max_train_runs_per_fault=getattr(args, "tep_max_train_runs_per_fault", None),
        tep_max_test_runs_per_fault=getattr(args, "tep_max_test_runs_per_fault", None),
        tep_window_stride=getattr(args, "tep_window_stride", 50),
    )
    
    model_config = ModelConfig(
        model_type=args.model,
        chronos_model_name=args.model_name or "amazon/chronos-2",
        moment_model_name=args.model_name or "AutonLab/MOMENT-1-small",
        use_lora=args.use_lora if hasattr(args, 'use_lora') else False,
        use_covariates=args.use_covariates if hasattr(args, 'use_covariates') else False,
        use_cross_learning=args.use_cross_learning if hasattr(args, 'use_cross_learning') else False,
        cov_corr_threshold=args.cov_corr_threshold if hasattr(args, 'cov_corr_threshold') else 0.5,
        head_dropout=args.head_dropout if hasattr(args, 'head_dropout') else 0.1,
        freeze_encoder=args.freeze_encoder if hasattr(args, 'freeze_encoder') else True,
        classification_n_channels=None,
        classification_num_classes=None,
    )
    
    training_config = TrainingConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        fine_tune=args.fine_tune,
        ft_epochs=args.ft_epochs,
        ft_learning_rate=args.ft_lr,
        ft_max_iterations=args.num_steps,
        continual_pretrain=args.continual_pretrain,
        pt_epochs=args.pt_epochs,
        pt_learning_rate=args.pt_lr,
        pt_max_iterations=args.pt_steps,
        ft_early_stopping=args.early_stop,
        ft_early_stopping_patience=args.early_stop_patience,
        ft_eval_steps=args.eval_steps,
        moment_pt_learning_rate=args.pt_lr,
        moment_pt_warmup_lr=args.pt_warmup_lr,
        moment_pt_warmup_steps=args.pt_warmup_steps,
        moment_pt_min_lr=args.pt_min_lr,
        moment_pt_lr_scheduler=args.pt_lr_scheduler,
        moment_ft_learning_rate=args.ft_lr,
    )
    
    cl_config = ContinualLearningConfig(
        strategy=args.strategy,
        das_temperature=args.das_temperature,
        das_strength=args.das_strength,
        ewc_lambda=args.ewc_lambda,
        pn_selection_ratio=args.pn_selection_ratio,
        pn_detection_samples=args.pn_detection_samples,
        pn_finetune_lr=args.pn_finetune_lr,
        pn_finetune_steps=args.pn_finetune_steps,
        pn_verify=args.pn_verify,
    )
    
    dist_config = DistributedConfig(
        enabled=args.distributed if hasattr(args, 'distributed') else False,
    )
    
    track_config = TrackingConfig(
        enabled=args.track if hasattr(args, 'track') else False,
        backend=args.tracker if hasattr(args, 'tracker') else "wandb",
        wandb_project=args.wandb_project if hasattr(args, 'wandb_project') else "mfm",
        wandb_entity=args.wandb_entity if hasattr(args, 'wandb_entity') else None,
        wandb_run_name=args.run_name if hasattr(args, 'run_name') else None,
    )
    
    output_config = OutputConfig(
        output_dir=args.output_dir,
        experiment_name=args.experiment_name if hasattr(args, 'experiment_name') else "experiment",
        save_predictions=args.save_predictions if hasattr(args, 'save_predictions') else True,
    )
    
    return MFMConfig(
        data=data_config,
        model=model_config,
        training=training_config,
        continual_learning=cl_config,
        distributed=dist_config,
        tracking=track_config,
        output=output_config,
    )


def run_train(args: argparse.Namespace) -> None:
    """Run training command."""
    from mfm.runner import MFMRunner

    config = args_to_config(args)
    runner = MFMRunner(config)

    checkpoint_path = getattr(args, 'checkpoint', None)
    results = runner.run(checkpoint_path=checkpoint_path)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print("Metrics:")
    for k, v in results.items():
        if isinstance(v, (float, int)):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")
    print(f"Results saved to: {config.output.output_dir}")


def run_evaluate(args: argparse.Namespace) -> None:
    """Run evaluation command."""
    from mfm.runner import MFMRunner
    
    config = args_to_config(args)
    runner = MFMRunner(config)
    
    # Load checkpoint
    runner.load_checkpoint(args.checkpoint)
    
    # Evaluate
    metrics, predictions, ground_truth = runner.evaluate()
    
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    for k, v in metrics.items():
        if isinstance(v, (float, int)):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")


def run_info(args: argparse.Namespace) -> None:
    """Run info command."""
    print("MFM - Manufacturing Foundation Models")
    print("=" * 40)
    print("\nSupported Models:")
    print("  - chronos: Amazon Chronos-2 for time series forecasting")
    print("  - moment: MOMENT foundation model")
    print("\nContinual Learning Strategies:")
    print("  - none: No continual learning (fine-tune only)")
    print("  - das: Difficulty-Aware Soft-masking")
    print("  - fisher: Fisher Information based soft-masking")
    print("  - ewc: Elastic Weight Consolidation")
    print("  - pn: Pattern Neutralization (ICLR 2025)")
    print("\nDistributed Training:")
    print("  - DDP: DistributedDataParallel")
    print("  - FSDP: FullyShardedDataParallel (requires PyTorch 2.0+)")
    print("\nExperiment Tracking:")
    print("  - WandB: Weights & Biases")
    print("  - MLflow: MLflow tracking")


def main(args: Optional[list] = None) -> int:
    """Main entry point."""
    parser = create_parser()
    parsed_args = parser.parse_args(args)
    
    if parsed_args.command is None:
        parser.print_help()
        return 0
    
    try:
        if parsed_args.command == "train":
            run_train(parsed_args)
        elif parsed_args.command == "evaluate":
            run_evaluate(parsed_args)
        elif parsed_args.command == "info":
            run_info(parsed_args)
        else:
            parser.print_help()
            return 1
        
        return 0
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 130
    
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
