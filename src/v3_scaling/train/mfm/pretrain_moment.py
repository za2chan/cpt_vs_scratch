#!/usr/bin/env python3
"""
Joint Pre-training for MOMENT Model on Industrial Manufacturing Data.

Performs Masked Time-Series Modeling (MTSM) via random patch masking:
  - All domain windows are randomly shuffled together (joint training).
  - No catastrophic-forgetting masking (contrast with sequential continual_pretrain).
  - Reconstruction loss on masked patches only.
  - Per-series RevIN normalization before loss.

Supported data sources:
  --data_source kamp         : KAMP manufacturing parquet files.
  --data_source awesome      : Awesome Industrial Dataset (74 domains).
  --data_source kamp+awesome : Both datasets combined.

Usage:
    python pretrain_moment.py --data_source kamp --epochs 10 --batch_size 32

    # Quick smoke test
    python pretrain_moment.py --data_source kamp --max_steps 100 --batch_size 8

    # Full awesome run with Muon optimizer
    python pretrain_moment.py --data_source awesome --optimizer muon_adamw \\
        --epochs 5 --batch_size 64 --use_amp
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler

# MFM package imports
from mfm.models.moment.forecasting import MOMENTForecasting
from mfm.config import MFMConfig, JointPretrainingConfig
from mfm.data.kamp_dataset import KAMP_Univariate_Dataset, get_kamp_file_paths
from mfm.data.awesome_dataset import AwesomePretrain_Dataset
from mfm.data.pile_dataset import TimeseriesPILE_Dataset
from mfm.utils.diagnostics import TrainDiagnostics


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Joint Pre-training for MOMENT on Industrial Datasets"
    )

    # Data source
    parser.add_argument("--data_source", default="kamp",
                        choices=["kamp", "awesome", "kamp+awesome",
                                 "pile",
                                 "kamp+awesome+pile"],
                        help="Which dataset(s) to use. "
                             "+pile variants enable PILE replay to prevent catastrophic forgetting.")
    parser.add_argument("--kamp_data_dir", default="/home/data/MFM_data/kamp_dataset",
                        help="Root directory for KAMP dataset.")
    parser.add_argument("--extra_awesome_dirs", nargs="*", default=[],
                        help="Awesome: extra roots with one folder per domain (e.g. post_awesome_dataset).")
    parser.add_argument("--awesome_data_dir",
                        default="/home/data/MFM_data/awesome_industrial_dataset",
                        help="Root directory for Awesome Industrial dataset (unified path).")
    parser.add_argument("--max_files", type=int, default=-1,
                        help="KAMP: maximum number of files to load (-1 = all).")
    parser.add_argument("--max_windows_per_domain", type=int, default=-1,
                        help="Awesome: cap windows per domain (-1 = unlimited).")
    parser.add_argument("--cache_dir", default=None,
                        help="Directory to cache pre-built windows (skip on subsequent runs).")

    # PILE replay
    parser.add_argument("--pile_data_dir",
                        default="/home/data/MFM_data/Timeseries-PILE",
                        help="Root directory for Time Series PILE.")
    parser.add_argument("--pile_npy_cache_dir",
                        default="/home/data/MFM_data/Timeseries-PILE/_npy_cache",
                        help="Directory for pre-processed PILE .npy files.")
    parser.add_argument("--pile_tasks", default="classification,forecasting,anomaly_detection",
                        help="Comma-separated PILE tasks to include "
                             "(classification,forecasting,anomaly_detection).")
    parser.add_argument("--pile_ratio", type=float, default=0.2,
                        help="Fraction of each training batch drawn from PILE (0–1). "
                             "E.g. 0.2 = 20%% PILE, 80%% Industrial. "
                             "Only used when data_source includes 'pile'.")
    parser.add_argument("--pile_max_samples", type=int, default=5000,
                        help="Cap samples per PILE dataset (default 5000, -1=all).")

    # Sliding window
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--min_rows", type=int, default=1000)
    parser.add_argument("--awesome_min_rows", type=int, default=None,
                        help="Awesome: min rows per segment/column piece (default: --min_rows). "
                             "512 = anything that fills one window.")
    parser.add_argument("--max_missing_rate", type=float, default=0.3)
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Temporal validation split fraction.")

    # Model
    parser.add_argument("--model_name", default="AutonLab/MOMENT-1-small")
    parser.add_argument("--freeze_encoder", action="store_true")
    parser.add_argument("--freeze_embedder", action="store_true")

    # Masking
    parser.add_argument("--mask_ratio", type=float, default=0.3)
    parser.add_argument("--patch_len", type=int, default=8)

    # Training
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--gradient_clip", type=float, default=5.0)
    parser.add_argument("--accumulation_steps", type=int, default=32)
    parser.add_argument("--max_steps", type=int, default=-1,
                        help="Maximum optimizer steps (-1 = no limit).")
    parser.add_argument("--num_workers", type=int, default=4)

    # Optimizer
    parser.add_argument("--optimizer", default="adamw",
                        choices=["adamw", "muon_adamw", "schedulefree", "soap"])
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--muon_lr", type=float, default=3e-4)
    parser.add_argument("--soap_precond_freq", type=int, default=10)
    parser.add_argument("--soap_max_precond_dim", type=int, default=10000)

    # LR schedule
    parser.add_argument("--lr_schedule", default="cosine",
                        choices=["constant", "cosine", "cosine_warmup"])
    parser.add_argument("--warmup_ratio", type=float, default=0.02)
    parser.add_argument("--eta_min_ratio", type=float, default=0.1)

    # Gradient checkpointing
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Enable gradient checkpointing to save memory (as in MOMENT paper).")

    # Mixed precision
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--amp_dtype", default="bf16", choices=["fp16", "bf16"])

    # Checkpoint
    parser.add_argument("--checkpoint", default=None,
                        help="Path to checkpoint to resume from.")
    parser.add_argument("--save_dir", default="./checkpoints_joint")
    parser.add_argument("--save_interval", type=int, default=1,
                        help="Save checkpoint every N epochs.")

    # Logging
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--disable_tqdm", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset construction
# ─────────────────────────────────────────────────────────────────────────────

def build_datasets(args):
    """
    Build train / val datasets and an optional WeightedRandomSampler for PILE replay.

    Returns:
        train_ds  : Dataset for training
        val_ds    : Dataset for validation (or None)
        sampler   : WeightedRandomSampler if PILE replay is active, else None
                    (when sampler is not None, DataLoader must use sampler, not shuffle=True)
    """
    industrial_train: list = []
    industrial_val:   list = []

    # ── Industrial sources ───────────────────────────────────────────────────
    if args.data_source in ("kamp", "kamp+awesome", "kamp+awesome+pile"):
        print(f"\nBuilding KAMP dataset from {args.kamp_data_dir} ...")
        file_paths = get_kamp_file_paths(data_dir=args.kamp_data_dir, min_rows=args.min_rows)
        if args.max_files > 0:
            file_paths = file_paths[:args.max_files]
        print(f"  {len(file_paths)} KAMP files selected")

        kamp_ds = KAMP_Univariate_Dataset(
            file_paths=file_paths,
            seq_len=args.seq_len,
            stride=args.stride,
            min_file_rows=args.min_rows,
            verbose=True,
            max_missing_rate=args.max_missing_rate,
            val_split=args.val_split,
        )
        industrial_train.append(kamp_ds)
        kamp_val = kamp_ds.get_val_dataset()
        if kamp_val is not None:
            industrial_val.append(kamp_val)

    if args.data_source in ("awesome", "kamp+awesome", "kamp+awesome+pile"):
        print(f"\nBuilding Awesome Industrial dataset from {args.awesome_data_dir} ...")
        awesome_ds = AwesomePretrain_Dataset(
            awesome_data_dir=args.awesome_data_dir,
            seq_len=args.seq_len,
            stride=args.stride,
            min_rows=args.awesome_min_rows if args.awesome_min_rows is not None else args.min_rows,
            max_missing_rate=args.max_missing_rate,
            max_windows_per_domain=args.max_windows_per_domain,
            val_split=args.val_split,
            verbose=True,
            cache_dir=args.cache_dir,
            extra_data_dirs=args.extra_awesome_dirs,
        )
        industrial_train.append(awesome_ds)
        awesome_val = awesome_ds.get_val_dataset()
        if awesome_val is not None:
            industrial_val.append(awesome_val)

    # ── PILE source (replay) ─────────────────────────────────────────────────
    pile_train_ds = None
    pile_val_ds   = None
    use_pile = args.data_source in ("pile", "kamp+awesome+pile")

    if use_pile:
        pile_tasks = [t.strip() for t in args.pile_tasks.split(",") if t.strip()]
        print(f"\nBuilding PILE dataset from {args.pile_data_dir} ...")
        print(f"  tasks: {pile_tasks}  pile_ratio: {args.pile_ratio}")

        pile_train_ds = TimeseriesPILE_Dataset(
            pile_root=args.pile_data_dir,
            split="train",
            seq_len=args.seq_len,
            stride=args.stride,
            tasks=pile_tasks,
            max_samples_per_dataset=args.pile_max_samples,
            verbose=True,
            npy_cache_dir=args.pile_npy_cache_dir,
        )
        pile_val_ds = pile_train_ds.get_val_dataset()

    # ── Pure PILE mode ───────────────────────────────────────────────────────
    if args.data_source == "pile":
        if pile_train_ds is None:
            raise ValueError("PILE dataset could not be built.")
        val_ds = pile_val_ds
        return pile_train_ds, val_ds, None

    # ── Industrial-only mode ─────────────────────────────────────────────────
    if not use_pile:
        if not industrial_train:
            raise ValueError(f"No dataset built for --data_source={args.data_source}")
        train_ds = (ConcatDataset(industrial_train) if len(industrial_train) > 1
                    else industrial_train[0])
        val_ds   = (ConcatDataset(industrial_val)   if len(industrial_val) > 1
                    else industrial_val[0] if industrial_val else None)
        return train_ds, val_ds, None

    # ── Replay mode: industrial + PILE with WeightedRandomSampler ────────────
    #
    # pile_ratio controls the expected fraction of PILE windows per batch.
    # We up-weight PILE samples relative to industrial so that on average
    # pile_ratio * batch_size items come from PILE.
    #
    #   w_ind  = 1.0
    #   w_pile = (N_ind / N_pile) * (pile_ratio / (1 - pile_ratio))
    #
    # This keeps the total expected samples per epoch ≈ N_ind (industrial pace).

    ind_ds   = (ConcatDataset(industrial_train) if len(industrial_train) > 1
                else industrial_train[0] if industrial_train else None)
    if ind_ds is None:
        raise ValueError("Industrial dataset is empty for replay mode.")

    N_ind  = len(ind_ds)
    N_pile = len(pile_train_ds)
    ratio  = max(0.0, min(args.pile_ratio, 0.999))
    w_ind  = 1.0
    w_pile = (N_ind / max(N_pile, 1)) * (ratio / max(1 - ratio, 1e-6))

    weights = ([w_ind]  * N_ind) + ([w_pile] * N_pile)
    weights = torch.tensor(weights, dtype=torch.double)

    # Number of samples drawn per epoch ≈ N_ind (same pace as industrial-only)
    sampler = WeightedRandomSampler(
        weights,
        num_samples=N_ind,
        replacement=True,
    )

    train_ds = ConcatDataset([ind_ds, pile_train_ds])

    # Val: combine industrial val + PILE val
    val_parts = industrial_val[:]
    if pile_val_ds is not None:
        val_parts.append(pile_val_ds)
    val_ds = (ConcatDataset(val_parts) if len(val_parts) > 1
              else val_parts[0] if val_parts else None)

    print(f"\nReplay sampler: N_ind={N_ind:,}  N_pile={N_pile:,}  "
          f"w_pile={w_pile:.4f}  pile_ratio≈{ratio:.0%}")

    return train_ds, val_ds, sampler


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(model, optimizer, epoch, global_step, train_loss, val_loss, args, path, scheduler=None):
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if hasattr(optimizer, "state_dict") else {},
        "train_loss": train_loss,
        "val_loss": val_loss,
        "args": vars(args),
    }
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(ckpt, path)
    print(f"  Checkpoint saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Loss curve visualization
# ─────────────────────────────────────────────────────────────────────────────

def _plot_loss_curve(metrics: dict, save_dir: Path, args) -> None:
    """Plot step-level and epoch-level loss curves and save to save_dir."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("[plot] matplotlib not available — skipping loss curve.")
        return

    step_losses  = metrics.get("step_train_losses", [])
    epoch_train  = metrics.get("train_losses", [])
    epoch_val    = metrics.get("val_losses", [])

    if not step_losses and not epoch_train:
        print("[plot] No loss data to plot.")
        return

    has_steps  = len(step_losses) > 1
    has_epochs = len(epoch_train) > 0
    has_val    = len(epoch_val) > 0
    n_panels   = int(has_steps) + int(has_epochs or has_val)
    if n_panels == 0:
        return

    model_tag = getattr(args, "model_name", "").split("/")[-1]
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 5 * n_panels), squeeze=False)
    fig.suptitle(f"Pretraining Loss — {model_tag}", fontsize=13)
    panel = 0

    # Panel A: step-level loss
    if has_steps:
        ax = axes[panel][0]
        steps = np.arange(1, len(step_losses) + 1)
        ax.plot(steps, step_losses, lw=0.6, color="steelblue", alpha=0.4, label="loss/step")
        # smoothed curve
        w = max(10, len(step_losses) // 100)
        if len(step_losses) >= w:
            kernel = np.ones(w) / w
            smooth = np.convolve(step_losses, kernel, mode="valid")
            ax.plot(steps[w - 1:], smooth, lw=1.8, color="navy", label=f"smoothed (w={w})")
        # linear trend
        if len(step_losses) >= 2:
            sl, ic = np.polyfit(steps, step_losses, 1)
            ax.plot(steps, ic + sl * steps, lw=1.2, ls="--", color="crimson",
                    label=f"trend  {sl:+.4e}/step")
        # epoch boundary lines
        if has_epochs and len(step_losses) > 0:
            steps_per_epoch = len(step_losses) // max(1, len(epoch_train))
            for e in range(1, len(epoch_train)):
                ax.axvline(e * steps_per_epoch, color="gray", lw=0.8, ls=":", alpha=0.7)
        ax.set_xlabel("Optimizer step")
        ax.set_ylabel("Loss")
        ax.set_title("Step-level Training Loss")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        panel += 1

    # Panel B: epoch-level train + val
    if has_epochs or has_val:
        ax = axes[panel][0]
        if has_epochs:
            ax.plot(range(1, len(epoch_train) + 1), epoch_train,
                    "o-", color="steelblue", lw=2, label="train loss (epoch avg)")
        if has_val:
            ax.plot(range(1, len(epoch_val) + 1), epoch_val,
                    "s--", color="darkorange", lw=2, label="val loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Epoch-level Loss")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = save_dir / "loss_curve.png"
    fig.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss curve     : {plot_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print("MOMENT Joint Pre-training")
    print(f"{'='*60}")
    print(f"  data_source : {args.data_source}")
    print(f"  model       : {args.model_name}")
    print(f"  optimizer   : {args.optimizer}  lr={args.lr}")
    print(f"  mask_ratio  : {args.mask_ratio}  patch_len={args.patch_len}")
    print(f"  epochs      : {args.epochs}  batch={args.batch_size}")
    print(f"{'='*60}")

    # ── Build datasets ──────────────────────────────────────────────────
    print("\nBuilding datasets...")
    data_start = time.time()
    train_ds, val_ds, sampler = build_datasets(args)
    data_time = time.time() - data_start
    print(f"\nTrain windows : {len(train_ds):,}")
    if val_ds:
        print(f"Val windows   : {len(val_ds):,}")
    steps_per_epoch = len(train_ds) // args.batch_size
    print(f"Steps/epoch   : {steps_per_epoch:,}")
    print(f"Data loading  : {data_time:.1f}s ({data_time/60:.1f}min)")

    _persistent = args.num_workers > 0
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        # prefetch 2: batches in flight live in /dev/shm (64 MB in this container)
        persistent_workers=_persistent, prefetch_factor=2 if _persistent else None,
    )
    # Val loads in the main process: its worker batches on top of the train
    # workers' exhausted the 64 MB /dev/shm at the end of epoch 1.
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    ) if val_ds else None

    # ── Build MFM config ────────────────────────────────────────────────
    mfm_cfg = MFMConfig()
    mfm_cfg.model.moment_model_name = args.model_name
    mfm_cfg.model.freeze_encoder = args.freeze_encoder
    mfm_cfg.model.freeze_embedder = args.freeze_embedder

    joint_cfg = JointPretrainingConfig(
        seq_len=args.seq_len,
        mask_ratio=args.mask_ratio,
        patch_len=args.patch_len,
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        muon_lr=args.muon_lr,
        soap_precond_freq=args.soap_precond_freq,
        soap_max_precond_dim=args.soap_max_precond_dim,
        lr_schedule=args.lr_schedule,
        warmup_ratio=args.warmup_ratio,
        eta_min_ratio=args.eta_min_ratio,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_clip=args.gradient_clip,
        accumulation_steps=args.accumulation_steps,
        max_steps=args.max_steps,
        log_interval=args.log_interval,
        use_amp=args.use_amp,
        amp_dtype=args.amp_dtype,
        disable_tqdm=args.disable_tqdm,
        gradient_checkpointing=args.gradient_checkpointing,
    )

    # ── Load MOMENT (reconstruction task) ───────────────────────────────
    model_start = time.time()
    backend = MOMENTForecasting(mfm_cfg)
    backend.load_pretrained(task_name="reconstruction")
    model_time = time.time() - model_start
    print(f"Model loading : {model_time:.1f}s ({model_time/60:.1f}min)")

    # ── Training diagnostics ────────────────────────────────────────────
    # (joint_pretrain() runs internally; we wrap around for timing)
    start_time = time.time()

    metrics = backend.joint_pretrain(
        train_loader=train_loader,
        val_loader=val_loader,
        joint_cfg=joint_cfg,
    )

    total_time = time.time() - start_time

    # ── Save final checkpoint ───────────────────────────────────────────
    final_path = save_dir / "checkpoint_moment_joint_final.pth"
    torch.save(
        {
            "model_state_dict": backend.model.state_dict(),
            "metrics": metrics,
            "args": vars(args),
        },
        final_path,
    )
    print(f"\nFinal checkpoint: {final_path}")

    # ── Save train config JSON ──────────────────────────────────────────
    config_path = save_dir / "train_config.json"
    config_output = {
        "args": vars(args),
        "metrics": {
            "avg_loss": metrics.get("avg_loss"),
            "train_losses": metrics.get("train_losses", []),
            "val_losses": metrics.get("val_losses", []),
            "best_val_loss": metrics.get("best_val_loss"),
            "step_train_losses": metrics.get("step_train_losses", []),
        },
        "total_time_min": round(total_time / 60, 2),
        "saved_at": datetime.now().isoformat(),
    }
    with open(config_path, "w") as f:
        json.dump(config_output, f, indent=2, default=str)
    print(f"Train config   : {config_path}")

    # ── Loss curve plot ─────────────────────────────────────────────────
    _plot_loss_curve(metrics, save_dir, args)

    # ── Summary ─────────────────────────────────────────────────────────
    total_wall = data_time + model_time + total_time
    pure_train = metrics.get("pure_train_time", total_time)
    pure_val = metrics.get("pure_val_time", 0.0)
    actual_steps = metrics.get("global_step", 0)
    if actual_steps == 0:
        actual_steps = min(args.max_steps, steps_per_epoch * args.epochs) if args.max_steps > 0 else steps_per_epoch * args.epochs
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"  Data loading    : {data_time:.1f}s ({data_time/60:.1f}min)")
    print(f"  Model loading   : {model_time:.1f}s ({model_time/60:.1f}min)")
    print(f"  Training (pure) : {pure_train:.1f}s ({pure_train/60:.1f}min)")
    print(f"  Validation      : {pure_val:.1f}s ({pure_val/60:.1f}min)")
    print(f"  Total wall time : {total_wall:.1f}s ({total_wall/60:.1f}min)")
    if steps_per_epoch > 0 and pure_train > 0 and actual_steps > 0:
        sec_per_step = pure_train / actual_steps
        full_steps = steps_per_epoch * args.epochs
        est_pure_train = full_steps * sec_per_step
        val_per_epoch = pure_val / max(1, len(metrics.get("val_losses", [1])))
        est_val = val_per_epoch * args.epochs
        est_full_total = est_pure_train + est_val
        print(f"  Steps done      : {actual_steps}")
        print(f"  Speed (train)   : {sec_per_step:.2f}s/step")
        print(f"  Est. full train : {est_pure_train/3600:.1f}h (train) + {est_val/3600:.1f}h (val) = {est_full_total/3600:.1f}h")
        print(f"                    ({full_steps} steps × {args.epochs} epochs)")
    print(f"  Final train loss: {metrics['train_losses'][-1]:.6f}" if metrics["train_losses"] else "")
    if metrics["val_losses"]:
        print(f"  Best val loss   : {metrics['best_val_loss']:.6f}")
    print(f"  Checkpoints in : {save_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
