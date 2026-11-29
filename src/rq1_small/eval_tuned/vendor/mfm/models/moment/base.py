"""
MOMENT model backend — common logic (load, CL, pad, scheduler).
"""

from __future__ import annotations

import math
import time
import warnings
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.models.base import BaseBackend
from mfm.config import MFMConfig
from mfm.data.dataset import PretrainDataset

warnings.filterwarnings("ignore", category=FutureWarning)


def _convert_to_moment_format(
    seq_x: torch.Tensor,
    seq_y: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert dataset output to MOMENT format.

    Dataset returns: [batch, seq_len, n_features]
    MOMENT expects:  [batch, n_features, seq_len]
    """
    timeseries = seq_x.transpose(1, 2)
    forecast = seq_y.transpose(1, 2)
    batch_size, seq_len = seq_x.shape[0], seq_x.shape[1]
    input_mask = torch.ones(batch_size, seq_len)
    return timeseries, forecast, input_mask


class MOMENTBackend(BaseBackend):
    """MOMENT model backend — common functionality.

    Supports:
    - Loading pretrained weights (forecasting / reconstruction)
    - Task switching (reconstruction -> forecasting) with encoder preservation
    - Continual pretraining with reconstruction (strategy-agnostic)

    fine_tune, predict 관련 method는 anomaly_detection.py, classification.py, forecasting.py에 있는 inherited class에 담겨있음
    이곳에는 stage 2관련 method 또는 각 inherited class에서 공동으로 쓸 법한 method를 저장
    """

    def __init__(self, config: MFMConfig):
        super().__init__(config)
        self.model = None
        self._task_name = "forecasting"
        self._icm_module: Optional[nn.Module] = None
        self._icm_hook = None

    @property
    def backend_name(self) -> str:
        return "moment"

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def load_pretrained(self, task_name: str = "forecasting", **kwargs) -> None:
        # Check if we can preserve CL-pretrained encoder weights
        if (
            self.model is not None
            and self._task_name == "reconstruction"
            and task_name == "forecasting"
        ):
            self._switch_to_forecasting()
            return

        try:
            from momentfm import MOMENTPipeline
        except ImportError:
            raise ImportError(
                "momentfm is required. Install with: pip install momentfm"
            )

        model_name = self.config.model.moment_model_name
        self._task_name = task_name
        print(f"Loading MOMENT from {model_name} for {task_name}...")

        # Suppress "Only reconstruction head is pre-trained" warning from momentfm
        warnings.filterwarnings(
            "ignore",
            message="Only reconstruction head is pre-trained",
            category=UserWarning,
        )

        model_kwargs = {
            "task_name": task_name,
            "head_dropout": self.config.model.head_dropout,
            "weight_decay": self.config.training.weight_decay,
            "freeze_encoder": self.config.model.freeze_encoder,
            "freeze_embedder": self.config.model.freeze_embedder,
            "freeze_head": self.config.model.freeze_head,
        }
        if task_name == "forecasting":
            model_kwargs["forecast_horizon"] = self.config.data.pred_len
        elif task_name == "classification":
            n_channels = self.config.model.classification_n_channels
            n_classes = self.config.model.classification_num_classes
            if n_channels is None or n_classes is None:
                raise ValueError(
                    "classification_n_channels and classification_num_classes must be set "
                    "before loading MOMENT classification model."
                )
            model_kwargs["n_channels"] = int(n_channels)
            model_kwargs["num_class"] = int(n_classes)

        self.model = MOMENTPipeline.from_pretrained(
            model_name, model_kwargs=model_kwargs
        )
        self.model.init()

        # Replace head with MLP if configured
        if self.config.model.head_type == "mlp":
            self._replace_head_with_mlp(task_name)

        self.model = self.model.to(self.device)
        self._setup_icm()
        self._is_loaded = True
        print("MOMENT loaded successfully.")

    # ------------------------------------------------------------------
    # ICM (Infini-Channel Mixer)
    # ------------------------------------------------------------------

    def _setup_icm(self) -> None:
        """Initialize and register ICM if enabled in config."""
        self._icm_module = None
        self._icm_hook = None

        if not self.config.model.use_icm:
            return

        from mfm.models.moment.icm import ICMModule, ICMHook

        d_model = self.model.config.d_model

        if self.config.model.icm_n_heads is not None:
            n_heads = self.config.model.icm_n_heads
        else:
            t5_cfg = self.model.config.t5_config
            n_heads = t5_cfg.get("num_heads", 8) if isinstance(t5_cfg, dict) else 8

        n_layers = self.config.model.icm_n_layers

        self._icm_module = ICMModule(
            d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        ).to(self.device)

        if self.config.model.icm_init_beta != 0.0:
            for layer in self._icm_module.layers:
                layer.beta.data.fill_(self.config.model.icm_init_beta)

        self._icm_hook = ICMHook(self._icm_module)
        self._icm_hook.register(self.model.encoder)

        n_params = sum(p.numel() for p in self._icm_module.parameters())
        print(f"  ICM enabled: {n_layers} layer(s), {n_heads} heads, "
              f"d_model={d_model}, {n_params:,} parameters")

    def _set_icm_channels(self, n_channels: int) -> None:
        """Set the number of channels for the ICM hook before each forward pass."""
        if self._icm_hook is not None:
            self._icm_hook.n_channels = n_channels

    def _get_all_parameters(self) -> List[torch.nn.Parameter]:
        """Return all trainable parameters including ICM."""
        params = list(self.model.parameters())
        if self._icm_module is not None:
            params.extend(self._icm_module.parameters())
        return params

    def _build_optimizer_with_icm(
        self, base_lr: float, weight_decay: float,
    ) -> torch.optim.AdamW:
        """Build AdamW optimizer with separate ICM parameter group if needed."""
        if self._icm_module is not None:
            icm_lr = base_lr * self.config.model.icm_lr_multiplier
            param_groups = [
                {"params": list(self.model.parameters()), "lr": base_lr},
                {"params": list(self._icm_module.parameters()), "lr": icm_lr},
            ]
            return torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        return torch.optim.AdamW(
            self.model.parameters(), lr=base_lr, weight_decay=weight_decay,
        )

    def _switch_to_forecasting(self) -> None:
        """Switch from reconstruction to forecasting, preserving encoder + ICM weights."""
        print("Switching MOMENT from reconstruction -> forecasting (preserving encoder)...")

        encoder_state = {
            k: v.clone()
            for k, v in self.model.state_dict().items()
            if not k.startswith("head.")
        }
        print(f"  Saved {len(encoder_state)} encoder/embedder parameter tensors")

        # Save ICM state if it exists
        icm_state = None
        if self._icm_module is not None:
            icm_state = {k: v.clone() for k, v in self._icm_module.state_dict().items()}
            self._icm_hook.remove()

        try:
            from momentfm import MOMENTPipeline
        except ImportError:
            raise ImportError("momentfm is required.")

        model_name = self.config.model.moment_model_name
        self.model = MOMENTPipeline.from_pretrained(
            model_name,
            model_kwargs={
                "task_name": "forecasting",
                "forecast_horizon": self.config.data.pred_len,
                "head_dropout": self.config.model.head_dropout,
                "weight_decay": self.config.training.weight_decay,
                "freeze_encoder": self.config.model.freeze_encoder,
                "freeze_embedder": self.config.model.freeze_embedder,
                "freeze_head": self.config.model.freeze_head,
            },
        )
        self.model.init()

        missing, _ = self.model.load_state_dict(encoder_state, strict=False)
        print(f"  Restored encoder weights (new head params: {len(missing)})")

        if self.config.model.head_type == "mlp":
            self._replace_head_with_mlp("forecasting")

        self.model = self.model.to(self.device)
        self._task_name = "forecasting"

        # Re-setup ICM and restore weights
        self._setup_icm()
        if icm_state is not None and self._icm_module is not None:
            self._icm_module.load_state_dict(icm_state)
            print("  Restored ICM weights from reconstruction phase")

        print("  MOMENT forecasting model ready with CL-pretrained encoder.")

    def _replace_head_with_mlp(self, task_name: str) -> None:
        """Replace the default linear head with a 2-layer MLP head."""
        from mfm.models.moment.mlp_head import MLPClassificationHead, MLPForecastingHead

        dropout = self.config.model.head_dropout
        hidden_dim = self.config.model.head_hidden_dim

        if task_name == "classification":
            old_head = self.model.head
            in_features = old_head.linear.in_features
            n_classes = old_head.linear.out_features
            self.model.head = MLPClassificationHead(
                in_features, n_classes, hidden_dim=hidden_dim, head_dropout=dropout,
            )
            print(f"  Replaced classification head with MLP (in={in_features}, hidden={hidden_dim}, out={n_classes})")

        elif task_name == "forecasting":
            old_head = self.model.head
            in_features = old_head.linear.in_features
            forecast_horizon = old_head.linear.out_features
            self.model.head = MLPForecastingHead(
                in_features, forecast_horizon, hidden_dim=hidden_dim, head_dropout=dropout,
            )
            print(f"  Replaced forecasting head with MLP (in={in_features}, hidden={hidden_dim}, out={forecast_horizon})")

        if self.config.model.freeze_head:
            for param in self.model.head.parameters():
                param.requires_grad = False

    def get_model(self) -> nn.Module:
        return self.model

    def named_parameters(self) -> Iterator[Tuple[str, nn.Parameter]]:
        if self.model is not None:
            yield from self.model.named_parameters()
        if self._icm_module is not None:
            for name, param in self._icm_module.named_parameters():
                yield (f"icm.{name}", param)

    # ------------------------------------------------------------------
    # AMP helpers
    # ------------------------------------------------------------------

    def _resolve_amp(self) -> Tuple[bool, Optional[torch.dtype], Optional[torch.amp.GradScaler]]:
        """Resolve AMP settings from config.

        Returns:
            use_amp: Whether AMP is enabled.
            amp_dtype: torch.bfloat16, torch.float16, or None.
            scaler: GradScaler (only for fp16), or None.
        """
        use_amp = self.config.training.use_amp and self.device.type == "cuda"
        if not use_amp:
            return False, None, None

        amp_dtype_str = getattr(self.config.training, "amp_dtype", "fp16")
        if amp_dtype_str == "bf16" and torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, None  # bf16 doesn't need GradScaler
        else:
            return True, torch.float16, torch.amp.GradScaler("cuda")

    # ------------------------------------------------------------------
    # Continual pretraining step (no strategy logic)
    # ------------------------------------------------------------------

    def continual_pretrain_step(
        self,
        data: np.ndarray,
        num_steps: int,
        learning_rate: float,
        batch_size: int,
    ) -> Dict[str, Any]:
        """Train reconstruction on one dataset (strategy hooks are external).

        Returns dict with avg_loss, train_losses, val_losses (per-epoch).
        """
        if self.model is None:
            self.load_pretrained(task_name="reconstruction")

        # CRITICAL: Unfreeze all params for CL pretraining.
        # freeze_encoder=True is for fine-tuning only.
        unfrozen = 0
        for param in self.model.parameters():
            if not param.requires_grad:
                param.requires_grad = True
                unfrozen += 1
        if unfrozen > 0:
            print(f"  Unfroze {unfrozen} parameters for continual pretraining")

        # CRITICAL: Disable gradient checkpointing in T5 encoder.
        # Without this, encoder gradients are None and CL is useless.
        if hasattr(self.model, "encoder") and hasattr(
            self.model.encoder, "gradient_checkpointing"
        ):
            self.model.encoder.gradient_checkpointing = False
            print("  Disabled gradient checkpointing for CL pretraining")

        # Training settings
        pt_lr = self.config.training.moment_pt_learning_rate
        pt_wd = self.config.training.moment_pt_weight_decay
        pt_grad_clip = self.config.training.moment_pt_grad_clip

        optimizer = self._build_optimizer_with_icm(pt_lr, pt_wd)
        criterion = nn.MSELoss(reduction="none")

        # Split data into train (90%) / val (10%) for loss monitoring
        n_total = len(data)
        n_val = max(1, int(n_total * 0.1))
        n_train = n_total - n_val
        train_data = data[:n_train]
        val_data = data[n_train:]

        train_dataset = PretrainDataset(train_data, context_length=self.config.data.seq_len)
        val_dataset = PretrainDataset(val_data, context_length=self.config.data.seq_len)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

        self.model.train()

        total_epoch_iterations = len(train_loader) * self.config.training.pt_epochs
        max_iter = self.config.training.pt_max_iterations

        if max_iter > 0 and max_iter < total_epoch_iterations:
            use_iteration_limit = True
            max_steps = max_iter
            print(f"  Using max_iterations limit: {max_iter}")
        else:
            use_iteration_limit = False
            max_steps = total_epoch_iterations

        scheduler = self._create_pt_scheduler(optimizer, max_steps)

        use_amp, amp_dtype, scaler = self._resolve_amp()

        all_train_losses: List[float] = []
        all_val_losses: List[float] = []

        # Step-level tracking for loss curves
        step_train_losses: List[float] = []
        step_val_checkpoints: List[Tuple[int, float]] = []  # (step, val_loss)
        val_interval = max(1, max_steps // 20)  # ~20 val evals total
        global_step = 0

        def _eval_val() -> float:
            """Quick validation pass."""
            self.model.eval()
            vl = []
            with torch.no_grad():
                for vb_x, vb_mask in val_loader:
                    vb_x = vb_x.float().to(self.device)
                    vb_mask = vb_mask.long().to(self.device)
                    b2, c2, l2 = vb_x.shape

                    if self.config.model.use_icm and c2 > 1:
                        self._set_icm_channels(c2)
                        x_v = vb_x
                        m_v = vb_mask
                    else:
                        self._set_icm_channels(1)
                        x_v = vb_x.reshape(-1, 1, l2)
                        m_v = vb_mask.repeat_interleave(c2, dim=0)

                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        out = self.model(x_enc=x_v, input_mask=m_v, mask=None)
                        if self.config.model.use_icm and c2 > 1:
                            rec = out.reconstruction
                        else:
                            rec = out.reconstruction.reshape(b2, c2, l2)
                        vl.append(criterion(rec, vb_x).mean().item())
            self.model.train()
            return float(np.mean(vl)) if vl else 0.0

        for epoch in range(self.config.training.pt_epochs):
            # --- Training ---
            self.model.train()
            epoch_losses = []

            for batch_x, input_mask in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                if use_iteration_limit and global_step >= max_steps:
                    break

                optimizer.zero_grad()

                batch_x = batch_x.float().to(self.device)
                input_mask = input_mask.long().to(self.device)

                b, c, l = batch_x.shape

                if self.config.model.use_icm and c > 1:
                    # Multi-channel: keep channels for ICM cross-channel mixing
                    self._set_icm_channels(c)
                    x_enc = batch_x
                    mask_enc = input_mask
                else:
                    # Original: flatten channels into batch dimension
                    self._set_icm_channels(1)
                    x_enc = batch_x.reshape(-1, 1, l)
                    mask_enc = input_mask.repeat_interleave(c, dim=0)

                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    output = self.model(
                        x_enc=x_enc,
                        input_mask=mask_enc,
                        mask=None,
                    )
                    if self.config.model.use_icm and c > 1:
                        reconstruction = output.reconstruction
                    else:
                        reconstruction = output.reconstruction.reshape(b, c, l)
                    loss = criterion(reconstruction, batch_x).mean()

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self._get_all_parameters(), pt_grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._get_all_parameters(), pt_grad_clip)
                    optimizer.step()
                scheduler.step()

                step_loss = loss.item()
                epoch_losses.append(step_loss)
                step_train_losses.append(step_loss)
                global_step += 1

                # Periodic val evaluation for loss curve
                if global_step % val_interval == 0:
                    v = _eval_val()
                    step_val_checkpoints.append((global_step, v))

            avg_train = np.mean(epoch_losses) if epoch_losses else 0.0
            all_train_losses.append(float(avg_train))

            # End-of-epoch val
            avg_val = _eval_val()
            all_val_losses.append(float(avg_val))
            # Also record as a step-level checkpoint (avoid duplicate)
            if not step_val_checkpoints or step_val_checkpoints[-1][0] != global_step:
                step_val_checkpoints.append((global_step, avg_val))

            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"  Epoch {epoch+1}: Train Loss = {avg_train:.6f}, "
                f"Val Loss = {avg_val:.6f}, LR = {current_lr:.2e}"
            )

            if use_iteration_limit and global_step >= max_steps:
                print(f"  Reached max_iterations ({max_steps}). Stopping.")
                break

        avg_loss = float(np.mean(all_train_losses)) if all_train_losses else 0.0
        return {
            "avg_loss": avg_loss,
            "train_losses": all_train_losses,
            "val_losses": all_val_losses,
            "step_train_losses": step_train_losses,
            "step_val_checkpoints": step_val_checkpoints,
        }

    # ------------------------------------------------------------------
    # Joint pretraining (full random shuffle, masked patch prediction)
    # ------------------------------------------------------------------

    def joint_pretrain(
        self,
        train_loader: "torch.utils.data.DataLoader",
        val_loader: Optional["torch.utils.data.DataLoader"] = None,
        joint_cfg: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Joint pretraining on all domains simultaneously (random shuffle).

        Uses Masked Time-Series Modeling (MTSM):
          - Random patch masking (30% by default).
          - MSE loss on masked positions only.
          - Per-series RevIN-style normalization before loss computation.

        This is the OPPOSITE of sequential continual_pretrain():
          - No catastrophic-forgetting protection.
          - All windows from all domains are shuffled together.
          - Full parameter updates (no gradient masking).

        Args:
            train_loader : DataLoader returning (series [B,1,T], mask [B,T]).
            val_loader   : Optional validation DataLoader (same format).
            joint_cfg    : JointPretrainingConfig (from mfm.config).
                           If None, uses hardcoded defaults.

        Returns:
            Dict with keys: avg_loss, train_losses, val_losses,
                            step_train_losses, best_val_loss.
        """
        from mfm.utils.masking import PatchMasking, MaskedMSELoss
        from mfm.utils.optimizers import (
            create_optimizer,
            create_muon_adamw_optimizer,
            create_schedulefree_optimizer,
            create_soap_optimizer,
            create_scheduler,
            GradientAccumulator,
            ScheduleFreeAdamW,
        )

        # ── Load model if not yet loaded ───────────────────────────────
        if self.model is None:
            self.load_pretrained(task_name="reconstruction")

        # Unfreeze all params for joint pretraining
        unfrozen = 0
        for param in self.model.parameters():
            if not param.requires_grad:
                param.requires_grad = True
                unfrozen += 1
        if unfrozen > 0:
            print(f"  Unfroze {unfrozen} parameters for joint pretraining")

        # Gradient checkpointing: enable if requested (saves memory, as in MOMENT paper),
        # otherwise disable (safer — avoids potential None-gradient issues with some T5 versions).
        if hasattr(self.model, "encoder") and hasattr(
            self.model.encoder, "gradient_checkpointing"
        ):
            use_gc = getattr(joint_cfg, "gradient_checkpointing", False)
            self.model.encoder.gradient_checkpointing = use_gc
            status = "Enabled" if use_gc else "Disabled"
            print(f"  {status} gradient checkpointing for joint pretraining")

        # ── Resolve config ─────────────────────────────────────────────
        if joint_cfg is None:
            # Fallback defaults (match JointPretrainingConfig)
            class _Defaults:
                optimizer = "adamw"; lr = 1e-5; weight_decay = 0.01
                muon_lr = 3e-4; soap_precond_freq = 10; soap_max_precond_dim = 10000
                lr_schedule = "constant"; warmup_ratio = 0.02; eta_min_ratio = 0.1
                epochs = 10; gradient_clip = 1.0; accumulation_steps = 1
                max_steps = -1; log_interval = 100; use_amp = False; amp_dtype = "bf16"
                mask_ratio = 0.3; patch_len = 8; disable_tqdm = False
            joint_cfg = _Defaults()

        # ── Masking + loss ─────────────────────────────────────────────
        masking = PatchMasking(
            patch_len=joint_cfg.patch_len,
            mask_ratio=joint_cfg.mask_ratio,
        )
        criterion = MaskedMSELoss()

        # ── Optimizer ──────────────────────────────────────────────────
        opt_name = joint_cfg.optimizer
        if opt_name == "muon_adamw":
            optimizer = create_muon_adamw_optimizer(
                self.model,
                muon_lr=joint_cfg.muon_lr,
                adamw_lr=joint_cfg.lr,
                weight_decay=joint_cfg.weight_decay,
            )
        elif opt_name == "schedulefree":
            optimizer = create_schedulefree_optimizer(
                self.model, lr=joint_cfg.lr, weight_decay=joint_cfg.weight_decay,
            )
            optimizer.train()
        elif opt_name == "soap":
            optimizer = create_soap_optimizer(
                self.model, lr=joint_cfg.lr, weight_decay=joint_cfg.weight_decay,
                precondition_frequency=joint_cfg.soap_precond_freq,
                max_precond_dim=joint_cfg.soap_max_precond_dim,
            )
        else:
            optimizer = create_optimizer(
                self.model, lr=joint_cfg.lr, weight_decay=joint_cfg.weight_decay,
            )

        # Add ICM parameters to optimizer if enabled
        if self._icm_module is not None:
            icm_lr = joint_cfg.lr * self.config.model.icm_lr_multiplier
            optimizer.add_param_group({
                "params": list(self._icm_module.parameters()),
                "lr": icm_lr,
            })

        # ── LR scheduler ───────────────────────────────────────────────
        accum_steps = max(1, joint_cfg.accumulation_steps)
        steps_per_epoch = len(train_loader) // accum_steps
        total_steps = joint_cfg.epochs * steps_per_epoch
        if joint_cfg.max_steps > 0:
            total_steps = min(total_steps, joint_cfg.max_steps)

        scheduler = create_scheduler(
            optimizer,
            lr_schedule=joint_cfg.lr_schedule,
            total_steps=total_steps,
            warmup_ratio=joint_cfg.warmup_ratio,
            eta_min_ratio=joint_cfg.eta_min_ratio,
            base_lr=joint_cfg.lr,
        )

        # ── Gradient accumulation ──────────────────────────────────────
        accumulator = GradientAccumulator(accum_steps) if accum_steps > 1 else None

        # ── AMP ────────────────────────────────────────────────────────
        use_amp_flag = joint_cfg.use_amp and self.device.type == "cuda"
        amp_dtype = None
        scaler = None
        if use_amp_flag:
            if joint_cfg.amp_dtype == "bf16" and torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
            else:
                amp_dtype = torch.float16
                scaler = torch.amp.GradScaler("cuda")

        # ── Training helpers ───────────────────────────────────────────
        def _series_norm_stats(x, input_mask):
            """Per-series mean/std over valid timepoints. Returns [N,1,1] each."""
            w = input_mask.unsqueeze(1).float()
            n = w.sum(dim=-1, keepdim=True).clamp(min=1.0)
            mean = (x * w).sum(dim=-1, keepdim=True) / n
            var = ((x - mean).pow(2) * w).sum(dim=-1, keepdim=True) / n
            std = var.sqrt().clamp(min=1e-8)
            return mean, std

        def _train_step(context, input_mask, global_step):
            context = context.float().to(self.device)
            input_mask = input_mask.long().to(self.device)
            batch_size, n_ch, seq_len = context.shape
            self._set_icm_channels(n_ch)

            # RevIN: normalize input before feeding to model.
            # Model sees ~N(0,1) signals → reconstruction loss is always O(1)
            # regardless of the original signal scale.
            norm_mean, norm_std = _series_norm_stats(context, input_mask)
            context_norm = (context - norm_mean) / norm_std

            patch_mask = masking.generate_mask(seq_len, batch_size, self.device)
            seq_mask = masking.expand_mask_to_seq(patch_mask, seq_len)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                output = self.model(
                    x_enc=context_norm,
                    input_mask=input_mask,
                    mask=seq_mask,
                )
                reconstruction = output.reconstruction  # [B, 1, T]

            norm_mean, norm_std = _series_norm_stats(context, input_mask)
            high_var = norm_std.squeeze(2).squeeze(1) >= 1.0
            seq_mask_norm = seq_mask.clone()
            if not high_var.all():
                seq_mask_norm[~high_var] = 0

            pred_norm = (reconstruction.float() - norm_mean) / norm_std.clamp(min=1.0)
            tgt_norm = (context.float() - norm_mean) / norm_std.clamp(min=1.0)

            loss = criterion(pred_norm, tgt_norm, seq_mask_norm.unsqueeze(1))

            if accumulator is not None:
                loss = accumulator.scale_loss(loss)

            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad()
                return None

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            should_step = accumulator is None or accumulator.should_step()
            if should_step:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self._get_all_parameters(), joint_cfg.gradient_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self._get_all_parameters(), joint_cfg.gradient_clip)
                    optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad()

            return loss.item() * accum_steps

        def _eval_val():
            if val_loader is None:
                return None
            self.model.eval()
            losses = []
            with torch.no_grad():
                for ctx, msk in val_loader:
                    ctx = ctx.float().to(self.device)
                    msk = msk.long().to(self.device)
                    _, n_ch_v, seq_len = ctx.shape
                    self._set_icm_channels(n_ch_v)
                    pm = masking.generate_mask(seq_len, ctx.shape[0], self.device)
                    sm = masking.expand_mask_to_seq(pm, seq_len)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                        out = self.model(x_enc=ctx, input_mask=msk, mask=sm)
                    nm, ns = _series_norm_stats(ctx, msk)
                    p = (out.reconstruction.float() - nm) / ns.clamp(min=1.0)
                    t = (ctx.float() - nm) / ns.clamp(min=1.0)
                    loss_val = criterion(p, t, sm.unsqueeze(1)).item()
                    if math.isfinite(loss_val):
                        losses.append(loss_val)
            self.model.train()
            return float(np.mean(losses)) if losses else float("nan")

        # ── Training loop ──────────────────────────────────────────────
        self.model.train()
        all_train_losses: List[float] = []
        all_val_losses: List[float] = []
        step_train_losses: List[float] = []
        best_val_loss = float("inf")
        global_step = 0
        pure_train_time = 0.0
        pure_val_time = 0.0

        for epoch in range(joint_cfg.epochs):
            epoch_losses: List[float] = []
            nan_count = 0
            total_count = 0

            train_epoch_start = time.time()
            for batch_idx, (context, input_mask) in enumerate(
                tqdm(train_loader, desc=f"Epoch {epoch+1}", disable=joint_cfg.disable_tqdm)
            ):
                if joint_cfg.max_steps > 0 and global_step >= joint_cfg.max_steps:
                    break

                total_count += 1
                batch_loss = _train_step(context, input_mask, global_step)
                if batch_loss is not None:
                    epoch_losses.append(batch_loss)
                    step_train_losses.append(batch_loss)
                else:
                    nan_count += 1

                should_count = accumulator is None or (batch_idx + 1) % accum_steps == 0
                if should_count:
                    global_step += 1

                if global_step > 0 and global_step % joint_cfg.log_interval == 0:
                    avg = np.mean(epoch_losses) if epoch_losses else 0.0
                    nan_pct = 100.0 * nan_count / total_count if total_count > 0 else 0.0
                    tqdm.write(f"  Step {global_step}: avg_loss={avg:.6f}  "
                               f"NaN={nan_count}/{total_count} ({nan_pct:.1f}%)")
            pure_train_time += time.time() - train_epoch_start

            nan_pct_epoch = 100.0 * nan_count / total_count if total_count > 0 else 0.0
            tqdm.write(f"  Epoch {epoch+1} summary: NaN/Inf steps = {nan_count}/{total_count} ({nan_pct_epoch:.1f}%)")

            avg_train = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            all_train_losses.append(avg_train)

            val_start = time.time()
            avg_val = _eval_val()
            pure_val_time += time.time() - val_start
            if avg_val is not None:
                all_val_losses.append(avg_val)
                if math.isfinite(avg_val) and avg_val < best_val_loss:
                    best_val_loss = avg_val

            current_lr = optimizer.param_groups[0]["lr"]
            val_str = f", Val={avg_val:.6f}" if avg_val is not None else ""
            tqdm.write(f"  Epoch {epoch+1}: Train={avg_train:.6f}{val_str}, LR={current_lr:.2e}")

            if joint_cfg.max_steps > 0 and global_step >= joint_cfg.max_steps:
                tqdm.write(f"  Reached max_steps ({joint_cfg.max_steps}). Stopping.")
                break

        # ScheduleFree: switch to eval mode to expose Polyak-averaged params
        if isinstance(optimizer, ScheduleFreeAdamW):
            optimizer.eval()

        return {
            "avg_loss": float(np.mean(all_train_losses)) if all_train_losses else 0.0,
            "train_losses": all_train_losses,
            "val_losses": all_val_losses,
            "step_train_losses": step_train_losses,
            "best_val_loss": best_val_loss,
            "pure_train_time": pure_train_time,
            "pure_val_time": pure_val_time,
            "global_step": global_step,
        }

    # ------------------------------------------------------------------
    # Backend-specific pretraining config
    # ------------------------------------------------------------------

    def _get_pt_batch_size(self) -> int:
        return self.config.training.moment_pt_batch_size

    def _get_pt_lr(self) -> float:
        return self.config.training.moment_pt_learning_rate

    def _compute_num_steps(self, data: np.ndarray, batch_size: int) -> int:
        ds = PretrainDataset(data, context_length=self.config.data.seq_len)
        total = (len(ds) // batch_size) * self.config.training.pt_epochs
        max_iter = self.config.training.pt_max_iterations
        if max_iter > 0 and max_iter < total:
            return max_iter
        return total

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _pad_to_seq_len(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        seq_len: int = 512,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pad or truncate to expected sequence length.

        MOMENT's forecasting head is initialized for seq_len=512 (64 patches).
        Shorter sequences must be left-padded to 512 with input_mask=0.
        """
        b, c, l = x.shape
        if l == seq_len:
            return x, mask
        if l > seq_len:
            return x[..., -seq_len:], mask[..., -seq_len:]

        pad = seq_len - l
        x_pad = torch.zeros((b, c, pad), device=x.device, dtype=x.dtype)
        m_pad = torch.zeros((b, pad), device=mask.device, dtype=torch.long)
        return torch.cat([x_pad, x], dim=-1), torch.cat([m_pad, mask], dim=-1)

    def _create_pt_scheduler(
        self, optimizer: torch.optim.Optimizer, total_steps: int
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """LinearWarmup + CosineAnnealing LR scheduler for MOMENT pretraining."""
        warmup_steps = self.config.training.moment_pt_warmup_steps
        warmup_lr = self.config.training.moment_pt_warmup_lr
        base_lr = self.config.training.moment_pt_learning_rate
        min_lr = self.config.training.moment_pt_min_lr

        def lr_lambda(step):
            if step < warmup_steps:
                return (
                    warmup_lr / base_lr
                    + (1.0 - warmup_lr / base_lr) * step / warmup_steps
                )
            else:
                progress = (step - warmup_steps) / max(
                    1, total_steps - warmup_steps
                )
                cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                return max(min_lr / base_lr, cosine_decay)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
