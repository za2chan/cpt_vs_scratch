"""
Optimizer utilities for MOMENT joint pretraining.

Provides:
    create_optimizer            : AdamW with no-decay groups (bias / LayerNorm).
    Muon                        : Momentum + Newton-Schulz Orthogonalizer (2-D params).
    CombinedOptimizer           : Multi-optimizer wrapper with unified step/zero_grad.
    create_muon_adamw_optimizer : Muon (2-D) + AdamW (1-D) hybrid factory.
    ScheduleFreeAdamW           : Schedule-free AdamW (Defazio et al. 2024).
    create_schedulefree_optimizer
    create_soap_optimizer       : SOAP (Shampoo as Adam Preconditioner).
    create_scheduler            : LR schedule factory (constant / cosine / cosine_warmup).
    GradientAccumulator         : Helper for gradient accumulation.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Standard AdamW
# ─────────────────────────────────────────────────────────────────────────────

def create_optimizer(
    model: nn.Module,
    lr: float = 1e-5,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.999),
) -> torch.optim.AdamW:
    """
    Create AdamW optimizer with separate no-decay group for biases / LayerNorms.

    Args:
        model        : Model whose parameters are optimized.
        lr           : Learning rate.
        weight_decay : Weight decay for non-bias / non-norm parameters.
        betas        : Adam (β1, β2) coefficients.

    Returns:
        AdamW optimizer.
    """
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]

    grouped = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": 0.0,
        },
    ]
    return torch.optim.AdamW(grouped, lr=lr, betas=betas)


# ─────────────────────────────────────────────────────────────────────────────
# Muon  (Momentum + Newton-Schulz Orthogonalizer)
# Reference: https://github.com/KellerJordan/modded-nanogpt
# ─────────────────────────────────────────────────────────────────────────────

def _zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Newton-Schulz iteration: G → U with orthonormal rows/columns."""
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() / (G.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """
    Muon — Momentum Orthogonalizer.

    Applies Nesterov momentum then orthogonalizes the update via Newton-Schulz.
    Designed for 2-D weight matrices (Linear, Embedding).
    For 1-D parameters use AdamW via create_muon_adamw_optimizer().

    Args:
        params    : 2-D parameters only.
        lr        : Learning rate (typical CPT range: 1e-4 – 1e-3).
        momentum  : Nesterov momentum coefficient (default 0.95).
        nesterov  : Use Nesterov update (recommended, default True).
        ns_steps  : Newton-Schulz iteration count (5 is sufficient).
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.data
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf.clone()

                orig_shape = update.shape
                u_2d = update.view(update.size(0), -1)
                u_orth = _zeropower_via_newtonschulz5(u_2d, steps=ns_steps)
                scale = (max(u_2d.size(0), u_2d.size(1)) ** 0.5)
                u_orth = u_orth.view(orig_shape) * scale
                p.data.add_(u_orth, alpha=-lr)

        return loss


# ─────────────────────────────────────────────────────────────────────────────
# CombinedOptimizer
# ─────────────────────────────────────────────────────────────────────────────

class CombinedOptimizer:
    """
    Wraps multiple optimizers behind a single step / zero_grad interface.

    param_groups delegates to the first optimizer (used for LR logging).
    state_dict / load_state_dict accept / return a list of dicts.
    """

    def __init__(self, *optimizers: torch.optim.Optimizer):
        self.optimizers = list(optimizers)

    @property
    def param_groups(self):
        return self.optimizers[0].param_groups

    def step(self, closure=None):
        for opt in self.optimizers:
            opt.step(closure)

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states):
        for opt, state in zip(self.optimizers, states):
            opt.load_state_dict(state)

    def unscale_(self, scaler):
        for opt in self.optimizers:
            scaler.unscale_(opt)

    def scaler_step(self, scaler):
        for opt in self.optimizers:
            scaler.step(opt)


def create_muon_adamw_optimizer(
    model: nn.Module,
    muon_lr: float = 3e-4,
    adamw_lr: float = 1e-5,
    weight_decay: float = 0.01,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
) -> CombinedOptimizer:
    """
    Create Muon + AdamW hybrid optimizer.

    Parameter split:
      Muon  : requires_grad params with ndim >= 2, not LayerNorm/bias.
      AdamW : bias, LayerNorm.weight, and any remaining 1-D params.

    Args:
        muon_lr       : LR for 2-D weight matrices (typical: 1e-4 – 1e-3).
        adamw_lr      : LR for 1-D params.
        weight_decay  : Applied to weight matrices.
        muon_momentum : Nesterov momentum for Muon.
        muon_ns_steps : Newton-Schulz iteration steps.

    Returns:
        CombinedOptimizer(Muon, AdamW).
    """
    no_decay_names = ["bias", "LayerNorm.weight", "layer_norm.weight"]

    muon_params: List[nn.Parameter] = []
    adamw_decay: List[nn.Parameter] = []
    adamw_nodecay: List[nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = any(nd in name for nd in no_decay_names)
        if param.ndim >= 2 and not is_no_decay:
            muon_params.append(param)
        elif is_no_decay or param.ndim < 2:
            adamw_nodecay.append(param)
        else:
            adamw_decay.append(param)

    muon_opt = Muon(muon_params, lr=muon_lr, momentum=muon_momentum, ns_steps=muon_ns_steps)
    adamw_opt = torch.optim.AdamW(
        [
            {"params": adamw_decay,   "weight_decay": weight_decay},
            {"params": adamw_nodecay, "weight_decay": 0.0},
        ],
        lr=adamw_lr,
    )

    n_muon = sum(p.numel() for p in muon_params)
    n_adamw = sum(p.numel() for pg in [adamw_decay, adamw_nodecay] for p in pg)
    print(f"Muon+AdamW split: Muon {n_muon/1e6:.2f}M params, AdamW {n_adamw/1e6:.2f}M params")

    return CombinedOptimizer(muon_opt, adamw_opt)


# ─────────────────────────────────────────────────────────────────────────────
# ScheduleFree AdamW  (Defazio et al. 2024)
# Reference: https://arxiv.org/abs/2405.15682
# ─────────────────────────────────────────────────────────────────────────────

class ScheduleFreeAdamW(torch.optim.Optimizer):
    """
    ScheduleFree AdamW — no LR schedule required.

    Maintains z (gradient sequence) and x (Polyak average).
    Model params are kept at y = β1·x + (1-β1)·z during training.

    Usage:
        optimizer.train()   # set params to y before training epoch
        optimizer.eval()    # set params to x before validation
        optimizer.train()   # resume training after validation

    Args:
        lr             : Base learning rate (constant).
        betas          : (β1, β2) — β1 controls y interpolation; β2 is Adam v decay.
        eps            : Adam epsilon.
        weight_decay   : Decoupled weight decay applied to z.
        warmup_steps   : Linear LR warmup from 0 → lr.
        weight_lr_power: Exponent for lr-weighted Polyak average (default 2.0).
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        warmup_steps: int = 0,
        weight_lr_power: float = 2.0,
    ):
        defaults = dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            warmup_steps=warmup_steps, weight_lr_power=weight_lr_power,
        )
        super().__init__(params, defaults)
        self._sf_mode = "train"

    def train(self, mode: bool = True):
        if mode and self._sf_mode != "train":
            for group in self.param_groups:
                beta1 = group["betas"][0]
                for p in group["params"]:
                    state = self.state[p]
                    if "x" not in state:
                        continue
                    p.data.lerp_(state["z"], 1.0 - beta1)
            self._sf_mode = "train"
        elif not mode:
            self.eval()
        return self

    def eval(self):
        if self._sf_mode != "eval":
            for group in self.param_groups:
                for p in group["params"]:
                    state = self.state[p]
                    if "x" not in state:
                        continue
                    p.data.copy_(state["x"])
            self._sf_mode = "eval"
        return self

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            warmup_steps = group["warmup_steps"]
            wlr_power = group["weight_lr_power"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["z"] = p.data.clone()
                    state["x"] = p.data.clone()
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["weight_sum"] = 0.0

                state["step"] += 1
                t = state["step"]
                z = state["z"]
                x = state["x"]
                v = state["exp_avg_sq"]

                sched = min(t, warmup_steps) / warmup_steps if warmup_steps > 0 else 1.0
                eff_lr = lr * sched

                if wd != 0.0:
                    z.mul_(1.0 - eff_lr * wd)

                v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                bias_c2 = 1.0 - beta2 ** t
                denom = (v / bias_c2).sqrt_().add_(eps)
                z.addcdiv_(grad, denom, value=-eff_lr)

                ck = eff_lr ** wlr_power
                state["weight_sum"] += ck
                x.lerp_(z, ck / state["weight_sum"])

                p.data.copy_(x)
                p.data.lerp_(z, 1.0 - beta1)

        return loss


def create_schedulefree_optimizer(
    model: nn.Module,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 0,
    weight_lr_power: float = 2.0,
) -> ScheduleFreeAdamW:
    """
    Create ScheduleFree AdamW with no-decay group for biases / norms.

    Args:
        lr             : Constant learning rate.
        weight_decay   : Applied to weight matrices only.
        warmup_steps   : Linear warmup from 0 → lr (0 = no warmup).
        weight_lr_power: Polyak-average LR weighting exponent.
    """
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    grouped = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": 0.0,
        },
    ]
    return ScheduleFreeAdamW(
        grouped, lr=lr, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=weight_decay, warmup_steps=warmup_steps,
        weight_lr_power=weight_lr_power,
    )


# ─────────────────────────────────────────────────────────────────────────────
# SOAP  (Shampoo as Adam Preconditioner)
# ─────────────────────────────────────────────────────────────────────────────

def create_soap_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    betas: Tuple[float, float] = (0.95, 0.95),
    weight_decay: float = 0.01,
    precondition_frequency: int = 10,
    max_precond_dim: int = 10000,
):
    """
    Create SOAP optimizer (Shampoo as Adam Preconditioner).
    Paper: https://arxiv.org/abs/2409.11321

    Requires mfm/utils/soap.py (SOAP class) to be importable.

    Args:
        lr                    : Learning rate (~10x higher than AdamW works well).
        betas                 : (β1, β2) — paper default (0.95, 0.95).
        weight_decay          : Applied to weight matrices; biases/norms exempt.
        precondition_frequency: Steps between eigenbasis updates.
        max_precond_dim       : Layers with dim > this fall back to Adam.
    """
    from mfm.utils.soap import SOAP

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    grouped = [
        {
            "params": [p for n, p in model.named_parameters()
                       if not any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if any(nd in n for nd in no_decay) and p.requires_grad],
            "weight_decay": 0.0,
        },
    ]
    return SOAP(
        grouped, lr=lr, betas=betas, weight_decay=weight_decay,
        precondition_frequency=precondition_frequency,
        max_precond_dim=max_precond_dim,
    )


# ─────────────────────────────────────────────────────────────────────────────
# LR Scheduler factory
# ─────────────────────────────────────────────────────────────────────────────

def create_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_schedule: str,
    total_steps: int,
    warmup_ratio: float = 0.02,
    eta_min_ratio: float = 0.1,
    base_lr: float = 1e-5,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """
    Create a per-step LR scheduler.

    Args:
        lr_schedule  : 'constant' | 'cosine' | 'cosine_warmup'.
        total_steps  : Total optimizer steps across all epochs.
        warmup_ratio : Fraction of total_steps for linear warmup (cosine_warmup only).
        eta_min_ratio: eta_min = base_lr * eta_min_ratio at end of cosine decay.
        base_lr      : Peak learning rate (used to compute eta_min).

    Returns:
        Scheduler instance, or None for 'constant'.
    """
    if lr_schedule == "constant":
        return None

    eta_min = base_lr * eta_min_ratio

    if lr_schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=eta_min
        )

    if lr_schedule == "cosine_warmup":
        from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
        warmup_steps = max(1, int(total_steps * warmup_ratio))
        cosine_steps = max(1, total_steps - warmup_steps)
        warmup = LinearLR(optimizer, start_factor=1e-2, end_factor=1.0, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(optimizer, T_max=cosine_steps, eta_min=eta_min)
        return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])

    raise ValueError(f"lr_schedule must be 'constant', 'cosine', or 'cosine_warmup', got '{lr_schedule}'")


# ─────────────────────────────────────────────────────────────────────────────
# Gradient accumulation helper
# ─────────────────────────────────────────────────────────────────────────────

class GradientAccumulator:
    """
    Helper for gradient accumulation.

    Simulates a larger effective batch size when GPU memory is limited.

    Args:
        accumulation_steps : Number of micro-batches before each optimizer step.
    """

    def __init__(self, accumulation_steps: int = 1):
        self.accumulation_steps = accumulation_steps
        self.step_count = 0

    def should_step(self) -> bool:
        self.step_count += 1
        return self.step_count % self.accumulation_steps == 0

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        return loss / self.accumulation_steps

    def reset(self) -> None:
        self.step_count = 0
