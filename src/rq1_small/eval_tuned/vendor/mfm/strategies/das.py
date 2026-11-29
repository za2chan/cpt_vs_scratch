"""
DAS (Difficulty-Aware Soft-masking) strategy for continual learning.

Difficulty-aware soft-masking of gradients during continual pretraining.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.strategies.base import BaseCLStrategy


class DASStrategy(BaseCLStrategy):
    """
    Difficulty-Aware Soft-masking (DAS) strategy.

    Key idea: Protect parameters that are important for previous domains
    by masking their gradients during training on new domains.

    Importance is computed by probing: training for a few steps and
    measuring gradient magnitudes.

    Args:
        model: PyTorch model
        config: Configuration dict with:
            - temperature: Soft-mask temperature (default: 1.0)
            - strength: Masking strength (default: 1.0)
            - probe_steps: Steps for importance probing (default: 10)
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, config)

        self.temperature = self.config.get("temperature", 1.0)
        self.strength = self.config.get("strength", 1.0)
        self.probe_steps = self.config.get("probe_steps", 10)

        # Initialize importance as zeros for all trainable parameters
        self.importance = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.importance[name] = torch.zeros_like(param).detach().cpu()

    def compute_importance(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """
        Compute importance using gradient probing.

        Trains for a few steps and accumulates gradient magnitudes.
        """
        print("DAS: Computing importance via gradient probing...")

        # Save current model state
        saved_state = copy.deepcopy(self.model.state_dict())
        accumulated_grads = {}
        probe_hooks = []

        # Register hooks to accumulate gradients
        def get_accumulator_hook(name: str):
            def hook(grad):
                with torch.no_grad():
                    if name not in accumulated_grads:
                        accumulated_grads[name] = torch.zeros_like(grad).cpu()
                    accumulated_grads[name] += grad.detach().cpu().abs()
                return grad
            return hook

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                probe_hooks.append(param.register_hook(get_accumulator_hook(name)))

        # Probe training
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-5)

        step = 0
        for batch in dataloader:
            if step >= self.probe_steps:
                break

            optimizer.zero_grad()

            # Handle different batch formats
            if isinstance(batch, (list, tuple)):
                if len(batch) == 2:
                    x, mask = batch
                    x = x.float().to(device)
                    mask = mask.to(device)
                    output = self.model(x_enc=x, input_mask=mask)
                    loss = criterion(output.reconstruction, x).mean()
                else:
                    x, y, mask, _ = batch
                    x = x.float().to(device)
                    y = y.float().to(device)
                    mask = mask.to(device)
                    output = self.model(x_enc=x, input_mask=mask)
                    loss = criterion(output.forecast, y).mean()
            else:
                x = batch.float().to(device)
                output = self.model(x)
                loss = criterion(output, x).mean()

            loss.backward()
            step += 1

        # Remove hooks
        for h in probe_hooks:
            h.remove()

        # Restore model state
        self.model.load_state_dict(saved_state)

        # Accumulate importance (max pooling)
        for name, grad_acc in accumulated_grads.items():
            if name in self.importance:
                self.importance[name] = torch.maximum(
                    self.importance[name],
                    grad_acc,
                )
            else:
                self.importance[name] = grad_acc

        summary = self.get_importance_summary()
        print(f"DAS: Importance computed - min: {summary['min']:.6f}, "
              f"max: {summary['max']:.6f}, mean: {summary['mean']:.6f}")

    def apply_masking(self) -> None:
        """Apply soft-masking to gradients."""
        # Masking is applied via hooks, so this is a no-op
        pass

    def _get_mask_hook(self, name: str) -> Callable:
        """
        Get soft-masking hook for a parameter.

        Mask formula:
        1. Standardize importance: z = (imp - mean) / std
        2. Soft-mask: soft = (tanh(z / temp) + 1) / 2
        3. Final mask: mask = 1 - (soft * strength)

        High importance -> low mask -> gradients preserved
        Low importance -> high mask -> gradients reduced
        """
        imp_cpu = self.importance[name]

        def hook(grad):
            with torch.no_grad():
                imp = imp_cpu.to(grad.device)

                # Standardize
                mean = imp.mean()
                std = imp.std() + 1e-8
                z = (imp - mean) / std

                # Soft-mask
                soft_mask = (torch.tanh(z / self.temperature) + 1) / 2

                # Final mask
                mask = 1.0 - (soft_mask * self.strength)

            return grad * mask

        return hook

    def register_hooks(self) -> List[Any]:
        """Register soft-masking hooks."""
        if not self.importance:
            return []

        self._hooks = []

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.importance:
                hook = param.register_hook(self._get_mask_hook(name))
                self._hooks.append(hook)

        print(f"DAS: Registered {len(self._hooks)} masking hooks")
        return self._hooks


class DASStrategyWithDecay(DASStrategy):
    """
    DAS with importance decay.

    Older domain importance is decayed to allow more plasticity
    for recent domains while still protecting very old knowledge.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, config)
        self.decay_factor = self.config.get("decay_factor", 0.9)
        self.domain_importance: List[Dict[str, torch.Tensor]] = []

    def compute_importance(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """Compute importance with decay."""
        # Compute current domain importance
        super().compute_importance(dataloader, criterion, device)

        # Store current importance
        current_imp = {k: v.clone() for k, v in self.importance.items()}
        self.domain_importance.append(current_imp)

        # Recompute accumulated importance with decay
        self.importance = {}
        for name in current_imp.keys():
            decayed = torch.zeros_like(current_imp[name])

            for i, domain_imp in enumerate(self.domain_importance):
                # Older domains get more decay
                age = len(self.domain_importance) - 1 - i
                decay = self.decay_factor ** age
                decayed = torch.maximum(decayed, domain_imp[name] * decay)

            self.importance[name] = decayed
