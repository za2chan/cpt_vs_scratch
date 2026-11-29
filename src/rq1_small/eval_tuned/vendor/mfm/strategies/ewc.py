"""
EWC (Elastic Weight Consolidation) strategy for continual learning.

Adds a regularization term to the loss function that penalizes changes
to important parameters.
"""

from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.strategies.base import BaseCLStrategy


class EWCStrategy(BaseCLStrategy):
    """
    Elastic Weight Consolidation (EWC) strategy.

    Instead of masking gradients, EWC adds a penalty term to the loss:
    L_total = L_task + (lambda/2) * sum_i F_i * (theta_i - theta_i*)^2

    Where:
    - F_i is the Fisher Information for parameter i
    - theta_i is the current parameter value
    - theta_i* is the optimal value after previous task
    - lambda is the regularization strength

    Args:
        model: PyTorch model
        config: Configuration dict with:
            - ewc_lambda: Regularization strength (default: 5000)
            - max_samples: Max samples for Fisher computation
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, config)

        self.ewc_lambda = self.config.get("ewc_lambda", 5000.0)
        self.max_samples = self.config.get("max_samples", 1000)

        # Store optimal parameters and Fisher for each domain
        self.saved_params: List[Dict[str, torch.Tensor]] = []
        self.saved_fisher: List[Dict[str, torch.Tensor]] = []

    def compute_importance(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """
        Compute Fisher Information for current domain.

        Fisher is approximated as the diagonal of the empirical Fisher:
        F_i = E[(dL/d0_i)^2]
        """
        print("EWC: Computing Fisher Information...")

        # Save current optimal parameters
        optimal_params = {
            name: param.detach().clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        # Compute Fisher Information
        fisher = {
            name: torch.zeros_like(param)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        self.model.eval()
        samples = 0

        for batch in tqdm(dataloader, desc="Computing Fisher"):
            if samples >= self.max_samples:
                break

            self.model.zero_grad()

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

            # Accumulate squared gradients
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher[name] += param.grad.detach() ** 2

            samples += x.size(0)

        # Average
        for name in fisher:
            fisher[name] /= samples

        # Store
        self.saved_params.append({k: v.cpu() for k, v in optimal_params.items()})
        self.saved_fisher.append({k: v.cpu() for k, v in fisher.items()})

        # Also update base importance dict for compatibility
        self.importance = fisher

        summary = self.get_importance_summary()
        print(f"EWC: Fisher computed - mean: {summary['mean']:.6f}")

    def compute_ewc_loss(self) -> torch.Tensor:
        """
        Compute EWC regularization loss.

        Call this in your training loop and add to task loss.

        Returns:
            EWC penalty term
        """
        if not self.saved_params:
            return torch.tensor(0.0)

        loss = torch.tensor(0.0).to(next(self.model.parameters()).device)

        for params, fisher in zip(self.saved_params, self.saved_fisher):
            for name, param in self.model.named_parameters():
                if name in params and name in fisher:
                    optimal = params[name].to(param.device)
                    f = fisher[name].to(param.device)
                    loss += (f * (param - optimal) ** 2).sum()

        return (self.ewc_lambda / 2) * loss

    def apply_masking(self) -> None:
        """EWC doesn't use gradient masking - it uses loss regularization."""
        pass

    def _get_mask_hook(self, name: str) -> Callable:
        """EWC doesn't use gradient hooks."""
        def identity_hook(grad):
            return grad
        return identity_hook

    def get_regularization_callback(self) -> Callable:
        """
        Get a callback function that adds EWC loss to task loss.

        Usage:
            ewc_callback = strategy.get_regularization_callback()

            # In training loop:
            task_loss = criterion(output, target)
            total_loss = ewc_callback(task_loss)
            total_loss.backward()

        Returns:
            Callback function
        """
        def add_ewc_loss(task_loss: torch.Tensor) -> torch.Tensor:
            ewc_loss = self.compute_ewc_loss()
            return task_loss + ewc_loss

        return add_ewc_loss


class OnlineEWCStrategy(EWCStrategy):
    """
    Online EWC variant that maintains a running estimate of Fisher.

    Instead of storing Fisher for each task separately, maintains
    a single accumulated Fisher using exponential moving average.

    More memory-efficient for many tasks.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, config)

        self.gamma = self.config.get("gamma", 0.95)  # Decay factor
        self.accumulated_fisher: Dict[str, torch.Tensor] = {}
        self.accumulated_params: Optional[Dict[str, torch.Tensor]] = None

    def compute_importance(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """Compute and accumulate Fisher with decay."""
        print("Online EWC: Computing and accumulating Fisher...")

        # Save current optimal parameters
        current_params = {
            name: param.detach().clone().cpu()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        # Compute current Fisher
        current_fisher = {
            name: torch.zeros_like(param)
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        self.model.eval()
        samples = 0

        for batch in tqdm(dataloader, desc="Computing Fisher"):
            if samples >= self.max_samples:
                break

            self.model.zero_grad()

            if isinstance(batch, (list, tuple)):
                x = batch[0].float().to(device)
                output = self.model(x)
                if hasattr(output, 'reconstruction'):
                    loss = criterion(output.reconstruction, x).mean()
                else:
                    loss = criterion(output, x).mean()
            else:
                x = batch.float().to(device)
                output = self.model(x)
                loss = criterion(output, x).mean()

            loss.backward()

            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    current_fisher[name] += param.grad.detach() ** 2

            samples += x.size(0)

        # Average
        for name in current_fisher:
            current_fisher[name] /= samples
            current_fisher[name] = current_fisher[name].cpu()

        # Accumulate with decay
        if not self.accumulated_fisher:
            self.accumulated_fisher = current_fisher
            self.accumulated_params = current_params
        else:
            for name in self.accumulated_fisher:
                # Decay old Fisher
                self.accumulated_fisher[name] *= self.gamma
                # Add new Fisher
                self.accumulated_fisher[name] += current_fisher[name]

            # Update reference parameters
            self.accumulated_params = current_params

        self.importance = {k: v.clone() for k, v in self.accumulated_fisher.items()}

    def compute_ewc_loss(self) -> torch.Tensor:
        """Compute Online EWC loss."""
        if self.accumulated_params is None:
            return torch.tensor(0.0)

        loss = torch.tensor(0.0).to(next(self.model.parameters()).device)

        for name, param in self.model.named_parameters():
            if name in self.accumulated_params and name in self.accumulated_fisher:
                optimal = self.accumulated_params[name].to(param.device)
                f = self.accumulated_fisher[name].to(param.device)
                loss += (f * (param - optimal) ** 2).sum()

        return (self.ewc_lambda / 2) * loss
