"""
Base class for continual learning strategies.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn


class BaseCLStrategy(ABC):
    """
    Abstract base class for continual learning strategies.

    All strategies should be model-agnostic and work with any PyTorch model.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the strategy.

        Args:
            model: PyTorch model
            config: Strategy-specific configuration
        """
        self.model = model
        self.config = config or {}
        self.importance: Dict[str, torch.Tensor] = {}
        self._hooks: List[Any] = []
        self._domain_count: int = 0

    @abstractmethod
    def compute_importance(
        self,
        dataloader: torch.utils.data.DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """
        Compute importance scores for model parameters.

        Should be called after training on each domain.

        Args:
            dataloader: DataLoader for the current domain
            criterion: Loss function
            device: Compute device
        """
        pass

    @abstractmethod
    def apply_masking(self) -> None:
        """
        Apply gradient masking based on accumulated importance.

        Should be called before optimizer.step() during training.
        """
        pass

    def register_hooks(self) -> List[Any]:
        """
        Register gradient hooks for masking.

        Returns:
            List of hook handles
        """
        self._hooks = []

        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.importance:
                hook = param.register_hook(self._get_mask_hook(name))
                self._hooks.append(hook)

        return self._hooks

    def remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    @abstractmethod
    def _get_mask_hook(self, name: str) -> Callable:
        """
        Get gradient masking hook for a parameter.

        Args:
            name: Parameter name

        Returns:
            Hook function
        """
        pass

    def before_training(self, domain_idx: int) -> None:
        """
        Called at the start of training on a new domain.

        Args:
            domain_idx: Index of the new domain
        """
        self._domain_count = domain_idx

        # Register hooks for domains after the first
        if domain_idx > 0 and self.importance:
            self.register_hooks()

    def after_dataset(
        self,
        dataloader: torch.utils.data.DataLoader,
        criterion: nn.Module,
        device: torch.device,
        **kwargs,
    ) -> None:
        """
        Called after training on a domain completes.

        Args:
            dataloader: DataLoader for the completed domain
            criterion: Loss function
            device: Compute device
            **kwargs: Optional ``importance_fn`` callback for backend-specific
                importance computation (e.g. Chronos HF-Trainer probing).
        """
        # Remove hooks
        self.remove_hooks()

        # Compute and accumulate importance
        # Use backend-specific callback when provided (e.g. Chronos probing)
        importance_fn = kwargs.get("importance_fn")
        if importance_fn is not None:
            importance_fn()
        else:
            self.compute_importance(dataloader, criterion, device)

        self._domain_count += 1

    def cleanup(self) -> None:
        """Remove all hooks and clean up resources."""
        self.remove_hooks()

    def get_importance_summary(self) -> Dict[str, float]:
        """
        Get summary statistics of importance scores.

        Returns:
            Dictionary with min, max, mean importance
        """
        if not self.importance:
            return {"min": 0.0, "max": 0.0, "mean": 0.0}

        all_values = torch.cat([v.flatten() for v in self.importance.values()])

        return {
            "min": float(all_values.min()),
            "max": float(all_values.max()),
            "mean": float(all_values.mean()),
        }

    def save_importance(self, path: str) -> None:
        """Save importance scores to file."""
        torch.save(self.importance, path)

    def load_importance(self, path: str) -> None:
        """Load importance scores from file."""
        self.importance = torch.load(path)
