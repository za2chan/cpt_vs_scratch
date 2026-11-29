"""
MFM Continual Learning Strategies.

Model-agnostic continual learning strategies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from mfm.strategies.base import BaseCLStrategy
from mfm.strategies.das import DASStrategy
from mfm.strategies.fisher import FisherStrategy
from mfm.strategies.ewc import EWCStrategy
from mfm.strategies.pn import PNStrategy

if TYPE_CHECKING:
    import torch.nn as nn


def create_strategy(
    name: str,
    model: "nn.Module",
    cl_config: Any,
) -> Optional[BaseCLStrategy]:
    """Create a CL strategy by name.

    Args:
        name: Strategy name ('none', 'das', 'fisher', 'ewc', 'pn')
        model: PyTorch model to protect
        cl_config: ContinualLearningConfig with strategy parameters

    Returns:
        BaseCLStrategy instance, or None if name is 'none'.
    """
    if name == "none":
        return None

    if name == "das":
        return DASStrategy(model, config={
            "temperature": cl_config.das_temperature,
            "strength": cl_config.das_strength,
            "probe_steps": cl_config.probe_steps,
        })
    elif name == "fisher":
        return FisherStrategy(model, config={
            "layer_to_mask": cl_config.layer_to_mask,
            "max_samples": cl_config.importance_samples,
        })
    elif name == "ewc":
        return EWCStrategy(model, config={
            "ewc_lambda": cl_config.ewc_lambda,
            "max_samples": cl_config.importance_samples,
        })
    elif name == "pn":
        return PNStrategy(model, config={
            "target_layers": cl_config.pn_target_layers,
            "selection_ratio": cl_config.pn_selection_ratio,
            "detection_samples": cl_config.pn_detection_samples,
            "finetune_lr": cl_config.pn_finetune_lr,
            "finetune_steps": cl_config.pn_finetune_steps,
            "verify": cl_config.pn_verify,
        })
    else:
        print(f"Unknown strategy '{name}', using no strategy.")
        return None


__all__ = [
    "BaseCLStrategy",
    "DASStrategy",
    "FisherStrategy",
    "EWCStrategy",
    "PNStrategy",
    "create_strategy",
]
