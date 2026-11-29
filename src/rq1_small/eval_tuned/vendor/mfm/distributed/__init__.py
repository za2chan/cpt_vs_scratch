"""
MFM Distributed Training Module

Supports DDP, FSDP, and DeepSpeed.
"""

from mfm.distributed.ddp import DDPWrapper
from mfm.distributed.trainer import DistributedTrainer
from mfm.distributed.utils import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    get_world_size,
    get_rank,
    get_local_rank,
    barrier,
    reduce_tensor,
    all_gather_tensors,
)

__all__ = [
    "DDPWrapper",
    "DistributedTrainer",
    "setup_distributed",
    "cleanup_distributed",
    "is_main_process",
    "get_world_size",
    "get_rank",
    "get_local_rank",
    "barrier",
    "reduce_tensor",
    "all_gather_tensors",
]
