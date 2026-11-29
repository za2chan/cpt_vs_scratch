"""
Distributed training utilities.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.distributed as dist


def setup_distributed(
    backend: str = "nccl",
    init_method: Optional[str] = None,
) -> bool:
    """
    Setup distributed training environment.
    
    Args:
        backend: Communication backend ('nccl' for GPU, 'gloo' for CPU)
        init_method: URL specifying how to initialize (default: env://)
    
    Returns:
        True if distributed training is set up, False otherwise
    """
    # Check if already initialized
    if dist.is_initialized():
        return True
    
    # Check for distributed environment variables
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        return False
    
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    
    if world_size <= 1:
        return False
    
    # Set device
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    
    # Initialize process group
    try:
        dist.init_process_group(
            backend=backend,
            init_method=init_method or "env://",
            world_size=world_size,
            rank=rank,
        )
        
        if is_main_process():
            print(f"Distributed training initialized: world_size={world_size}")
        
        return True
    
    except Exception as e:
        print(f"Failed to initialize distributed training: {e}")
        return False


def cleanup_distributed() -> None:
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    """Check if this is the main process."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def get_world_size() -> int:
    """Get total number of processes."""
    if not dist.is_initialized():
        return 1
    return dist.get_world_size()


def get_rank() -> int:
    """Get current process rank."""
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def get_local_rank() -> int:
    """Get local rank (within the node)."""
    return int(os.environ.get("LOCAL_RANK", 0))


def barrier() -> None:
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def reduce_tensor(tensor: torch.Tensor, op: str = "mean") -> torch.Tensor:
    """
    Reduce tensor across all processes.
    
    Args:
        tensor: Input tensor
        op: Reduction operation ('mean', 'sum', 'max')
    
    Returns:
        Reduced tensor
    """
    if not dist.is_initialized():
        return tensor
    
    world_size = get_world_size()
    
    if op == "mean":
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor = tensor / world_size
    elif op == "sum":
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    elif op == "max":
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    
    return tensor


def all_gather_tensors(tensor: torch.Tensor) -> list:
    """
    Gather tensors from all processes.
    
    Args:
        tensor: Input tensor
    
    Returns:
        List of tensors from all processes
    """
    if not dist.is_initialized():
        return [tensor]
    
    world_size = get_world_size()
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    
    return gathered
