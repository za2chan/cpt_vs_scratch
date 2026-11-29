"""
Distributed Data Parallel (DDP) wrapper for MFM models.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from mfm.distributed.utils import (
    setup_distributed,
    cleanup_distributed,
    is_main_process,
    get_world_size,
    get_rank,
    get_local_rank,
)


class DDPWrapper:
    """
    Wrapper for easy DDP training.
    
    Handles:
    - Process group initialization
    - Model wrapping
    - DataLoader with DistributedSampler
    - Gradient synchronization
    
    Args:
        model: PyTorch model
        backend: Communication backend
        find_unused_parameters: Whether to detect unused parameters
    """
    
    def __init__(
        self,
        model: nn.Module,
        backend: str = "nccl",
        find_unused_parameters: bool = False,
    ):
        self.original_model = model
        self.backend = backend
        self.find_unused_parameters = find_unused_parameters
        self.wrapped_model: Optional[DDP] = None
        self._is_distributed = False
    
    def setup(self) -> nn.Module:
        """
        Setup distributed training.
        
        Returns:
            Wrapped model (DDP or original)
        """
        self._is_distributed = setup_distributed(self.backend)
        
        if self._is_distributed:
            local_rank = get_local_rank()
            device = torch.device(f"cuda:{local_rank}")
            
            # Move model to device
            self.original_model = self.original_model.to(device)
            
            # Wrap with DDP
            self.wrapped_model = DDP(
                self.original_model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=self.find_unused_parameters,
            )
            
            if is_main_process():
                print(f"Model wrapped with DDP on rank {get_rank()}")
            
            return self.wrapped_model
        
        # Non-distributed: just return original model
        if torch.cuda.is_available():
            self.original_model = self.original_model.cuda()
        
        return self.original_model
    
    def cleanup(self) -> None:
        """Clean up distributed training."""
        cleanup_distributed()
        self.wrapped_model = None
        self._is_distributed = False
    
    @property
    def model(self) -> nn.Module:
        """Get the underlying model (unwrapped)."""
        if self.wrapped_model is not None:
            return self.wrapped_model.module
        return self.original_model
    
    @property
    def is_distributed(self) -> bool:
        """Check if distributed training is active."""
        return self._is_distributed
    
    def create_dataloader(
        self,
        dataset: torch.utils.data.Dataset,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = True,
        drop_last: bool = True,
    ) -> DataLoader:
        """
        Create DataLoader with DistributedSampler if needed.
        
        Args:
            dataset: PyTorch dataset
            batch_size: Batch size per GPU
            shuffle: Whether to shuffle
            num_workers: Number of data loading workers
            pin_memory: Whether to pin memory
            drop_last: Whether to drop last incomplete batch
        
        Returns:
            DataLoader
        """
        sampler = None
        
        if self._is_distributed:
            sampler = DistributedSampler(
                dataset,
                num_replicas=get_world_size(),
                rank=get_rank(),
                shuffle=shuffle,
            )
            shuffle = False  # Sampler handles shuffling
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
        )
    
    def set_epoch(self, dataloader: DataLoader, epoch: int) -> None:
        """
        Set epoch for DistributedSampler.
        
        Call this at the start of each epoch to ensure proper shuffling.
        
        Args:
            dataloader: DataLoader with DistributedSampler
            epoch: Current epoch number
        """
        if hasattr(dataloader, 'sampler') and isinstance(
            dataloader.sampler, DistributedSampler
        ):
            dataloader.sampler.set_epoch(epoch)
    
    def save_checkpoint(
        self,
        filepath: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        """
        Save checkpoint (only on main process).
        
        Args:
            filepath: Path to save checkpoint
            optimizer: Optimizer state to save
            epoch: Current epoch
            **kwargs: Additional data to save
        """
        if not is_main_process():
            return
        
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            **kwargs,
        }
        
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        
        if epoch is not None:
            checkpoint["epoch"] = epoch
        
        torch.save(checkpoint, filepath)
        print(f"Checkpoint saved: {filepath}")
    
    def load_checkpoint(
        self,
        filepath: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> Dict[str, Any]:
        """
        Load checkpoint.
        
        Args:
            filepath: Path to checkpoint
            optimizer: Optimizer to load state into
        
        Returns:
            Checkpoint dict
        """
        # Map to correct device
        if self._is_distributed:
            map_location = {"cuda:0": f"cuda:{get_local_rank()}"}
        elif torch.cuda.is_available():
            map_location = "cuda"
        else:
            map_location = "cpu"
        
        checkpoint = torch.load(filepath, map_location=map_location)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if is_main_process():
            print(f"Checkpoint loaded: {filepath}")
        
        return checkpoint


class FSDPWrapper:
    """
    Fully Sharded Data Parallel (FSDP) wrapper.
    
    More memory-efficient than DDP for large models.
    Requires PyTorch 2.0+.
    """
    
    def __init__(
        self,
        model: nn.Module,
        auto_wrap_policy: Optional[Any] = None,
        mixed_precision: bool = True,
    ):
        self.original_model = model
        self.auto_wrap_policy = auto_wrap_policy
        self.mixed_precision = mixed_precision
        self.wrapped_model = None
        self._is_distributed = False
    
    def setup(self) -> nn.Module:
        """Setup FSDP training."""
        try:
            from torch.distributed.fsdp import (
                FullyShardedDataParallel as FSDP,
                MixedPrecision,
            )
            from torch.distributed.fsdp.wrap import (
                size_based_auto_wrap_policy,
            )
        except ImportError:
            raise ImportError("FSDP requires PyTorch 2.0+")
        
        self._is_distributed = setup_distributed()
        
        if not self._is_distributed:
            if torch.cuda.is_available():
                self.original_model = self.original_model.cuda()
            return self.original_model
        
        local_rank = get_local_rank()
        device = torch.device(f"cuda:{local_rank}")
        
        # Configure mixed precision
        mp_policy = None
        if self.mixed_precision:
            mp_policy = MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            )
        
        # Configure auto wrap
        wrap_policy = self.auto_wrap_policy
        if wrap_policy is None:
            wrap_policy = size_based_auto_wrap_policy
        
        # Wrap with FSDP
        self.wrapped_model = FSDP(
            self.original_model,
            auto_wrap_policy=wrap_policy,
            mixed_precision=mp_policy,
            device_id=local_rank,
        )
        
        if is_main_process():
            print("Model wrapped with FSDP")
        
        return self.wrapped_model
    
    def cleanup(self) -> None:
        """Clean up FSDP."""
        cleanup_distributed()
        self.wrapped_model = None
        self._is_distributed = False
    
    @property
    def model(self) -> nn.Module:
        """Get wrapped model."""
        return self.wrapped_model or self.original_model


def launch_distributed(
    fn,
    world_size: int,
    *args,
    backend: str = "nccl",
    **kwargs,
) -> None:
    """
    Launch distributed training with multiple processes.
    
    Args:
        fn: Training function to run
        world_size: Number of processes
        *args: Arguments for fn
        backend: Communication backend
        **kwargs: Keyword arguments for fn
    """
    import torch.multiprocessing as mp
    
    def _worker(rank: int, world_size: int, fn, args, kwargs):
        os.environ["RANK"] = str(rank)
        os.environ["LOCAL_RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "localhost")
        os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29500")
        
        fn(*args, **kwargs)
    
    mp.spawn(
        _worker,
        args=(world_size, fn, args, kwargs),
        nprocs=world_size,
        join=True,
    )


# Import os for environment variables
import os
