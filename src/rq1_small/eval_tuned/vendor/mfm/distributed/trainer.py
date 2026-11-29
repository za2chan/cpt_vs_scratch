"""
Distributed training wrapper for MFM.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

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
    barrier,
    reduce_tensor,
)


class DistributedTrainer:
    """
    Distributed training wrapper.
    
    Supports:
    - DistributedDataParallel (DDP)
    - Automatic mixed precision
    - Gradient accumulation
    - Checkpointing across processes
    
    Args:
        model: Model to train
        config: Training configuration
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
    ):
        self.config = config
        self.backend = config.get("backend", "nccl")
        
        # Setup distributed
        self.is_distributed = setup_distributed(self.backend)
        self.rank = get_rank()
        self.world_size = get_world_size()
        self.local_rank = get_local_rank()
        
        # Device
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.local_rank}")
            torch.cuda.set_device(self.device)
        else:
            self.device = torch.device("cpu")
        
        # Wrap model
        self.model = model.to(self.device)
        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank] if torch.cuda.is_available() else None,
                output_device=self.local_rank if torch.cuda.is_available() else None,
                find_unused_parameters=config.get("find_unused_parameters", False),
            )
        
        # Mixed precision
        self.use_amp = config.get("use_amp", True) and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        
        # Gradient accumulation
        self.accumulation_steps = config.get("gradient_accumulation_steps", 1)
    
    def prepare_dataloader(
        self,
        dataset: Any,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
    ) -> DataLoader:
        """
        Prepare DataLoader for distributed training.
        
        Args:
            dataset: Dataset
            batch_size: Batch size per GPU
            shuffle: Whether to shuffle
            drop_last: Drop last incomplete batch
        
        Returns:
            DataLoader with DistributedSampler if distributed
        """
        sampler = None
        if self.is_distributed:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=shuffle,
            )
            shuffle = False  # Sampler handles shuffling
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            drop_last=drop_last,
            num_workers=self.config.get("num_workers", 0),
            pin_memory=True if torch.cuda.is_available() else False,
        )
    
    def train_step(
        self,
        batch: Any,
        criterion: Callable,
        optimizer: torch.optim.Optimizer,
        step: int,
    ) -> Dict[str, float]:
        """
        Execute one training step.
        
        Args:
            batch: Input batch
            criterion: Loss function
            optimizer: Optimizer
            step: Current step number
        
        Returns:
            Dictionary of metrics
        """
        # Handle different batch formats
        if isinstance(batch, (list, tuple)):
            batch = [b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch]
        else:
            batch = batch.to(self.device)
        
        # Forward pass with AMP
        with torch.cuda.amp.autocast(enabled=self.use_amp):
            if hasattr(self.model, 'module'):
                output = self.model.module.forward_step(batch)
            else:
                output = self.model.forward_step(batch)
            
            loss = criterion(output)
            loss = loss / self.accumulation_steps
        
        # Backward pass
        self.scaler.scale(loss).backward()
        
        # Optimizer step every accumulation_steps
        if (step + 1) % self.accumulation_steps == 0:
            self.scaler.unscale_(optimizer)
            
            # Gradient clipping
            grad_clip = self.config.get("gradient_clip", 1.0)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    grad_clip
                )
            
            self.scaler.step(optimizer)
            self.scaler.update()
            optimizer.zero_grad()
        
        # Reduce loss across processes
        loss_value = loss.item() * self.accumulation_steps
        if self.is_distributed:
            loss_tensor = torch.tensor(loss_value).to(self.device)
            loss_tensor = reduce_tensor(loss_tensor, "mean")
            loss_value = loss_tensor.item()
        
        return {"loss": loss_value}
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        criterion: Callable,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        callback: Optional[Callable] = None,
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training DataLoader
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            epoch: Current epoch
            callback: Optional callback function
        
        Returns:
            Dictionary of epoch metrics
        """
        self.model.train()
        
        # Set epoch for DistributedSampler
        if hasattr(dataloader.sampler, 'set_epoch'):
            dataloader.sampler.set_epoch(epoch)
        
        total_loss = 0.0
        num_batches = 0
        
        for step, batch in enumerate(dataloader):
            metrics = self.train_step(batch, criterion, optimizer, step)
            total_loss += metrics["loss"]
            num_batches += 1
            
            # Scheduler step
            if scheduler is not None:
                scheduler.step()
            
            # Callback
            if callback is not None:
                callback(step, metrics)
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return {"epoch_loss": avg_loss}
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        criterion: Callable,
    ) -> Dict[str, float]:
        """
        Evaluate model.
        
        Args:
            dataloader: Evaluation DataLoader
            criterion: Loss function
        
        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                batch = [b.to(self.device) if isinstance(b, torch.Tensor) else b for b in batch]
            else:
                batch = batch.to(self.device)
            
            with torch.cuda.amp.autocast(enabled=self.use_amp):
                if hasattr(self.model, 'module'):
                    output = self.model.module.forward_step(batch)
                else:
                    output = self.model.forward_step(batch)
                
                loss = criterion(output)
            
            # Reduce across processes
            if self.is_distributed:
                loss_tensor = torch.tensor(loss.item()).to(self.device)
                loss_tensor = reduce_tensor(loss_tensor, "mean")
                loss_value = loss_tensor.item()
            else:
                loss_value = loss.item()
            
            total_loss += loss_value
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return {"eval_loss": avg_loss}
    
    def save_checkpoint(
        self,
        path: str,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        epoch: int = 0,
        **kwargs,
    ) -> None:
        """
        Save checkpoint (only on main process).
        
        Args:
            path: Save path
            optimizer: Optimizer
            scheduler: Scheduler
            epoch: Current epoch
            **kwargs: Additional items to save
        """
        if not is_main_process():
            return
        
        # Get model state (unwrap DDP)
        model_state = self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict()
        
        checkpoint = {
            "model": model_state,
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "config": self.config,
            **kwargs,
        }
        
        if scheduler is not None:
            checkpoint["scheduler"] = scheduler.state_dict()
        
        torch.save(checkpoint, path)
        
        if is_main_process():
            print(f"Checkpoint saved: {path}")
    
    def load_checkpoint(
        self,
        path: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Load checkpoint.
        
        Args:
            path: Checkpoint path
            optimizer: Optimizer (optional)
            scheduler: Scheduler (optional)
        
        Returns:
            Checkpoint contents
        """
        # Load on CPU first to avoid memory issues
        checkpoint = torch.load(path, map_location="cpu")
        
        # Load model state
        if hasattr(self.model, 'module'):
            self.model.module.load_state_dict(checkpoint["model"])
        else:
            self.model.load_state_dict(checkpoint["model"])
        
        # Load optimizer
        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        
        # Load scheduler
        if scheduler is not None and "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        
        if is_main_process():
            print(f"Checkpoint loaded: {path}")
        
        return checkpoint
    
    def cleanup(self) -> None:
        """Clean up distributed training."""
        barrier()
        cleanup_distributed()
