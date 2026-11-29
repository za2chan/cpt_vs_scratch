"""
Memory management utilities.
"""

import gc
import torch


def clear_memory() -> None:
    """Clear GPU and CPU memory cache."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def print_memory_stats(prefix: str = "") -> None:
    """
    Print current GPU memory statistics.
    
    Args:
        prefix: Prefix string for the output
    """
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        free = total - allocated
        
        print(f"{prefix}GPU Memory: Allocated={allocated:.2f}GB, "
              f"Reserved={reserved:.2f}GB, "
              f"Free={free:.2f}GB, "
              f"Total={total:.2f}GB")


def get_memory_usage() -> dict:
    """
    Get current memory usage.
    
    Returns:
        Dictionary with memory statistics
    """
    if not torch.cuda.is_available():
        return {"gpu_available": False}
    
    return {
        "gpu_available": True,
        "allocated_gb": torch.cuda.memory_allocated() / 1024**3,
        "reserved_gb": torch.cuda.memory_reserved() / 1024**3,
        "total_gb": torch.cuda.get_device_properties(0).total_memory / 1024**3,
    }
