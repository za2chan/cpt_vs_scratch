"""
Masking utilities for Masked Time-Series Modeling (MTSM).

Classes:
    PatchMasking   : Random patch-level mask generation + expansion to seq-level.
    MaskedMSELoss  : MSE loss computed only on masked positions.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchMasking:
    """
    Random Patch Masking for MOMENT model.

    MOMENT processes the input sequence as non-overlapping patches.
    This class generates random binary masks (per sample in a batch) to
    select which patches are masked for reconstruction during pretraining.

    Args:
        patch_len  : Length of each patch (default: 8, as used by MOMENT-1).
        mask_ratio : Fraction of patches to mask (default: 0.4 = 40%).
    """

    def __init__(self, patch_len: int = 8, mask_ratio: float = 0.4):
        self.patch_len = patch_len
        self.mask_ratio = mask_ratio

    def generate_mask(
        self,
        seq_len: int,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Generate a random binary patch mask.

        Args:
            seq_len    : Sequence length (should be divisible by patch_len).
            batch_size : Number of samples in the batch.
            device     : Device to create the mask on.

        Returns:
            mask : FloatTensor [batch_size, n_patches]
                   1 = visible (context), 0 = masked (position to reconstruct).
                   Matches MOMENT's internal convention.
        """
        n_patches = seq_len // self.patch_len
        n_masked = int(n_patches * self.mask_ratio)

        mask = torch.ones(batch_size, n_patches, device=device)
        for i in range(batch_size):
            masked_indices = torch.randperm(n_patches, device=device)[:n_masked]
            mask[i, masked_indices] = 0.0

        return mask

    def expand_mask_to_seq(
        self,
        patch_mask: torch.Tensor,
        seq_len: int,
    ) -> torch.Tensor:
        """
        Expand a patch-level mask to a sequence-level mask.

        Args:
            patch_mask : FloatTensor [batch_size, n_patches].
            seq_len    : Target sequence length.

        Returns:
            seq_mask : FloatTensor [batch_size, seq_len].
        """
        batch_size, n_patches = patch_mask.shape

        seq_mask = patch_mask.unsqueeze(-1).repeat(1, 1, self.patch_len)
        seq_mask = seq_mask.view(batch_size, -1)

        if seq_mask.shape[1] < seq_len:
            pad = torch.zeros(batch_size, seq_len - seq_mask.shape[1], device=patch_mask.device)
            seq_mask = torch.cat([seq_mask, pad], dim=1)
        elif seq_mask.shape[1] > seq_len:
            seq_mask = seq_mask[:, :seq_len]

        return seq_mask


class MaskedMSELoss(nn.Module):
    """
    MSE loss computed only on masked (to-reconstruct) positions.

    Used for Masked Time-Series Modeling where the model predicts
    only the masked patch values.

    Convention: mask follows MOMENT convention (1 = visible, 0 = masked).
    Loss is computed on masked (0) positions only.

    Args:
        reduction : 'mean' (default) or 'sum'.
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            pred   : Predicted values  [batch, channels, seq_len]
            target : Target values     [batch, channels, seq_len]
            mask   : Binary mask       [batch, seq_len] or [batch, 1, seq_len]
                     0 = compute loss here (masked), 1 = skip (visible).
                     Follows MOMENT convention: 1 = visible, 0 = masked.

        Returns:
            Scalar loss value.
        """
        if mask.dim() == 2:
            mask = mask.unsqueeze(1).expand_as(pred)

        sq_error = (pred - target) ** 2
        masked_sq_error = sq_error * (1 - mask)

        if self.reduction == "mean":
            n_masked = (1 - mask).sum() + 1e-8
            return masked_sq_error.sum() / n_masked
        elif self.reduction == "sum":
            return masked_sq_error.sum()
        else:
            return masked_sq_error
