"""
Infini-Channel Mixer (ICM) for MOMENT.

Adds cross-channel interaction via compressive memory, applied as a
post-encoder hook on the T5 backbone without modifying the momentfm package.

Reference: https://arxiv.org/html/2409.13530v1
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ICMLayer(nn.Module):
    """Single ICM layer with compressive memory and gating.

    For encoder output (B, C, P, D):
      1. Project to Q/K/V per head
      2. Build compressive memory M across all channels via linear attention
      3. Retrieve cross-channel information per channel
      4. Gate between local (V) and global (memory-retrieved) representations
      5. Output projection + residual + LayerNorm
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )

        # Lightweight Q/K/V projections for memory
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Learned gating parameter: one scalar per head.
        # Initialized to 0 so sigmoid(beta)=0.5 at start (equal blend).
        self.beta = nn.Parameter(torch.zeros(n_heads))

        self.layer_norm = nn.LayerNorm(d_model)

        self._init_weights()

    def _init_weights(self):
        """Small-scale initialization so ICM starts as near-identity."""
        for proj in [self.q_proj, self.k_proj, self.v_proj, self.o_proj]:
            nn.init.xavier_uniform_(proj.weight, gain=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, P, D) encoder output with channel dimension.
        Returns:
            (B, C, P, D) with residual connection and layer norm.
        """
        residual = x
        B, C, P, D = x.shape
        H = self.n_heads
        d_k = self.d_k

        # Project to Q, K, V and reshape for multi-head
        # (B, C, P, D) -> (B, C, P, H, d_k) -> (B, H, C, P, d_k)
        Q = self.q_proj(x).view(B, C, P, H, d_k).permute(0, 3, 1, 2, 4)
        K = self.k_proj(x).view(B, C, P, H, d_k).permute(0, 3, 1, 2, 4)
        V = self.v_proj(x).view(B, C, P, H, d_k).permute(0, 3, 1, 2, 4)

        # Linear attention kernel: sigma = ELU + 1
        sigma_Q = F.elu(Q) + 1  # (B, H, C, P, d_k)
        sigma_K = F.elu(K) + 1  # (B, H, C, P, d_k)

        # Build compressive memory across ALL channels.
        # M = sum_c sigma_K_c^T @ V_c  (aggregated over channels and patches)
        # sigma_K: (B, H, C, P, d_k), V: (B, H, C, P, d_k)
        # Result M: (B, H, d_k, d_k)
        M = torch.einsum("bhcpk,bhcpv->bhkv", sigma_K, V)

        # Normalization term: z = sum_c sum_p sigma_K[c,p]
        z = sigma_K.sum(dim=(2, 3))  # (B, H, d_k)

        # Retrieve for each channel independently.
        # sigma_Q @ M for each (b,h,c,p): (d_k,) @ (d_k, d_k) -> (d_k,)
        A_mem = torch.einsum("bhcpk,bhkv->bhcpv", sigma_Q, M)  # (B, H, C, P, d_k)

        # Normalize: divide by sigma_Q @ z
        z_norm = torch.einsum("bhcpk,bhk->bhcp", sigma_Q, z)  # (B, H, C, P)
        z_norm = z_norm.unsqueeze(-1)  # (B, H, C, P, 1)
        A_mem = A_mem / (z_norm + 1e-6)

        # Local representation (the encoder output projected through V)
        A_dot = V  # (B, H, C, P, d_k)

        # Gating: sigmoid(beta) controls memory vs local blend
        gate = torch.sigmoid(self.beta).view(1, H, 1, 1, 1)  # broadcast
        A = gate * A_mem + (1 - gate) * A_dot  # (B, H, C, P, d_k)

        # Reshape back: (B, H, C, P, d_k) -> (B, C, P, H, d_k) -> (B, C, P, D)
        A = A.permute(0, 2, 3, 1, 4).reshape(B, C, P, D)

        # Output projection + residual + LayerNorm
        A = self.o_proj(A)
        return self.layer_norm(residual + A)


class ICMModule(nn.Module):
    """Infini-Channel Mixer module.

    Operates on encoder output of shape (B, C, P, D) and applies one or more
    ICMLayer blocks to enable cross-channel interaction via compressive memory.

    Args:
        d_model: Hidden dimension (e.g., 768 for MOMENT-small).
        n_heads: Number of attention heads.
        n_layers: Number of stacked ICM layers (default: 1).
    """

    def __init__(self, d_model: int, n_heads: int, n_layers: int = 1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

        self.layers = nn.ModuleList(
            [ICMLayer(d_model, n_heads) for _ in range(n_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, P, D) encoder output reshaped to include channel dim.
        Returns:
            (B, C, P, D) with cross-channel mixing applied.
        """
        for layer in self.layers:
            x = layer(x)
        return x


class ICMHook:
    """PyTorch forward hook that intercepts T5 encoder output and applies ICM.

    Registered via ``encoder.register_forward_hook(hook_instance)``.
    The caller must set ``n_channels`` before each forward pass so the hook
    knows how to reshape ``(B*C, P, D)`` to ``(B, C, P, D)``.

    When ``n_channels <= 1``, the hook is a no-op.
    """

    def __init__(self, icm_module: ICMModule):
        self.icm = icm_module
        self.n_channels: int = 1  # Set dynamically before each forward pass
        self._handle = None

    def __call__(self, module, input, output):
        if self.n_channels <= 1:
            return output  # No mixing for single channel

        hidden = output.last_hidden_state  # (B*C, P, D)
        BxC, P, D = hidden.shape
        C = self.n_channels
        B = BxC // C

        # Reshape to expose channel dimension
        hidden = hidden.view(B, C, P, D)

        # Apply ICM cross-channel mixing
        hidden = self.icm(hidden)  # (B, C, P, D)

        # Reshape back to encoder output format
        hidden = hidden.reshape(BxC, P, D)

        # Modify output in-place
        output.last_hidden_state = hidden
        return output

    def register(self, encoder: nn.Module) -> None:
        """Register this hook on the encoder module."""
        self._handle = encoder.register_forward_hook(self)

    def remove(self) -> None:
        """Remove the hook."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
