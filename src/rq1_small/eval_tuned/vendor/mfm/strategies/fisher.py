"""
Fisher Information based soft-masking strategy.

Based on the MOMENT continual learning approach using activation x gradient.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.strategies.base import BaseCLStrategy


class FisherStrategy(BaseCLStrategy):
    """
    Fisher Information based soft-masking strategy.

    Computes importance using activation x gradient method (Fisher Information
    approximation). Particularly suited for transformer models with attention
    heads and MLP layers.

    Args:
        model: PyTorch model (should be a transformer)
        config: Configuration dict with:
            - layer_to_mask: List of layer types to mask ['head', 'mlp']
            - max_samples: Max samples for importance computation
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, config)

        self.layer_to_mask = self.config.get("layer_to_mask", ["head", "mlp"])
        self.max_samples = self.config.get("max_samples", 1000)

        # Structured importance for transformers
        self.head_importance: Optional[torch.Tensor] = None
        self.mlp_importance: Optional[torch.Tensor] = None

        # Detect transformer configuration
        self._detect_config()

    def _detect_config(self) -> None:
        """Detect transformer configuration from model."""
        self.n_layers = 0
        self.n_heads = 0
        self.d_ff = 0
        self.d_model = 0

        # Try to find transformer encoder
        encoder = None
        if hasattr(self.model, 'encoder'):
            encoder = self.model.encoder
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'encoder'):
            encoder = self.model.model.encoder

        if encoder is not None and hasattr(encoder, 'config'):
            config = encoder.config
            self.n_layers = getattr(config, 'num_layers', 12)
            self.n_heads = getattr(config, 'num_heads', 12)
            self.d_ff = getattr(config, 'd_ff', 3072)
            self.d_model = getattr(config, 'd_model', 768)

    def compute_importance(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """
        Compute importance using Fisher Information (activation x gradient).
        """
        print("Fisher: Computing importance via activation x gradient...")

        self.model.eval()

        if self.n_layers == 0:
            self._detect_config()

        if self.n_layers == 0:
            print("Warning: Could not detect transformer config. Using defaults.")
            self.n_layers = 12
            self.n_heads = 12
            self.d_ff = 3072

        # Initialize accumulators
        head_impt = torch.zeros(self.n_layers, self.n_heads).to(device)
        mlp_impt = torch.zeros(self.n_layers, self.d_ff).to(device)

        # Storage for activations and gradients
        activations = {}
        gradients = {}
        hooks = []

        # Get transformer layers
        layers = self._get_transformer_layers()

        if layers is None:
            print("Warning: Could not find transformer layers. Falling back to simple importance.")
            self._compute_simple_importance(dataloader, criterion, device)
            return

        # Register hooks
        def make_forward_hook(name):
            def hook(module, input, output):
                activations[name] = input[0].detach() if isinstance(input, tuple) else input.detach()
            return hook

        def make_backward_hook(name):
            def hook(module, grad_input, grad_output):
                if grad_input[0] is not None:
                    gradients[name] = grad_input[0].detach()
            return hook

        # Register on attention output projection and MLP
        for layer_idx, layer in enumerate(layers):
            # Find attention and MLP modules
            attn_module = self._find_attention_module(layer)
            mlp_module = self._find_mlp_module(layer)

            if attn_module is not None:
                name = f"attn_{layer_idx}"
                hooks.append(attn_module.register_forward_hook(make_forward_hook(name)))
                hooks.append(attn_module.register_full_backward_hook(make_backward_hook(name)))

            if mlp_module is not None:
                name = f"mlp_{layer_idx}"
                hooks.append(mlp_module.register_forward_hook(make_forward_hook(name)))
                hooks.append(mlp_module.register_full_backward_hook(make_backward_hook(name)))

        # Compute importance
        samples = 0
        total_tokens = 0

        for batch in tqdm(dataloader, desc="Computing Fisher importance"):
            if samples >= self.max_samples:
                break

            activations.clear()
            gradients.clear()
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

            # Aggregate importance
            for layer_idx in range(self.n_layers):
                attn_name = f"attn_{layer_idx}"
                mlp_name = f"mlp_{layer_idx}"

                if attn_name in activations and attn_name in gradients:
                    act = activations[attn_name]
                    grad = gradients[attn_name]

                    # Fisher = |act * grad|
                    fisher = (act * grad).abs()

                    # Aggregate per head
                    if fisher.dim() >= 3:
                        head_size = fisher.size(-1) // self.n_heads
                        fisher_reshaped = fisher.view(*fisher.shape[:-1], self.n_heads, head_size)
                        head_fisher = fisher_reshaped.sum(dim=tuple(range(fisher_reshaped.dim() - 2)) + (-1,))
                        head_impt[layer_idx] += head_fisher

                if mlp_name in activations and mlp_name in gradients:
                    act = activations[mlp_name]
                    grad = gradients[mlp_name]

                    fisher = (act * grad).abs()
                    mlp_fisher = fisher.sum(dim=tuple(range(fisher.dim() - 1)))

                    if mlp_fisher.shape[-1] == self.d_ff:
                        mlp_impt[layer_idx] += mlp_fisher

            samples += x.size(0)
            total_tokens += mask.sum().item() if 'mask' in dir() else x.numel()

        # Remove hooks
        for h in hooks:
            h.remove()

        # Normalize
        if total_tokens > 0:
            head_impt /= total_tokens
            mlp_impt /= total_tokens

        # Apply normalization (tanh)
        head_impt = self._normalize_importance(head_impt)
        mlp_impt = self._normalize_importance(mlp_impt)

        # Accumulate (max pooling)
        if self.head_importance is None:
            self.head_importance = head_impt
            self.mlp_importance = mlp_impt
        else:
            self.head_importance = torch.maximum(self.head_importance, head_impt)
            self.mlp_importance = torch.maximum(self.mlp_importance, mlp_impt)

        print(f"Fisher: Head importance range: [{self.head_importance.min():.4f}, {self.head_importance.max():.4f}]")
        print(f"Fisher: MLP importance range: [{self.mlp_importance.min():.4f}, {self.mlp_importance.max():.4f}]")

    def _compute_simple_importance(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """Fallback: compute simple gradient-based importance."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.importance[name] = torch.zeros_like(param).cpu()

        samples = 0
        for batch in dataloader:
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
                    self.importance[name] += param.grad.abs().cpu()

            samples += x.size(0)

    def _normalize_importance(self, impt: torch.Tensor) -> torch.Tensor:
        """Normalize importance using z-score + tanh."""
        impt = impt.clone()
        for layer in range(impt.size(0)):
            std = impt[layer].std()
            if std > 1e-8:
                impt[layer] = (impt[layer] - impt[layer].mean()) / std
            else:
                impt[layer] = torch.zeros_like(impt[layer])
        return torch.tanh(impt).abs()

    def _get_transformer_layers(self) -> Optional[nn.ModuleList]:
        """Get transformer layers from model."""
        # Try common patterns
        for path in ['encoder.block', 'encoder.layer', 'transformer.h', 'model.encoder.block']:
            parts = path.split('.')
            module = self.model

            try:
                for part in parts:
                    module = getattr(module, part)
                if isinstance(module, (nn.ModuleList, list)):
                    return module
            except AttributeError:
                continue

        return None

    def _find_attention_module(self, layer: nn.Module) -> Optional[nn.Module]:
        """Find attention output projection in a layer."""
        for name in ['SelfAttention.o', 'self_attention.o', 'attn.o', 'attention.output']:
            parts = name.split('.')
            module = layer

            try:
                for part in parts:
                    module = getattr(module, part)
                return module
            except AttributeError:
                continue

        return None

    def _find_mlp_module(self, layer: nn.Module) -> Optional[nn.Module]:
        """Find MLP intermediate layer."""
        for name in ['DenseReluDense.wi', 'DenseReluDense.wi_0', 'mlp.fc1', 'ffn.fc1']:
            parts = name.split('.')
            module = layer

            try:
                for part in parts:
                    module = getattr(module, part)
                return module
            except AttributeError:
                continue

        return None

    def apply_masking(self) -> None:
        """Apply gradient masking based on head/MLP importance."""
        if self.head_importance is None and self.mlp_importance is None:
            return

        layers = self._get_transformer_layers()
        if layers is None:
            return

        for layer_idx, layer in enumerate(layers):
            if 'head' in self.layer_to_mask and self.head_importance is not None:
                head_mask = 1 - self.head_importance[layer_idx]
                self._mask_attention_gradients(layer, head_mask)

            if 'mlp' in self.layer_to_mask and self.mlp_importance is not None:
                mlp_mask = 1 - self.mlp_importance[layer_idx]
                self._mask_mlp_gradients(layer, mlp_mask)

    def _mask_attention_gradients(self, layer: nn.Module, mask: torch.Tensor) -> None:
        """Apply mask to attention gradients."""
        # Implementation depends on specific architecture
        pass

    def _mask_mlp_gradients(self, layer: nn.Module, mask: torch.Tensor) -> None:
        """Apply mask to MLP gradients."""
        # Implementation depends on specific architecture
        pass

    def _get_mask_hook(self, name: str) -> Callable:
        """Get hook for parameter masking."""
        # For Fisher, masking is applied at layer level, not parameter level
        def hook(grad):
            return grad
        return hook
