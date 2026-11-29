"""
Pattern Neutralization (PN) strategy for continual learning.

Based on: "Investigating Pattern Neurons in Urban Time Series Forecasting" (ICLR 2025)

PN identifies neurons responsible for rare/low-frequency events and selectively
fine-tunes them. Unlike DAS/EWC (which protect from forgetting), PN enhances
rare-event predictions. They are orthogonal and composable.

Pipeline:
1. PND (Pattern Neuron Detection) — forward-pass L1 attribution + intersection
2. PNV (Pattern Neuron Verification) — optional deactivation comparison
3. PNO (Pattern Neuron Optimization) — gradient-masked fine-tuning on rare samples
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mfm.strategies.base import BaseCLStrategy


def _unpack_batch(batch, device: torch.device):
    """Unpack a batch into (x, y, model_kwargs).

    Handles three formats:
    - dict with 'x'/'y'/'input_mask' keys
    - tuple of (x, input_mask) from PretrainDataset → y=x (reconstruction)
    - plain tensor → y=x
    """
    if isinstance(batch, dict):
        x = batch["x"].to(device)
        y = batch.get("y", batch["x"]).to(device)
        kw = {}
        if "input_mask" in batch:
            kw["input_mask"] = batch["input_mask"].to(device)
        return x, y, kw
    elif isinstance(batch, (list, tuple)):
        x = batch[0].float().to(device)
        # For PretrainDataset: (x, input_mask) — target is x itself
        kw = {}
        if len(batch) > 1:
            kw["input_mask"] = batch[1].to(device)
        return x, x, kw
    else:
        x = batch.float().to(device)
        return x, x, {}


# ==========================================================================
# Pattern Neuron Detector (PND)
# ==========================================================================
class PatternNeuronDetector:
    """
    Model-agnostic Pattern Neuron Detection via L1 attribution.

    Registers forward hooks on ``nn.Linear`` layers whose names contain any
    of the *target_layers* substrings, computes per-neuron L1 attribution
    scores, and selects neurons in the top-epsilon fraction across ALL
    detection samples (intersection-based selection, Equation 3 of the paper).
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: List[str],
        selection_ratio: float = 0.5,
    ):
        self.model = model
        self.target_layers = target_layers
        self.selection_ratio = selection_ratio

        # Bookkeeping
        self._activations: Dict[str, torch.Tensor] = {}
        self._hooks: List[Any] = []

    # ------------------------------------------------------------------
    # Hook management
    # ------------------------------------------------------------------
    def _register_hooks(self) -> None:
        """Register forward hooks on matching Linear layers."""
        self._remove_hooks()
        self._activations.clear()

        def _make_hook(name: str):
            def hook(_module, _input, output):
                out = output[0] if isinstance(output, tuple) else output
                if isinstance(out, torch.Tensor):
                    self._activations[name] = out.detach()
            return hook

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                for target in self.target_layers:
                    if target in name:
                        h = module.register_forward_hook(_make_hook(name))
                        self._hooks.append(h)
                        break

    def _remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    # ------------------------------------------------------------------
    # Attribution scores
    # ------------------------------------------------------------------
    def _compute_attribution_scores(
        self,
        dataloader: DataLoader,
        device: torch.device,
        max_samples: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return {layer_name: Tensor(n_samples, n_neurons)} L1 scores."""
        self.model.eval()
        self._register_hooks()

        scores: Dict[str, list] = {}
        count = 0
        limit = max_samples or float("inf")

        with torch.no_grad():
            for batch in dataloader:
                if count >= limit:
                    break

                x, _y, kw = _unpack_batch(batch, device)
                self._activations.clear()
                self.model(x_enc=x, **kw)

                for name, act in self._activations.items():
                    # L1 attribution: sum over all dims except batch & last (feature)
                    if act.dim() > 2:
                        attr = act.abs().sum(dim=tuple(range(1, act.dim() - 1)))
                    else:
                        attr = act.abs()
                    scores.setdefault(name, []).append(attr.cpu())

                count += x.shape[0]

        self._remove_hooks()

        return {name: torch.cat(s, dim=0) for name, s in scores.items() if s}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(
        self,
        dataloader: DataLoader,
        device: torch.device,
        max_samples: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Detect pattern neurons via intersection-based selection.

        Returns:
            Dict mapping layer names to boolean masks (True = pattern neuron).
        """
        all_attrs = self._compute_attribution_scores(dataloader, device, max_samples)

        pattern_neurons: Dict[str, torch.Tensor] = {}
        for name, attrs in all_attrs.items():
            n_samples, n_neurons = attrs.shape
            threshold = int(self.selection_ratio * n_neurons)

            # Rank neurons per sample (0 = highest attribution)
            ranks = torch.zeros_like(attrs)
            for i in range(n_samples):
                sorted_idx = torch.argsort(attrs[i], descending=True)
                ranks[i, sorted_idx] = torch.arange(n_neurons, dtype=torch.float32)

            # Intersection: neuron must be in top-ε for ALL samples
            is_top = ranks <= threshold
            mask = is_top.all(dim=0)
            pattern_neurons[name] = mask

            print(f"  PND {name}: {mask.sum().item()}/{n_neurons} pattern neurons")

        return pattern_neurons


# ==========================================================================
# Pattern Neuron Verifier (PNV)
# ==========================================================================
class PatternNeuronVerifier:
    """
    Verifies that detected pattern neurons are more important for
    low-frequency samples than random neurons of the same count.

    Deactivates (zeros) pattern neurons → measures MAE increase.
    Deactivates same number of random neurons → compares.
    Pattern neurons should cause a larger error increase.
    """

    def __init__(self, model: nn.Module, target_layers: List[str]):
        self.model = model
        self.target_layers = target_layers

    def _get_linear_layers(self) -> Dict[str, nn.Linear]:
        layers = {}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                for t in self.target_layers:
                    if t in name:
                        layers[name] = module
                        break
        return layers

    def _evaluate_with_deactivation(
        self,
        dataloader: DataLoader,
        masks: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> float:
        """Evaluate MAE with certain neurons zeroed out."""
        self.model.eval()
        layers = self._get_linear_layers()

        # Store originals & apply mask
        originals: Dict[str, torch.Tensor] = {}
        for name, mask in masks.items():
            if name in layers:
                layer = layers[name]
                originals[name] = layer.weight.data.clone()
                m = mask.to(device)
                if m.shape[0] == layer.weight.shape[0]:
                    layer.weight.data[~m] = 0

        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for batch in dataloader:
                x, y, kw = _unpack_batch(batch, device)
                output = self.model(x_enc=x, **kw)
                pred = output.reconstruction if hasattr(output, "reconstruction") else output
                total_loss += F.l1_loss(pred, y, reduction="sum").item()
                n += x.shape[0]

        # Restore
        for name, w in originals.items():
            layers[name].weight.data = w

        return total_loss / max(n, 1)

    def verify(
        self,
        dataloader: DataLoader,
        pattern_neurons: Dict[str, torch.Tensor],
        device: torch.device,
    ) -> Dict[str, float]:
        """
        Compare deactivation of pattern neurons vs random neurons.

        Returns dict with 'pattern_deactivated' and 'random_deactivated' MAE.
        """
        # Pattern deactivation
        pattern_masks = {n: ~m for n, m in pattern_neurons.items()}
        pattern_mae = self._evaluate_with_deactivation(dataloader, pattern_masks, device)

        # Random deactivation (same count)
        random_masks: Dict[str, torch.Tensor] = {}
        for name, mask in pattern_neurons.items():
            n_neurons = mask.shape[0]
            n_pn = mask.sum().item()
            non_pn = torch.where(~mask)[0]
            if len(non_pn) >= n_pn:
                sel = np.random.choice(non_pn.numpy(), size=int(n_pn), replace=False)
                rm = torch.ones(n_neurons, dtype=torch.bool)
                rm[sel] = False
                random_masks[name] = ~rm
            else:
                random_masks[name] = torch.zeros(n_neurons, dtype=torch.bool)

        random_mae = self._evaluate_with_deactivation(dataloader, random_masks, device)

        results = {
            "pattern_deactivated": pattern_mae,
            "random_deactivated": random_mae,
        }

        print(f"  PNV pattern-deact MAE: {pattern_mae:.4f}")
        print(f"  PNV random-deact  MAE: {random_mae:.4f}")
        if pattern_mae > random_mae:
            print("  PNV: Pattern neurons verified (larger error on deactivation).")
        else:
            print("  PNV: Pattern neurons NOT verified — detection may need tuning.")

        return results


# ==========================================================================
# Pattern Neuron Optimizer (PNO)
# ==========================================================================
class PatternNeuronOptimizer:
    """
    Fine-tunes only pattern neurons by masking non-PN gradients to zero.
    Uses a higher learning rate on low-frequency samples for *N* steps.
    """

    def __init__(self, model: nn.Module, target_layers: List[str]):
        self.model = model
        self.target_layers = target_layers

    def _get_linear_layers(self) -> Dict[str, nn.Linear]:
        layers = {}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Linear):
                for t in self.target_layers:
                    if t in name:
                        layers[name] = module
                        break
        return layers

    def optimize(
        self,
        dataloader: DataLoader,
        pattern_neurons: Dict[str, torch.Tensor],
        device: torch.device,
        lr: float = 2e-4,
        steps: int = 100,
    ) -> float:
        """
        Fine-tune pattern neurons for *steps* gradient updates.

        Returns average training loss.
        """
        layers = self._get_linear_layers()

        # Build param groups
        param_groups = []
        mask_info: List[dict] = []
        for name, mask in pattern_neurons.items():
            if name in layers:
                layer = layers[name]
                params = [layer.weight]
                if layer.bias is not None:
                    params.append(layer.bias)
                param_groups.append({"params": params, "lr": lr})
                mask_info.append({"name": name, "mask": mask.to(device), "layer": layer})

        if not param_groups:
            print("  PNO: No matching layers — skipping.")
            return 0.0

        optimizer = torch.optim.AdamW(param_groups, lr=lr)

        self.model.train()
        total_loss = 0.0
        n_steps = 0

        while n_steps < steps:
            for batch in dataloader:
                if n_steps >= steps:
                    break

                x, y, kw = _unpack_batch(batch, device)
                optimizer.zero_grad()
                output = self.model(x_enc=x, **kw)

                pred = output.reconstruction if hasattr(output, "reconstruction") else output
                loss = F.mse_loss(pred, y)
                loss.backward()

                # Mask gradients: only update pattern neurons
                for info in mask_info:
                    mask = info["mask"]
                    layer = info["layer"]
                    if layer.weight.grad is not None:
                        if mask.shape[0] == layer.weight.shape[0]:
                            layer.weight.grad[~mask] = 0
                        elif mask.shape[0] == layer.weight.shape[1]:
                            layer.weight.grad[:, ~mask] = 0
                    if layer.bias is not None and layer.bias.grad is not None:
                        if mask.shape[0] == layer.bias.shape[0]:
                            layer.bias.grad[~mask] = 0

                optimizer.step()
                total_loss += loss.item()
                n_steps += 1

        avg_loss = total_loss / max(n_steps, 1)
        print(f"  PNO: {n_steps} steps, avg loss = {avg_loss:.4f}")
        return avg_loss


# ==========================================================================
# PNStrategy — BaseCLStrategy adapter
# ==========================================================================
class PNStrategy(BaseCLStrategy):
    """
    Pattern Neutralization strategy (ICLR 2025).

    Pipeline (per CL dataset):
        1-1  Normal continual-learning training  (same as base)
        1-2  PND → (PNV) → PNO on the *same* dataset
        1-3  Repeat for each dataset

    Config keys:
        target_layers  : List[str]  — substrings to match Linear layer names
        selection_ratio: float      — top-ε neuron fraction (default 0.5)
        detection_samples: int      — B samples for PND (default 30)
        finetune_lr    : float      — PNO learning rate (default 2e-4)
        finetune_steps : int        — PNO gradient steps (default 100)
        verify         : bool       — run PNV phase (default False)
    """

    # T5 encoder layer names targeted for PN analysis:
    #   SelfAttention.{q,k,v,o} — query, key, value, output projections
    #   DenseReluDense.{wi_0,wi_1,wo} — FFN gated linear layers and output
    DEFAULT_TARGET_LAYERS = [
        "SelfAttention.q", "SelfAttention.k", "SelfAttention.v", "SelfAttention.o",
        "DenseReluDense.wi_0", "DenseReluDense.wi_1", "DenseReluDense.wo",
    ]

    def __init__(
        self,
        model: nn.Module,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(model, config)

        self.target_layers: List[str] = self.config.get(
            "target_layers", self.DEFAULT_TARGET_LAYERS
        )
        self.selection_ratio: float = self.config.get("selection_ratio", 0.5)
        self.detection_samples: int = self.config.get("detection_samples", 30)
        self.finetune_lr: float = self.config.get("finetune_lr", 2e-4)
        self.finetune_steps: int = self.config.get("finetune_steps", 100)
        self.do_verify: bool = self.config.get("verify", False)

        self.detector = PatternNeuronDetector(
            model, self.target_layers, self.selection_ratio,
        )
        self.verifier = PatternNeuronVerifier(model, self.target_layers)
        self.optimizer_pn = PatternNeuronOptimizer(model, self.target_layers)

        self.pattern_neurons: Dict[str, torch.Tensor] = {}
        self._low_freq_loader: Optional[DataLoader] = None

        # Per-dataset rare-sample arrays (set via set_rare_data)
        self._rare_data: List[Optional["np.ndarray"]] = []

        # Per-dataset PN ratio tracking
        self.pn_ratios: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # BaseCLStrategy abstract implementations
    # ------------------------------------------------------------------
    def compute_importance(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> None:
        """No-op — PN uses forward-pass attribution, not gradient importance."""
        pass

    def apply_masking(self) -> None:
        """No-op — masking only happens during PNO phase."""
        pass

    def _get_mask_hook(self, name: str) -> Callable:
        """Identity hook — PN does not mask during normal training."""
        def hook(grad):
            return grad
        return hook

    # ------------------------------------------------------------------
    # PN-specific public API
    # ------------------------------------------------------------------
    def set_low_freq_loader(self, loader: DataLoader) -> None:
        """Inject a DataLoader of low-frequency / rare-event samples."""
        self._low_freq_loader = loader

    def set_rare_data(self, rare_arrays: list) -> None:
        """Store per-dataset rare-sample arrays for automatic low-freq loader.

        Args:
            rare_arrays: List parallel to pretrain_data. Each element is either
                a float32 numpy array ``[T_rare, F]`` or ``None``.
        """
        self._rare_data = rare_arrays

    def detect_pattern_neurons(
        self,
        dataloader: DataLoader,
        device: torch.device,
        max_samples: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run PND phase and store results."""
        samples = max_samples or self.detection_samples
        self.pattern_neurons = self.detector.detect(dataloader, device, samples)
        return self.pattern_neurons

    def verify_pattern_neurons(
        self,
        dataloader: DataLoader,
        device: torch.device,
    ) -> Dict[str, float]:
        """Run PNV phase (requires pattern_neurons to be set)."""
        return self.verifier.verify(dataloader, self.pattern_neurons, device)

    def optimize_pattern_neurons(
        self,
        dataloader: DataLoader,
        device: torch.device,
        lr: Optional[float] = None,
        steps: Optional[int] = None,
    ) -> float:
        """Run PNO phase (requires pattern_neurons to be set)."""
        return self.optimizer_pn.optimize(
            dataloader,
            self.pattern_neurons,
            device,
            lr=lr or self.finetune_lr,
            steps=steps or self.finetune_steps,
        )

    # ------------------------------------------------------------------
    # PN ratio tracking
    # ------------------------------------------------------------------
    def _record_pn_ratio(self) -> Dict[str, Any]:
        """Record and print pattern-neuron ratio for the current dataset."""
        dataset_ratio: Dict[str, Any] = {}
        total_neurons = 0
        total_pn = 0

        for name, mask in self.pattern_neurons.items():
            n = mask.numel()
            p = int(mask.sum().item())
            total_neurons += n
            total_pn += p
            dataset_ratio[name] = {
                "pn": p,
                "total": n,
                "ratio": p / n if n > 0 else 0.0,
            }

        overall_ratio = total_pn / total_neurons if total_neurons > 0 else 0.0
        dataset_ratio["_overall"] = {
            "pn": total_pn,
            "total": total_neurons,
            "ratio": overall_ratio,
        }
        self.pn_ratios.append(dataset_ratio)

        print(
            f"  PN Ratio: {total_pn}/{total_neurons} "
            f"= {overall_ratio * 100:.1f}%"
        )
        return dataset_ratio

    # ------------------------------------------------------------------
    # Lifecycle hooks
    # ------------------------------------------------------------------
    def _build_rare_loader(self, domain_idx: int, batch_size: int = 32) -> Optional[DataLoader]:
        """Build a DataLoader from stored rare-sample data for *domain_idx*."""
        if domain_idx >= len(self._rare_data):
            return None
        arr = self._rare_data[domain_idx]
        if arr is None or len(arr) == 0:
            return None

        from mfm.data.dataset import PretrainDataset

        # Always use 512 to match MOMENT's expected sequence length;
        # PretrainDataset pads shorter sequences automatically.
        ds = PretrainDataset(arr, context_length=512)
        return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    def after_dataset(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
        **kwargs,
    ) -> None:
        """
        After training on a domain:
        run detect → (optional verify) → optimize on per-dataset data.

        Priority for PND/PNO loader:
        1. Per-dataset rare-sample loader (from set_rare_data)
        2. Globally injected low-freq loader (from set_low_freq_loader)
        3. The full per-dataset loader from the CL loop
        """
        self.remove_hooks()

        # Try to build a rare-sample loader for this domain
        rare_loader = self._build_rare_loader(
            self._domain_count,
            batch_size=dataloader.batch_size or 32,
        )

        if rare_loader is not None:
            pn_loader = rare_loader
            print(
                f"PN: Dataset {self._domain_count + 1} — "
                f"using {len(rare_loader.dataset)} rare samples for detect + optimize"
            )
        elif self._low_freq_loader is not None:
            pn_loader = self._low_freq_loader
            print(f"PN: Dataset {self._domain_count + 1} — using injected low-freq loader")
        else:
            pn_loader = dataloader
            print(f"PN: Dataset {self._domain_count + 1} — using full dataset (no rare filter)")

        print(f"PN: Dataset {self._domain_count + 1} — detect + optimize pipeline...")
        self.detect_pattern_neurons(pn_loader, device)
        self._record_pn_ratio()

        if self.do_verify:
            self.verify_pattern_neurons(pn_loader, device)

        self.optimize_pattern_neurons(pn_loader, device)

        self._domain_count += 1

    def after_all_datasets(self, device: torch.device) -> None:
        """Print cumulative PN ratio summary across all datasets."""
        if not self.pn_ratios:
            return

        print(f"\nPN: Summary across {len(self.pn_ratios)} datasets:")
        for i, ratio in enumerate(self.pn_ratios):
            overall = ratio.get("_overall", {})
            pn = overall.get("pn", 0)
            total = overall.get("total", 0)
            r = overall.get("ratio", 0.0)
            print(f"  Dataset {i + 1}: {pn}/{total} ({r * 100:.1f}%)")

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def save_pattern_neurons(self, path: str) -> None:
        """Save detected pattern neuron masks."""
        torch.save(self.pattern_neurons, path)

    def load_pattern_neurons(self, path: str) -> None:
        """Load previously detected pattern neuron masks."""
        self.pattern_neurons = torch.load(path, weights_only=True)
