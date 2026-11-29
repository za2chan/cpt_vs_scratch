"""
Visualization utilities for MFM.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _to_numpy_2d(arr: Any) -> np.ndarray:
    """Convert input to numpy array of shape [N, T].

    Assumptions
    -----------
    - Accepts np.ndarray or torch.Tensor.
    - [N, T]      -> returned as-is.
    - [N, T, C]   -> MSE/var averaged across channels, then squeezed.
      For selection purposes we reduce to [N, T] by averaging over C.
    - [N]         -> reshaped to [N, 1].
    """
    if hasattr(arr, "detach"):  # torch.Tensor
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if arr.ndim == 3:
        # Average across channels so variance/MSE are scalar-per-sample
        arr = arr.mean(axis=-1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D or 3-D array, got shape {arr.shape}")
    return arr


def select_samples_by_gtvar_then_lowmse(
    y_true: Any,
    y_pred: Any,
    top_var_pct: float = 0.30,
    k: int = 4,
) -> Dict[str, Any]:
    """Select *k* samples that have high ground-truth variance but low MSE.

    Algorithm (deterministic, tie-broken by ascending sample index):
      1. Compute per-sample variance of ``y_true`` along the time axis.
      2. Keep the top ``top_var_pct`` fraction of samples with highest variance.
      3. Within that subset, compute per-sample MSE between ``y_pred`` and
         ``y_true``.
      4. Return the *k* samples with the lowest MSE (best predictions among
         the hard / high-variance cases).

    Parameters
    ----------
    y_true : array-like, shape [N, T] or [N, T, C]
        Ground-truth target sequences.
    y_pred : array-like, shape [N, T] or [N, T, C]
        Model predictions (same shape as *y_true*).
    top_var_pct : float
        Fraction of samples to keep based on GT variance (default 0.30).
    k : int
        Number of samples to return (default 4).

    Returns
    -------
    dict with keys:
        ``indices``       – np.ndarray[int] of shape (k,), selected sample indices.
        ``variances``     – np.ndarray[float] of shape (k,), GT variance for each.
        ``mses``          – np.ndarray[float] of shape (k,), per-sample MSE.
        ``all_variances`` – np.ndarray[float] of shape (N,), GT variance for every
                           sample (useful for downstream analysis).
        ``high_var_mask`` – np.ndarray[bool] of shape (N,), True for top-variance
                           samples.
    """
    gt = _to_numpy_2d(y_true)
    pr = _to_numpy_2d(y_pred)
    if gt.shape != pr.shape:
        raise ValueError(
            f"Shape mismatch: y_true {gt.shape} vs y_pred {pr.shape}"
        )

    n_samples = gt.shape[0]

    # 1. Per-sample variance along time axis
    all_var = np.var(gt, axis=1)  # [N]

    # 2. Top-variance subset (at least k samples)
    n_high = max(k, int(np.ceil(n_samples * top_var_pct)))
    # argsort descending; ties broken by index ascending (argsort is stable)
    high_var_order = np.argsort(-all_var, kind="stable")
    high_var_indices = high_var_order[:n_high]
    high_var_mask = np.zeros(n_samples, dtype=bool)
    high_var_mask[high_var_indices] = True

    # 3. Per-sample MSE within high-variance subset
    sample_mse = np.mean((gt - pr) ** 2, axis=1)  # [N]
    subset_mse = sample_mse[high_var_indices]

    # 4. k samples with lowest MSE (stable sort -> ascending index tie-break)
    low_mse_order = np.argsort(subset_mse, kind="stable")[:k]
    selected = high_var_indices[low_mse_order]

    return {
        "indices": selected,
        "variances": all_var[selected],
        "mses": sample_mse[selected],
        "all_variances": all_var,
        "high_var_mask": high_var_mask,
    }


def plot_selected_samples(
    y_true: Any,
    y_pred: Any,
    selection: Dict[str, Any],
    context: Optional[Any] = None,
    y_lower: Optional[Any] = None,
    y_upper: Optional[Any] = None,
    model_name: str = "Model",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10),
) -> plt.Figure:
    """Plot the samples chosen by ``select_samples_by_gtvar_then_lowmse``.

    Parameters
    ----------
    y_true, y_pred : array-like [N, T] or [N, T, C]
        Full test arrays (only the selected rows are plotted).
    selection : dict
        Output of ``select_samples_by_gtvar_then_lowmse``.
    context : array-like [N, T_ctx] or [N, T_ctx, C], optional
        If provided, the history is plotted before the forecast window.
    y_lower, y_upper : array-like [N, T], optional
        Lower/upper quantile predictions (e.g. 10th/90th percentile).
        When provided, a shaded prediction interval is drawn.
    model_name : str
        Label used in titles and legend.
    save_path : str, optional
        If given, the figure is saved to this path.
    figsize : tuple
        Figure size.

    Returns
    -------
    matplotlib.figure.Figure
    """
    gt = _to_numpy_2d(y_true)
    pr = _to_numpy_2d(y_pred)
    ctx = _to_numpy_2d(context) if context is not None else None
    lo = _to_numpy_2d(y_lower) if y_lower is not None else None
    hi = _to_numpy_2d(y_upper) if y_upper is not None else None

    indices = selection["indices"]
    variances = selection["variances"]
    mses = selection["mses"]
    k = len(indices)

    nrows = (k + 1) // 2
    ncols = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.asarray(axes).flatten()

    for ax_i, (idx, var_val, mse_val) in enumerate(
        zip(indices, variances, mses)
    ):
        ax = axes[ax_i]
        pred_len = gt.shape[1]

        if ctx is not None:
            ctx_len = ctx.shape[1]
            x_ctx = np.arange(-ctx_len, 0)
            ax.plot(x_ctx, ctx[idx], color="steelblue", alpha=0.5,
                    linewidth=1, label="Context")

        x_pred = np.arange(pred_len)
        ax.plot(x_pred, gt[idx], "g-", linewidth=2, label="Ground Truth")
        ax.plot(x_pred, pr[idx], color="purple", linestyle="--", linewidth=2, label=model_name)

        # Prediction interval (e.g. 10%-90%)
        if lo is not None and hi is not None:
            ax.fill_between(
                x_pred, lo[idx], hi[idx],
                alpha=0.2, color="purple", label="10%-90% interval",
            )

        ax.set_title(
            f"Sample {idx}  |  MSE={mse_val:.4f}",
            fontsize=10,
        )
        ax.set_xlabel("Time Step")
        ax.set_ylabel("Value")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    # Unify y-axis range: same span across all plots, centered on each plot's data
    y_ranges = []
    for ax_i in range(k):
        ymin, ymax = axes[ax_i].get_ylim()
        y_ranges.append(ymax - ymin)
    max_range = max(y_ranges)

    for ax_i in range(k):
        ymin, ymax = axes[ax_i].get_ylim()
        center = (ymin + ymax) / 2
        axes[ax_i].set_ylim(center - max_range / 2, center + max_range / 2)

    # Hide unused axes
    for ax_i in range(k, len(axes)):
        axes[ax_i].set_visible(False)

    fig.suptitle(
        f"{model_name}: Forecasting Results",
        fontsize=13,
        y=1.01,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig


def plot_forecast(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    context: Optional[np.ndarray] = None,
    timestamps: Optional[pd.DatetimeIndex] = None,
    quantiles: Optional[Dict[str, np.ndarray]] = None,
    title: str = "Forecast",
    ax: Optional[plt.Axes] = None,
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """
    Plot forecast vs ground truth.
    
    Args:
        predictions: Predicted values [n_samples] or [n_samples, pred_len]
        ground_truth: True values
        context: Optional context/history values
        timestamps: Optional timestamps for x-axis
        quantiles: Optional dict with 'lower' and 'upper' quantile predictions
        title: Plot title
        ax: Matplotlib axes (creates new if None)
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Flatten if needed
    if predictions.ndim > 1:
        predictions = predictions.flatten()
    if ground_truth.ndim > 1:
        ground_truth = ground_truth.flatten()
    
    n_pred = len(predictions)
    
    # Create x-axis
    if timestamps is not None:
        x_pred = timestamps[-n_pred:]
        x_ctx = timestamps[:-n_pred] if context is not None else None
    else:
        x_pred = range(n_pred)
        x_ctx = range(-len(context), 0) if context is not None else None
    
    # Plot context
    if context is not None:
        if context.ndim > 1:
            context = context.flatten()
        ax.plot(x_ctx, context, label='History', color='blue', alpha=0.7)
    
    # Plot ground truth
    ax.plot(x_pred, ground_truth, label='Ground Truth', color='green', linewidth=2)
    
    # Plot predictions
    ax.plot(x_pred, predictions, label='Prediction', color='red', linewidth=2, linestyle='--')
    
    # Plot quantiles
    if quantiles is not None:
        lower = quantiles.get('lower', quantiles.get('0.1'))
        upper = quantiles.get('upper', quantiles.get('0.9'))
        
        if lower is not None and upper is not None:
            if lower.ndim > 1:
                lower = lower.flatten()
            if upper.ndim > 1:
                upper = upper.flatten()
            
            ax.fill_between(
                x_pred, lower, upper,
                alpha=0.3, color='red',
                label='Prediction Interval'
            )
    
    ax.set_title(title)
    ax.set_xlabel('Time')
    ax.set_ylabel('Value')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_importance_heatmap(
    importance: Dict[str, Any],
    n_layers: int = 12,
    n_heads: int = 12,
    title: str = "Importance Scores",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """
    Plot importance score heatmap for transformer models.
    
    Args:
        importance: Dictionary of importance scores by parameter name
        n_layers: Number of transformer layers
        n_heads: Number of attention heads
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    # Aggregate importance by layer and head
    heatmap_data = np.zeros((n_layers, n_heads))
    
    for name, imp in importance.items():
        # Try to parse layer index from name
        for l in range(n_layers):
            if f'.{l}.' in name or f'_{l}_' in name or name.endswith(f'.{l}'):
                if isinstance(imp, np.ndarray):
                    imp = imp.flatten()
                    if len(imp) >= n_heads:
                        head_imp = imp[:n_heads]
                    else:
                        head_imp = np.mean(imp)
                elif hasattr(imp, 'numpy'):
                    imp_np = imp.numpy().flatten()
                    if len(imp_np) >= n_heads:
                        head_imp = imp_np[:n_heads]
                    else:
                        head_imp = np.mean(imp_np)
                else:
                    head_imp = float(imp)
                
                if isinstance(head_imp, (int, float)):
                    heatmap_data[l] += head_imp
                else:
                    heatmap_data[l] += head_imp
                break
    
    # Normalize
    if heatmap_data.max() > 0:
        heatmap_data = heatmap_data / heatmap_data.max()
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(heatmap_data, cmap='YlOrRd', aspect='auto', origin='upper')
    plt.colorbar(im, ax=ax, label='Normalized Importance')
    
    ax.set_xlabel('Head Index')
    ax.set_ylabel('Layer Index')
    ax.set_title(title)
    
    ax.set_xticks(range(n_heads))
    ax.set_xticklabels([f'H{i}' for i in range(n_heads)])
    ax.set_yticks(range(n_layers))
    ax.set_yticklabels([f'L{i}' for i in range(n_layers)])
    
    # Add value annotations
    for i in range(n_layers):
        for j in range(n_heads):
            color = 'white' if heatmap_data[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{heatmap_data[i, j]:.2f}',
                   ha='center', va='center', color=color, fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved heatmap to {save_path}")
    
    return fig


def plot_training_curves(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    title: str = "Training Curves",
    save_path: Optional[str] = None,
    figsize: tuple = (10, 5),
) -> plt.Figure:
    """
    Plot training and validation loss curves.
    
    Args:
        train_losses: Training losses per epoch
        val_losses: Optional validation losses per epoch
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    epochs = range(1, len(train_losses) + 1)
    
    ax.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    
    if val_losses is not None:
        ax.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_prediction_distribution(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    title: str = "Prediction vs Ground Truth Distribution",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """
    Plot distribution comparison between predictions and ground truth.
    
    Args:
        predictions: Predicted values
        ground_truth: True values
        title: Plot title
        save_path: Optional path to save figure
        figsize: Figure size
    
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Histogram comparison
    ax1 = axes[0]
    ax1.hist(ground_truth.flatten(), bins=50, alpha=0.5, label='Ground Truth', color='green')
    ax1.hist(predictions.flatten(), bins=50, alpha=0.5, label='Predictions', color='red')
    ax1.set_xlabel('Value')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Value Distribution')
    ax1.legend()
    
    # Scatter plot
    ax2 = axes[1]
    ax2.scatter(ground_truth.flatten(), predictions.flatten(), alpha=0.5, s=10)
    
    # Perfect prediction line
    min_val = min(ground_truth.min(), predictions.min())
    max_val = max(ground_truth.max(), predictions.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    
    ax2.set_xlabel('Ground Truth')
    ax2.set_ylabel('Predictions')
    ax2.set_title('Prediction vs Ground Truth')
    ax2.legend()
    
    fig.suptitle(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_masking_comparison(
    importance: Optional[Any] = None,
    temperature: float = 1.0,
    strength: float = 1.0,
    hard_threshold: float = 0.5,
    n_params: int = 500,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 10),
) -> plt.Figure:
    """Compare hard masking vs soft masking on parameter importance scores.

    If no importance is provided, synthetic scores are generated from a
    mixture of two Gaussians (mimicking low- and high-importance groups).

    Parameters
    ----------
    importance : array-like [M], optional
        Raw importance scores per parameter.  If None, synthetic data is used.
    temperature : float
        Temperature for the soft-mask tanh transform (lower = sharper).
    strength : float
        Scaling factor for the soft mask (0 = no masking, 1 = full masking).
    hard_threshold : float
        Threshold on the normalized importance for hard masking (0-1).
    n_params : int
        Number of synthetic parameters when ``importance`` is None.
    save_path : str, optional
        If given, figure is saved to this path.
    figsize : tuple
        Figure size.

    Returns
    -------
    matplotlib.figure.Figure
    """
    # --- Prepare importance scores ---
    if importance is not None:
        if hasattr(importance, "detach"):
            importance = importance.detach().cpu().numpy()
        imp = np.asarray(importance, dtype=np.float64).flatten()
    else:
        rng = np.random.RandomState(42)
        low_group = rng.normal(loc=0.2, scale=0.15, size=int(n_params * 0.6))
        high_group = rng.normal(loc=0.8, scale=0.15, size=int(n_params * 0.4))
        imp = np.clip(np.concatenate([low_group, high_group]), 0, None)

    # --- Standardize ---
    mean, std = imp.mean(), imp.std() + 1e-6
    standardized = (imp - mean) / std

    # --- Soft mask ---
    soft_mask = (np.tanh(standardized / temperature) + 1) / 2
    soft_gradient_scale = 1.0 - strength * soft_mask  # what multiplies the gradient

    # --- Hard mask ---
    hard_mask = (soft_mask >= hard_threshold).astype(float)
    hard_gradient_scale = 1.0 - hard_mask  # 0 = frozen, 1 = free

    # --- Sort by importance for cleaner plots ---
    order = np.argsort(imp)
    imp_sorted = imp[order]
    soft_sorted = soft_gradient_scale[order]
    hard_sorted = hard_gradient_scale[order]
    soft_mask_sorted = soft_mask[order]
    hard_mask_sorted = hard_mask[order]
    x = np.arange(len(imp))

    # --- Plot ---
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # (1) Importance distribution
    ax = axes[0, 0]
    ax.hist(imp, bins=40, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(mean, color="red", linestyle="--", label=f"Mean={mean:.3f}")
    ax.set_xlabel("Raw Importance")
    ax.set_ylabel("Count")
    ax.set_title("(a) Parameter Importance Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (2) Mask values (soft vs hard)
    ax = axes[0, 1]
    ax.scatter(x, soft_mask_sorted, s=4, alpha=0.6, color="purple", label="Soft mask")
    ax.scatter(x, hard_mask_sorted, s=4, alpha=0.6, color="orange", label="Hard mask")
    ax.axhline(hard_threshold, color="orange", linestyle=":", alpha=0.5,
               label=f"Threshold={hard_threshold}")
    ax.set_xlabel("Parameter (sorted by importance)")
    ax.set_ylabel("Mask Value")
    ax.set_title("(b) Mask Values: Soft vs Hard")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (3) Gradient scaling factor
    ax = axes[1, 0]
    ax.fill_between(x, soft_sorted, alpha=0.3, color="purple")
    ax.plot(x, soft_sorted, color="purple", linewidth=1.5,
            label=f"Soft (T={temperature}, s={strength})")
    ax.step(x, hard_sorted, color="orange", linewidth=1.5, where="mid",
            label="Hard (binary)")
    ax.set_xlabel("Parameter (sorted by importance)")
    ax.set_ylabel("Gradient Scale (1 - mask)")
    ax.set_title("(c) Gradient Scaling: How Much Each Param Can Update")
    ax.set_ylim(-0.05, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (4) Side-by-side bar: effect on a single gradient
    ax = axes[1, 1]
    demo_x = np.linspace(-3, 3, 200)
    demo_soft = (np.tanh(demo_x / temperature) + 1) / 2
    demo_hard = (demo_x >= 0).astype(float)
    demo_soft_scale = 1.0 - strength * demo_soft
    demo_hard_scale = 1.0 - demo_hard

    ax.plot(demo_x, demo_soft_scale, color="purple", linewidth=2.5,
            label=f"Soft (T={temperature})")
    ax.plot(demo_x, demo_hard_scale, color="orange", linewidth=2.5,
            linestyle="--", label="Hard")
    ax.set_xlabel("Standardized Importance")
    ax.set_ylabel("Gradient Scale (1 - mask)")
    ax.set_title("(d) Transfer Function: Importance → Gradient Scale")
    ax.set_ylim(-0.15, 1.15)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Hard Masking vs Soft Masking for Continual Fine-tuning",
        fontsize=14, y=1.01,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig


def plot_moment_encoder_importance(
    importance: Dict[str, Any],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 10),
) -> plt.Figure:
    """Plot DAS importance scores per MOMENT encoder block.

    Creates a multi-panel figure:
      (a) Stacked bar chart -- mean importance per block by component.
      (b) Heatmap -- individual parameter importance across blocks.
      (c) Bar chart -- non-encoder components (patch_embedding, head, etc.).
      (d) Grouped bar chart -- component comparison across blocks.

    Parameters
    ----------
    importance : dict
        ``model.importance`` dictionary mapping parameter names to tensors.
    save_path : str, optional
        If given, figure is saved to this path.
    figsize : tuple
        Figure size.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import re

    # ── 1. Parse importance into categories ──
    block_data: Dict[int, Dict[str, List[float]]] = {}
    non_encoder: Dict[str, float] = {}

    component_map = {
        "SelfAttention": "Attention",
        "layer_norm": "LayerNorm",
        "DenseReluDense": "MLP",
    }

    for name, tensor in importance.items():
        if hasattr(tensor, "detach"):
            val = tensor.detach().cpu().float().abs().mean().item()
        else:
            val = float(np.abs(np.asarray(tensor)).mean())

        m = re.search(r"encoder\.block\.(\d+)\.layer\.\d+\.(\w+)", name)
        if m:
            block_idx = int(m.group(1))
            raw_component = m.group(2)
            component = component_map.get(raw_component, raw_component)
            if block_idx not in block_data:
                block_data[block_idx] = {}
            if component not in block_data[block_idx]:
                block_data[block_idx][component] = []
            block_data[block_idx][component].append(val)
        else:
            short = name.split(".")[-2] + "." + name.split(".")[-1] if "." in name else name
            non_encoder[short] = val

    if not block_data:
        print("No encoder block parameters found in importance dict.")
        print(f"  Keys: {list(importance.keys())[:10]}...")
        return plt.figure()

    n_blocks = max(block_data.keys()) + 1
    canonical_order = ["Attention", "MLP", "LayerNorm"]
    all_components = sorted(
        {c for bd in block_data.values() for c in bd},
        key=lambda c: canonical_order.index(c) if c in canonical_order else 99,
    )

    block_means: Dict[int, Dict[str, float]] = {}
    for b in range(n_blocks):
        block_means[b] = {}
        for comp in all_components:
            vals = block_data.get(b, {}).get(comp, [0.0])
            block_means[b][comp] = float(np.mean(vals))

    # ── 2. Heatmap data ──
    param_labels = []
    for comp in all_components:
        if comp == "Attention":
            param_labels.extend(["Attn.q", "Attn.k", "Attn.v", "Attn.o"])
        elif comp == "MLP":
            param_labels.extend(["MLP.wi_0", "MLP.wi_1", "MLP.wo"])
        elif comp == "LayerNorm":
            param_labels.extend(["LN.attn", "LN.mlp"])

    heatmap = np.zeros((n_blocks, len(param_labels)))
    for b in range(n_blocks):
        col = 0
        for comp in all_components:
            if comp == "Attention":
                for suffix in ["q", "k", "v", "o"]:
                    key = f"encoder.block.{b}.layer.0.SelfAttention.{suffix}.weight"
                    if key in importance:
                        t = importance[key]
                        heatmap[b, col] = (
                            t.detach().cpu().float().abs().mean().item()
                            if hasattr(t, "detach")
                            else float(np.abs(np.asarray(t)).mean())
                        )
                    col += 1
            elif comp == "MLP":
                for suffix in ["wi_0", "wi_1", "wo"]:
                    key = f"encoder.block.{b}.layer.1.DenseReluDense.{suffix}.weight"
                    if key in importance:
                        t = importance[key]
                        heatmap[b, col] = (
                            t.detach().cpu().float().abs().mean().item()
                            if hasattr(t, "detach")
                            else float(np.abs(np.asarray(t)).mean())
                        )
                    col += 1
            elif comp == "LayerNorm":
                for layer_idx in [0, 1]:
                    key = f"encoder.block.{b}.layer.{layer_idx}.layer_norm.weight"
                    if key in importance:
                        t = importance[key]
                        heatmap[b, col] = (
                            t.detach().cpu().float().abs().mean().item()
                            if hasattr(t, "detach")
                            else float(np.abs(np.asarray(t)).mean())
                        )
                    col += 1

    # ── 3. Plot ──
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.35, wspace=0.3)

    comp_colors = {"Attention": "#4C72B0", "MLP": "#DD8452", "LayerNorm": "#55A868"}

    # (a) Stacked bar
    ax_bar = fig.add_subplot(gs[0, 0])
    x = np.arange(n_blocks)
    bottoms = np.zeros(n_blocks)
    for comp in all_components:
        vals = np.array([block_means[b].get(comp, 0.0) for b in range(n_blocks)])
        ax_bar.bar(x, vals, bottom=bottoms, label=comp,
                   color=comp_colors.get(comp, "gray"), edgecolor="white", linewidth=0.5)
        bottoms += vals
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"Block {i}" for i in range(n_blocks)], fontsize=8)
    ax_bar.set_ylabel("Mean |Importance|")
    ax_bar.set_title("(a) Importance by Encoder Block (stacked)")
    ax_bar.legend(fontsize=8)
    ax_bar.grid(True, alpha=0.3, axis="y")

    # (b) Heatmap
    ax_heat = fig.add_subplot(gs[0, 1])
    heatmap_norm = heatmap / heatmap.max() if heatmap.max() > 0 else heatmap
    im = ax_heat.imshow(heatmap_norm, cmap="YlOrRd", aspect="auto", origin="upper")
    ax_heat.set_xticks(range(len(param_labels)))
    ax_heat.set_xticklabels(param_labels, fontsize=7, rotation=45, ha="right")
    ax_heat.set_yticks(range(n_blocks))
    ax_heat.set_yticklabels([f"Block {i}" for i in range(n_blocks)], fontsize=8)
    ax_heat.set_title("(b) Per-Parameter Importance Heatmap")
    plt.colorbar(im, ax=ax_heat, label="Normalized Importance", shrink=0.8)

    # (c) Non-encoder components
    ax_other = fig.add_subplot(gs[1, 0])
    if non_encoder:
        sorted_ne = sorted(non_encoder.items(), key=lambda x: x[1], reverse=True)
        ne_names = [n for n, _ in sorted_ne]
        ne_vals = [v for _, v in sorted_ne]
        ax_other.barh(range(len(ne_names)), ne_vals, color="steelblue",
                      edgecolor="white", linewidth=0.5)
        ax_other.set_yticks(range(len(ne_names)))
        ax_other.set_yticklabels(ne_names, fontsize=8)
        ax_other.set_xlabel("Mean |Importance|")
        ax_other.set_title("(c) Non-Encoder Parameters")
        ax_other.grid(True, alpha=0.3, axis="x")
    else:
        ax_other.text(0.5, 0.5, "No non-encoder params", ha="center", va="center",
                      transform=ax_other.transAxes)
        ax_other.set_title("(c) Non-Encoder Parameters")

    # (d) Grouped bar
    ax_group = fig.add_subplot(gs[1, 1])
    bar_width = 0.25
    for i, comp in enumerate(all_components):
        vals = np.array([block_means[b].get(comp, 0.0) for b in range(n_blocks)])
        ax_group.bar(x + i * bar_width, vals, bar_width, label=comp,
                     color=comp_colors.get(comp, "gray"), edgecolor="white", linewidth=0.5)
    ax_group.set_xticks(x + bar_width * (len(all_components) - 1) / 2)
    ax_group.set_xticklabels([f"B{i}" for i in range(n_blocks)], fontsize=8)
    ax_group.set_ylabel("Mean |Importance|")
    ax_group.set_title("(d) Importance by Component Type (grouped)")
    ax_group.legend(fontsize=8)
    ax_group.grid(True, alpha=0.3, axis="y")

    fig.suptitle("MOMENT DAS: Encoder Importance Analysis", fontsize=14, y=1.01)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved to {save_path}")

    return fig
