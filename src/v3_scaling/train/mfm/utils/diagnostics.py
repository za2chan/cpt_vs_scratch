"""
Training diagnostics for MOMENT continued pretraining.

Tracks two signals per optimizer step:
  1. Gradient norm (pre-clip) — reveals LR health / clip rate.
  2. Per-update loss trajectory — reveals convergence and warmup behavior.

Usage:
    diagnostics = TrainDiagnostics(grad_clip_threshold=1.0, label="run_name")

    # Inside the training loop, after NaN check:
    diagnostics.record_micro_batch(raw_loss)

    # After clip_grad_norm_(), passing its return value:
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
    diagnostics.record_update(grad_norm)

    # At the end of training:
    print(diagnostics.summary())
    diagnostics.plot("diagnostics.png")
    diagnostics.save_json("diagnostics.json")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np


class TrainDiagnostics:
    """Accumulates per-update training diagnostics and generates plots / JSON."""

    def __init__(self, grad_clip_threshold: float, label: str = ""):
        self.grad_clip = grad_clip_threshold
        self.label = label

        self.grad_norms: List[float] = []
        self.update_losses: List[float] = []

        self._acc_loss: float = 0.0
        self._acc_micro_count: int = 0
        self.n_updates: int = 0
        self.n_clipped: int = 0

    # ------------------------------------------------------------------
    # Recording API
    # ------------------------------------------------------------------

    def record_micro_batch(self, raw_loss: float) -> None:
        """Call at every micro-batch (after NaN check, unscaled loss)."""
        self._acc_loss += raw_loss
        self._acc_micro_count += 1

    def record_update(self, grad_norm: float) -> None:
        """
        Call immediately after clip_grad_norm_() at every optimizer step.
        grad_norm is the pre-clip norm returned by clip_grad_norm_().
        """
        self.update_losses.append(self._acc_loss / max(1, self._acc_micro_count))
        self.grad_norms.append(float(grad_norm))
        self.n_updates += 1
        if grad_norm > self.grad_clip:
            self.n_clipped += 1
        self._acc_loss = 0.0
        self._acc_micro_count = 0

    # ------------------------------------------------------------------
    # Summary text
    # ------------------------------------------------------------------

    def summary(self) -> str:
        if self.n_updates == 0:
            return "[TrainDiagnostics] No updates recorded yet."

        gn = np.array(self.grad_norms)
        ul = np.array(self.update_losses)
        clip_rate = self.n_clipped / self.n_updates * 100

        lines = [
            "TrainDiagnostics (%s)  [%d updates]" % (self.label, self.n_updates),
            "  Grad norm (pre-clip): mean=%.4f  std=%.4f  max=%.4f  clip_thresh=%.2f" % (
                gn.mean(), gn.std(), gn.max(), self.grad_clip),
            "  Clip rate          : %d/%d = %.1f%%" % (
                self.n_clipped, self.n_updates, clip_rate),
            "  Update loss        : first=%.4f  last=%.4f  (window=10)" % (
                ul[:10].mean(), ul[-10:].mean()),
        ]

        if len(ul) >= 2:
            slope, _ = np.polyfit(np.arange(len(ul)), ul, 1)
            lines.append("  Loss slope (linear fit): %+.6f / update" % slope)

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Plot
    # ------------------------------------------------------------------

    def plot(self, save_path: str, smooth_window: int = 20) -> None:
        """Generate a 2-panel diagnostic plot and save to save_path."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
        except ImportError:
            print("[TrainDiagnostics] matplotlib not available — skipping plot.")
            return

        if self.n_updates == 0:
            print("[TrainDiagnostics] No data to plot.")
            return

        gn = np.array(self.grad_norms)
        ul = np.array(self.update_losses)
        steps = np.arange(1, len(gn) + 1)

        fig = plt.figure(figsize=(14, 7))
        fig.suptitle(
            "Training Diagnostics — %s  (%d updates, clip=%.2f)" % (
                self.label, self.n_updates, self.grad_clip),
            fontsize=13,
        )
        gs = gridspec.GridSpec(2, 1, hspace=0.45, top=0.92)

        # Panel 1: Grad norm + clip events
        ax1 = fig.add_subplot(gs[0])
        clip_events = gn > self.grad_clip
        ax1.plot(steps, gn, lw=0.8, color="darkorange", alpha=0.7, label="grad norm (pre-clip)")
        ax1.axhline(self.grad_clip, color="red", lw=1.5, ls="--",
                    label="clip threshold=%.2f" % self.grad_clip)
        ax1.scatter(
            steps[clip_events], gn[clip_events], color="red", s=10, zorder=5, alpha=0.6,
            label="clipped (%d/%d, %.1f%%)" % (clip_events.sum(), len(steps), clip_events.mean() * 100),
        )
        ax1.set_title(
            "Grad Norm Before Clipping  (clip rate=%.1f%%  mean=%.4f  max=%.4f)" % (
                clip_events.mean() * 100, gn.mean(), gn.max()),
            fontsize=11,
        )
        ax1.set_ylabel("Gradient norm")
        ax1.legend(fontsize=8, loc="upper right")
        ax1.grid(True, alpha=0.3)

        # Panel 2: Per-update loss + smooth + slope
        ax2 = fig.add_subplot(gs[1])
        ax2.plot(steps, ul, lw=0.6, color="gray", alpha=0.5, label="loss (per update)")

        if len(ul) >= smooth_window:
            kernel = np.ones(smooth_window) / smooth_window
            smooth = np.convolve(ul, kernel, mode="valid")
            ax2.plot(steps[smooth_window - 1:], smooth, lw=1.5, color="darkgreen",
                     label="smoothed (w=%d)" % smooth_window)

        if len(ul) >= 2:
            x = np.arange(len(ul))
            slope, intercept = np.polyfit(x, ul, 1)
            ax2.plot(steps, intercept + slope * x, lw=1.5, color="purple", ls="--",
                     label="linear fit  slope=%+.5f/step" % slope)

        n = len(ul)
        seg = max(2, n // 5)
        if n >= 4:
            slope_early, _ = np.polyfit(np.arange(seg), ul[:seg], 1)
            slope_late, _ = np.polyfit(np.arange(seg), ul[-seg:], 1)
            ax2.set_title("Per-update Loss  early slope=%+.5f  late slope=%+.5f" % (
                slope_early, slope_late), fontsize=11)
        else:
            ax2.set_title("Per-update Loss", fontsize=11)

        ax2.set_xlabel("Optimizer update step")
        ax2.set_ylabel("Loss")
        ax2.legend(fontsize=8, loc="upper right")
        ax2.grid(True, alpha=0.3)

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print("[TrainDiagnostics] Plot saved: %s" % save_path)

    # ------------------------------------------------------------------
    # JSON export
    # ------------------------------------------------------------------

    def save_json(self, save_path: str) -> None:
        """Save raw per-update arrays as JSON for external analysis."""
        gn = self.grad_norms
        data = {
            "label": self.label,
            "grad_clip_threshold": self.grad_clip,
            "n_updates": self.n_updates,
            "n_clipped": self.n_clipped,
            "clip_rate": self.n_clipped / max(1, self.n_updates),
            "grad_norms": gn,
            "update_losses": self.update_losses,
            "stats": {
                "grad_norm_mean": float(np.mean(gn)) if gn else 0,
                "grad_norm_max": float(np.max(gn)) if gn else 0,
            },
        }
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(data, f, indent=2)
        print("[TrainDiagnostics] JSON saved: %s" % save_path)
