"""
Milestone checkpoint saving during fine-tuning.

Saves head state_dict at specified training progress percentages
(e.g., 1%, 5%, 20%, 50%) for later learning curve analysis.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Set

import torch
import torch.nn as nn


class MilestoneTracker:
    """Track training progress and save head checkpoints at milestones."""

    def __init__(
        self,
        total_steps: int,
        milestone_pcts: List[float],
        save_dir: Optional[Path] = None,
    ):
        self.total_steps = total_steps
        self.save_dir = save_dir
        # Convert percentages to step numbers
        self.milestone_steps = {
            pct: max(1, int(total_steps * pct))
            for pct in milestone_pcts
        }
        self.saved: Set[float] = set()

        if self.save_dir is not None:
            self.save_dir.mkdir(parents=True, exist_ok=True)

    def check_and_save(self, step: int, head: nn.Module) -> None:
        """Save head checkpoint if current step hits a milestone."""
        if self.save_dir is None:
            return
        for pct, target_step in self.milestone_steps.items():
            if pct not in self.saved and step >= target_step:
                pct_str = f"{int(pct * 100)}pct"
                path = self.save_dir / f"checkpoint_{pct_str}.pth"
                torch.save(head.state_dict(), path)
                print(f"    Saved milestone checkpoint: {pct_str} (step {step}/{self.total_steps})")
                self.saved.add(pct)

    def save_final(self, head: nn.Module) -> None:
        """Save the final (100%) checkpoint."""
        if self.save_dir is None:
            return
        path = self.save_dir / "checkpoint_100pct.pth"
        torch.save(head.state_dict(), path)
        print(f"    Saved final checkpoint: 100pct")
