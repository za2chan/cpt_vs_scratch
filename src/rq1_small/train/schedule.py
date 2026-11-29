"""WSD learning-rate schedule.

Steps are 0-based optimizer steps; the LR returned for step k is used for the k-th update.
The warmup+stable path takes no budget argument, so it cannot depend on the largest budget.
A budget-N model branches from the stable state after branch_step(N) = 0.9N updates and runs
the remaining 0.1N updates with cosine decay from the peak to final_ratio * peak.
"""
import math

WARMUP = 500
DECAY_FRAC = 0.1
FINAL_RATIO = 0.1


def stable_lr(step, peak, warmup=WARMUP):
    return peak * min(1.0, (step + 1) / warmup)


def branch_step(budget, decay_frac=DECAY_FRAC):
    decay = budget * decay_frac
    if abs(decay - round(decay)) > 1e-9:
        raise ValueError(f'budget {budget} x {decay_frac} is not an integer number of steps')
    return budget - int(round(decay))


def decay_lr(step, budget, peak, decay_frac=DECAY_FRAC, final_ratio=FINAL_RATIO):
    start = branch_step(budget, decay_frac)
    if not start <= step < budget:
        raise ValueError(f'step {step} outside decay window [{start}, {budget})')
    progress = (step - start + 1) / (budget - start)
    end = peak * final_ratio
    return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * progress))
