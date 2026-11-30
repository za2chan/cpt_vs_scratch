#!/usr/bin/env python3
"""Memorization Diagnostic for Fixed-Mask vs Random-Mask Pretraining (MOMENT-1-small).

Evaluates masked MSE on 50,000 fixed-seed training windows drawn from the 1/8 training subset
(guaranteed to be seen in BOTH 1/8 and full-corpus runs):
  (a) Fixed training mask: SeedSequence([seed=0, FIXED_MASK_TAG=5, orig_window_idx])
  (b) Fresh independent mask: SeedSequence([seed=0, FRESH_MASK_TAG=7, orig_window_idx])
Records (b) - (a) for fixed-mask decay checkpoints (1/8: 1k..32k, full: 2k..32k) AND
matching existing random-mask s0 control checkpoints (read-only).

Supports --arm {A1,A2,ALL} so Server 1 (A1) and Server 3 (A2) run independently without file collision.
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CPT_ROOT = HERE.parent
TRAIN_DIR = CPT_ROOT / "train"
LARGE_DIR = CPT_ROOT / "large_cpt_64k"

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LARGE_DIR))
sys.path.insert(0, str(TRAIN_DIR))

from data import WindowCache, input_mask, read_rows, short_hash         # noqa: E402
from fast_t5 import patch_t5_fast                                       # noqa: E402
from train import atomic_json, build_model, masked_loss                 # noqa: E402
from train_small_fast import FIXED_MASK_TAG, fixed_patch_mask, fixed_subset_indices  # noqa: E402

MEMO_SAMPLE_SEED = 20261130
MEMO_SAMPLE_TAG = 6
FRESH_MASK_TAG = 7

BUDGETS_0125 = (1000, 2000, 4000, 8000, 16000, 32000)
BUDGETS_FULL = (2000, 4000, 8000, 16000, 32000)


def sample_train_windows(cache, n_windows=50000):
    """Draw n_windows fixed-seed original corpus indices from the 1/8 training subset (sorted)."""
    sub_idx = fixed_subset_indices(cache.n_train, 0.125)
    rng = np.random.default_rng(np.random.SeedSequence([MEMO_SAMPLE_SEED, MEMO_SAMPLE_TAG]))
    chosen = rng.choice(sub_idx, size=min(n_windows, len(sub_idx)), replace=False)
    return np.sort(chosen)


@torch.no_grad()
def eval_masked_mse(model, x_all, im_all, pm_all, device, batch_size=2048):
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    count = torch.zeros((), device=device, dtype=torch.float64)
    n = len(x_all)
    for i in range(0, n, batch_size):
        batch = {
            "x": torch.from_numpy(x_all[i:i + batch_size]),
            "input_mask": torch.from_numpy(im_all[i:i + batch_size]),
            "patch_mask": torch.from_numpy(pm_all[i:i + batch_size]),
        }
        _, s, c = masked_loss(model, batch, device)
        total += s.double()
        count += c.double()
    return float(total / count)


def build_checkpoint_specs(arm_filter="ALL"):
    """Fixed-mask decay ckpts + matching random-mask s0 controls (read-only) for requested arm(s)."""
    arms = ["A1", "A2"] if arm_filter == "ALL" else [arm_filter]
    specs = []
    for arm_code in arms:
        arm_name = "cpt" if arm_code == "A1" else "scratch"
        # 1) Fixed mask 1/8 (1k..32k)
        for b in BUDGETS_0125:
            specs.append({
                "label": f"fixed_f0.125_{arm_code}_s0_N{b}",
                "mask_mode": "fixed", "data_frac": 0.125, "arm": arm_name, "arm_code": arm_code,
                "lr": "1e-3", "train_seed": 0, "steps": b,
                "ckpt": str(HERE / f"runs/fixed_f0.125_{arm_code}_s0/models" / f"model_N{b:06d}.pth"),
            })
        # 2) Fixed mask full (2k..32k)
        for b in BUDGETS_FULL:
            specs.append({
                "label": f"fixed_f1.0_{arm_code}_s0_N{b}",
                "mask_mode": "fixed", "data_frac": 1.0, "arm": arm_name, "arm_code": arm_code,
                "lr": "1e-3", "train_seed": 0, "steps": b,
                "ckpt": str(HERE / f"runs/fixed_f1.0_{arm_code}_s0/models" / f"model_N{b:06d}.pth"),
            })
        # 3) Control: Random mask 1/8 s0 (1k..32k, existing read-only)
        for b in BUDGETS_0125:
            specs.append({
                "label": f"f0.125_{arm_code}_s0_N{b}",
                "mask_mode": "random", "data_frac": 0.125, "arm": arm_name, "arm_code": arm_code,
                "lr": "1e-3", "train_seed": 0, "steps": b,
                "ckpt": str(CPT_ROOT / f"data_scaling_125/runs/f0.125_{arm_code}_s0/models" / f"model_N{b:06d}.pth"),
            })
        # 4) Control: Random mask full s0 (2k..32k, existing read-only)
        for b in BUDGETS_FULL:
            specs.append({
                "label": f"{arm_code}_lr1e-3_s0_N{b}",
                "mask_mode": "random", "data_frac": 1.0, "arm": arm_name, "arm_code": arm_code,
                "lr": "1e-3", "train_seed": 0, "steps": b,
                "ckpt": str(CPT_ROOT / f"train/runs/main/{arm_code}_s0_lr1e-3/models" / f"model_N{b:06d}.pth"),
            })
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=["A1", "A2", "ALL"], default="ALL")
    ap.add_argument("--n-windows", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=0, help="Training seed used for fixed mask generation")
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--skip-missing", action="store_true", help="Skip checkpoints that do not exist yet")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    suffix = "" if args.arm == "ALL" else f"_{args.arm}"
    out_csv = Path(args.out_csv) if args.out_csv else (HERE / f"results/memorization_diagnostic{suffix}.csv")
    out_json = Path(args.out_json) if args.out_json else (HERE / f"results/memorization_diagnostic{suffix}.json")

    device = torch.device(args.device)
    cache = WindowCache(args.cache) if args.cache else WindowCache()
    spe_0125 = len(fixed_subset_indices(cache.n_train, 0.125)) // 2048
    spe_1000 = cache.n_train // 2048

    t0 = time.time()
    orig_idx = sample_train_windows(cache, args.n_windows)
    obs = cache.observed["train"][orig_idx]
    x_all = read_rows(cache.windows("train"), orig_idx)
    im_all = input_mask(obs)
    pm_fixed = fixed_patch_mask(obs, orig_idx, args.seed, tag=FIXED_MASK_TAG)
    pm_fresh = fixed_patch_mask(obs, orig_idx, args.seed, tag=FRESH_MASK_TAG)

    both_masked = ((pm_fixed == 0) & (pm_fresh == 0)).sum()
    fixed_masked = (pm_fixed == 0).sum()
    overlap_rate = float(both_masked / fixed_masked)
    exact_same_rows = int(np.all(pm_fixed == pm_fresh, axis=1).sum())
    print(
        f"[memo-prep arm={args.arm}] {len(orig_idx)} train windows loaded in {time.time() - t0:.1f}s | "
        f"idx_hash={short_hash(orig_idx)} | mask_a_hash={short_hash(pm_fixed)} | mask_b_hash={short_hash(pm_fresh)} | "
        f"overlap={overlap_rate:.4f} (expected ~0.30) | identical_rows={exact_same_rows}",
        flush=True,
    )

    specs = build_checkpoint_specs(args.arm)
    model = build_model("A1", args.seed).to(device)
    counts = patch_t5_fast(model.encoder)
    model.eval()
    print(f"[memo-model] MOMENT-1-small FastT5 ready ({counts})", flush=True)

    rows = []
    for sp in specs:
        ckpt_p = Path(sp["ckpt"])
        if not ckpt_p.exists():
            if args.skip_missing:
                print(f"  [SKIP missing] {sp['label']} ({ckpt_p})", flush=True)
                continue
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_p}")

        ts = time.time()
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        model.load_state_dict(state, strict=True)
        mse_a = eval_masked_mse(model, x_all, im_all, pm_fixed, device, args.batch_size)
        mse_b = eval_masked_mse(model, x_all, im_all, pm_fresh, device, args.batch_size)
        gap = mse_b - mse_a
        spe = spe_0125 if sp["data_frac"] < 0.5 else spe_1000
        epochs = sp["steps"] / spe
        row = {
            "label": sp["label"],
            "mask_mode": sp["mask_mode"],
            "data_frac": sp["data_frac"],
            "arm": sp["arm"],
            "arm_code": sp["arm_code"],
            "lr": sp["lr"],
            "train_seed": sp["train_seed"],
            "steps": sp["steps"],
            "epochs": round(epochs, 3),
            "n_windows": len(orig_idx),
            "mse_fixed_mask": mse_a,
            "mse_fresh_mask": mse_b,
            "memo_gap_b_minus_a": gap,
            "ckpt_path": str(ckpt_p),
        }
        rows.append(row)
        print(
            f"  {sp['label']:26s} (arm={sp['arm_code']}, mode={sp['mask_mode']:6s}, frac={sp['data_frac']:5.3f}, ep={epochs:5.2f}) | "
            f"(a) fixed={mse_a:.6f}  (b) fresh={mse_b:.6f}  (b)-(a)={gap:+.6f}  ({time.time() - ts:.2f}s)",
            flush=True,
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "label", "mask_mode", "data_frac", "arm", "arm_code", "lr", "train_seed",
        "steps", "epochs", "n_windows", "mse_fixed_mask", "mse_fresh_mask", "memo_gap_b_minus_a", "ckpt_path",
    ]
    tmp_csv = out_csv.with_name(out_csv.name + f".{os.getpid()}.tmp")
    with open(tmp_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp_csv, out_csv)

    atomic_json(out_json, {
        "arm": args.arm,
        "n_windows": len(orig_idx),
        "sample_seed": MEMO_SAMPLE_SEED,
        "sample_tag": MEMO_SAMPLE_TAG,
        "fixed_mask_tag": FIXED_MASK_TAG,
        "fresh_mask_tag": FRESH_MASK_TAG,
        "orig_idx_hash": short_hash(orig_idx),
        "mask_a_hash": short_hash(pm_fixed),
        "mask_b_hash": short_hash(pm_fresh),
        "mask_overlap_rate": overlap_rate,
        "rows": rows,
    })
    print(f"\n[MEMO DONE arm={args.arm}] Saved {len(rows)} rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
