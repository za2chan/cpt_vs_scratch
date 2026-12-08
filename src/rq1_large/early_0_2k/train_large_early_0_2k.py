#!/usr/bin/env python3
"""Fine-grained 0->2k WSD CPT trainer for MOMENT-1-Large (65-domain corpus).

Wraps train_large_wsd_fast.py without modifying any shared training code so active
runs on other servers keep identical code_sha256.

Protocol parity with MOMENT-1-Small probe_0_2k:
  - Runs the uninterrupted warmup (0..500) + stable (500..2000) trajectory at
    peak_lr=3e-4, batch_size=2048 (mb=1024 x 2 exact grad accum), weight_decay=0.01,
    clip=1.0, 30% per-epoch random masking.
  - Saves compact model-only eval checkpoints (`models/model_stepNNNNNN.pth`, ~1.39 GB)
    at all requested steps: [0, 50, 100, 200, 400, 600, 800, 1000, 1500, 2000],
    measuring exact full 65-domain validation reconstruction loss (750,923 windows)
    at every checkpoint including step 0.
  - Optionally branches at step 1800 and runs standard 10% cosine decay (1800->2000)
    to also save `models/model_N002000_decayed.pth` (bridging to canonical WSD 2k),
    then removes the temporary 3.85 GB optimizer state to conserve disk space.
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', '/mnt/workspace/jaechan_lee/.cache/huggingface')

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent / 'train'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAIN_DIR))

from data import PATCH_LEN, TrainStream, WindowCache  # noqa: E402
from schedule import DECAY_FRAC, FINAL_RATIO, WARMUP, branch_step, decay_lr, stable_lr  # noqa: E402
from train import (  # noqa: E402
    DROPOUT_TAG, atomic_json, atomic_save, derived_seed,
    loader_generator, masked_loss, prewarm, restore_state, timing_summary, truncate_log,
)
import train_large_wsd_fast as TFAST  # noqa: E402

DEFAULT_STEPS = [0, 50, 100, 200, 400, 600, 800, 1000, 1500, 2000]


def append_val_record(val_log: Path, rec: dict):
    val_log.parent.mkdir(parents=True, exist_ok=True)
    with open(val_log, 'a') as f:
        f.write(json.dumps(rec) + '\n')


def load_existing_val_map(val_log: Path) -> dict:
    out = {}
    if not val_log.exists():
        return out
    for line in val_log.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        out[(r['phase'], int(r['step']))] = float(r['val_loss'])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--peak-lr', type=float, default=3e-4)
    ap.add_argument('--warmup', type=int, default=WARMUP)
    ap.add_argument('--batch-size', type=int, default=2048)
    ap.add_argument('--micro-batch-size', type=int, default=1024)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--steps', type=int, nargs='+', default=DEFAULT_STEPS)
    ap.add_argument('--also-decay-2k', action='store_true', default=True)
    ap.add_argument('--no-decay-2k', dest='also_decay_2k', action='store_false')
    ap.add_argument('--keep-branch-state', action='store_true', default=False,
                    help='Keep temporary 3.85GB step_001800.pt after decay finishes')
    ap.add_argument('--no-prewarm', dest='prewarm', action='store_false', default=True)
    ap.add_argument('--grad-ckpt', action='store_true', default=False)
    ap.add_argument('--no-compile', dest='compile', action='store_false', default=True)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    # Fill attributes expected by train_large_wsd_fast.LargeRun & train_steps_large
    args.val_every = 0
    args.val_subset = 32768
    args.full_val = True
    args.save_every = 0
    args.allow_code_change = True
    args.allow_torch_change = True
    args.cmd = 'early_0_2k'

    device = torch.device(args.device)
    cache = WindowCache(args.cache) if args.cache else WindowCache()
    run = TFAST.LargeRun(args, cache)
    if args.prewarm:
        prewarm(cache)

    steps = sorted(set(args.steps))
    until = max(steps)
    nonzero_steps = [s for s in steps if s > 0]
    branch_1800 = branch_step(2000) if (args.also_decay_2k and until >= 2000) else None
    keep_set = set(nonzero_steps)
    if branch_1800 is not None:
        keep_set.add(branch_1800)

    models_dir = run.dir / 'models'
    models_dir.mkdir(parents=True, exist_ok=True)
    val_log = run.dir / 'logs' / 'val_full.jsonl'
    existing_val = load_existing_val_map(val_log)

    # Check if all target checkpoints + val losses already exist
    all_stable_done = all(
        (models_dir / f'model_step{s:06d}.pth').exists() and ('stable', s) in existing_val
        for s in steps
    )
    decay_ckpt = models_dir / 'model_N002000_decayed.pth'
    decay_done = (not args.also_decay_2k) or (decay_ckpt.exists() and ('decay_N002000', 2000) in existing_val)

    if all_stable_done and decay_done:
        print(f'>>> All early 0->2k checkpoints and full val losses already complete in {run.dir}', flush=True)
        return

    print(f'>>> START Large CPT early 0->{until} (seed={args.seed}, lr={args.peak_lr}, B={args.batch_size}, mb={args.micro_batch_size})', flush=True)
    print(f'>>> Target steps: {steps}  |  also_decay_2k={args.also_decay_2k}  |  run_dir={run.dir}', flush=True)

    model = TFAST.build_large_cpt_fast(grad_ckpt=args.grad_ckpt).to(device)
    opt = TFAST.make_fast_optimizer(model, args.peak_lr, args.weight_decay, device)

    # Exact RNG initialization matching train_large_wsd_fast.cmd_stable
    torch.manual_seed(derived_seed(args.seed, DROPOUT_TAG))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(derived_seed(args.seed, DROPOUT_TAG))

    # Activate FastT5 before step 0 eval so step 0 val loss uses identical FastT5 eval kernel
    # (note: patch_t5_fast preserves clean state_dict keys)
    TFAST.activate_fast_encoder(model, args)

    # Step 0 checkpoint + full 65-domain val loss (before any optimizer update)
    if 0 in steps:
        p0 = models_dir / 'model_step000000.pth'
        t_v0 = time.time()
        if ('stable', 0) in existing_val and p0.exists():
            val0 = existing_val[('stable', 0)]
            print(f'  [step 0] already saved & validated: val_loss={val0:.6f}', flush=True)
        else:
            val0 = TFAST.evaluate_uncompiled(model, cache, device, min(args.micro_batch_size, args.batch_size))
            TFAST.save_eval_model_clean(
                model, p0,
                {**run.identity, 'phase': 'stable', 'step': 0, 'budget': 0, 'val_loss': val0},
            )
            append_val_record(val_log, {'phase': 'stable', 'step': 0, 'val_loss': val0, 'eval_sec': time.time() - t_v0})
            existing_val[('stable', 0)] = val0
            print(f'  [step 0] saved {p0.name}  full val {val0:.6f} ({time.time() - t_v0:.1f}s)', flush=True)

    if not all_stable_done or (args.also_decay_2k and not decay_done and not run.state_path(branch_1800).exists()):
        # Ensure RNG is strictly reset to step-0 start right before training loop
        # (evaluate_uncompiled does not consume dropout RNG in eval mode, but reset explicitly for 100% determinism)
        torch.manual_seed(derived_seed(args.seed, DROPOUT_TAG))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(derived_seed(args.seed, DROPOUT_TAG))

        def on_keep(done):
            if done in nonzero_steps:
                t_v = time.time()
                val = TFAST.evaluate_uncompiled(model, cache, device, min(args.micro_batch_size, args.batch_size))
                out_p = models_dir / f'model_step{done:06d}.pth'
                TFAST.save_eval_model_clean(
                    model, out_p,
                    {**run.identity, 'phase': 'stable', 'step': done, 'budget': done, 'val_loss': val},
                )
                append_val_record(val_log, {'phase': 'stable', 'step': done, 'val_loss': val, 'eval_sec': time.time() - t_v})
                print(f'  [step {done}] saved {out_p.name}  full val {val:.6f} ({time.time() - t_v:.1f}s)', flush=True)
            if branch_1800 is not None and done == branch_1800 and not decay_done:
                t_b = time.time()
                atomic_save(TFAST.capture_state_clean(done, model, opt, run, 'stable'), run.state_path(done))
                val_b = TFAST.evaluate_uncompiled(model, cache, device, min(args.micro_batch_size, args.batch_size))
                append_val_record(val_log, {'phase': 'stable', 'step': done, 'val_loss': val_b, 'eval_sec': time.time() - t_b})
                print(f'  [step {done}] saved branch state {run.state_path(done).name}  full val {val_b:.6f} ({time.time() - t_b:.1f}s)', flush=True)

        t_tr0 = time.time()
        timings = TFAST.train_steps_large(
            model, opt, run, cache, device, 0, until,
            lambda s: stable_lr(s, args.peak_lr, warmup=args.warmup),
            'stable', keep_set, on_keep,
        )
        atomic_json(run.dir / 'logs' / f'timing_stable_0_{until}.json', timing_summary(timings))
        print(f'>>> Finished stable 0->{until} in {(time.time() - t_tr0) / 60:.1f} min', flush=True)

    # Optional canonical WSD 10% decay (1800 -> 2000)
    if args.also_decay_2k and not decay_done:
        src = run.state_path(branch_1800)
        assert src.exists(), f'Missing branch state: {src}'
        del model, opt
        torch.cuda.empty_cache()

        model = TFAST.build_large_cpt_fast(grad_ckpt=args.grad_ckpt).to(device)
        opt = TFAST.make_fast_optimizer(model, args.peak_lr, args.weight_decay, device)
        start = restore_state(torch.load(src, map_location='cpu', weights_only=False), model, opt, run)
        assert start == branch_1800
        TFAST.activate_fast_encoder(model, args)
        print(f'>>> Starting canonical 10% cosine decay {start}->2000', flush=True)
        t_d0 = time.time()
        timings = TFAST.train_steps_large(
            model, opt, run, cache, device, start, 2000,
            lambda s: decay_lr(s, 2000, args.peak_lr),
            'decay_N002000',
        )
        t_vd = time.time()
        val_d = TFAST.evaluate_uncompiled(model, cache, device, min(args.micro_batch_size, args.batch_size))
        TFAST.save_eval_model_clean(
            model, decay_ckpt,
            {**run.identity, 'phase': 'decay_N002000', 'step': 2000, 'budget': 2000, 'branch_step': branch_1800, 'val_loss': val_d},
        )
        append_val_record(val_log, {'phase': 'decay_N002000', 'step': 2000, 'val_loss': val_d, 'eval_sec': time.time() - t_vd})
        atomic_json(run.dir / 'logs' / 'timing_decay_N002000.json', timing_summary(timings))
        print(f'>>> Saved {decay_ckpt.name}  full val {val_d:.6f} (total {(time.time() - t_d0) / 60:.1f} min)', flush=True)

        if not args.keep_branch_state and src.exists():
            src.unlink()
            print(f'>>> Removed temporary branch state {src.name} to conserve disk space', flush=True)

    print(f'>>> ALL DONE: {run.dir}', flush=True)


if __name__ == '__main__':
    main()
