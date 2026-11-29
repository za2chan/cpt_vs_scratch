#!/usr/bin/env python3
"""0.125 (1/8) data-scaling training wrapper around ../train/ (RQ1 protocol).

Keeps ../train/{train,data,schedule}.py untouched so existing RQ1 run hashes remain intact.
Guarantees:
  - Fixed permutation subset (SUBSET_SEED=20261121), independent of training seed (0, 1, 2).
    All 3 seeds train on the exact same 1/8 (~1.51M windows, ~736 steps/epoch at BS=2048).
  - Exact same full validation set (750k windows) as the 1.0 RQ1 runs.
  - Fixed warmup=500, peak_lr=1e-3, WSD branching at 0.9*N -> cosine decay to 0.1*peak_lr.
  - Full crash-recovery and resume safety.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent / 'train'
sys.path.insert(0, str(TRAIN_DIR))

from data import ORDER_TAG, TrainStream, WindowCache, short_hash        # noqa: E402
from schedule import DECAY_FRAC, FINAL_RATIO, branch_step, decay_lr, stable_lr  # noqa: E402
from train import (                                                     # noqa: E402
    DROPOUT_TAG, HF_REPO, HF_REVISION, atomic_json, atomic_save,
    build_model, capture_state, derived_seed, evaluate, file_sha,
    loader_generator, make_optimizer, masked_loss, prewarm,
    restore_state, save_eval_model, timing_summary, truncate_log,
)

SUBSET_SEED = 20261121


def fixed_subset_indices(n_train, data_frac):
    """Deterministic subset independent of training seed (nested across data_frac)."""
    if data_frac >= 1.0 - 1e-12:
        return None
    if not (0.0 < data_frac <= 1.0):
        raise ValueError(f'data_frac must be in (0, 1], got {data_frac}')
    rng = np.random.default_rng(np.random.SeedSequence([SUBSET_SEED]))
    perm = rng.permutation(n_train)
    k = int(round(n_train * data_frac))
    return np.sort(perm[:k])


class SubsetTrainStream(TrainStream):
    """TrainStream over a fixed subset of train window indices."""

    def __init__(self, cache, seed, batch_size, start, stop, subset_idx=None):
        self.cache, self.seed, self.batch_size, self.start, self.stop = cache, seed, batch_size, start, stop
        self.subset_idx = subset_idx
        self.n_effective = len(subset_idx) if subset_idx is not None else cache.n_train
        self.steps_per_epoch = self.n_effective // batch_size
        if self.steps_per_epoch < 1:
            raise ValueError(f'batch_size {batch_size} larger than effective train split {self.n_effective}')
        self._perm_epoch, self._perm = None, None

    def permutation(self, epoch):
        if self._perm_epoch != epoch:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, ORDER_TAG, epoch]))
            p = rng.permutation(self.n_effective)
            self._perm = self.subset_idx[p] if self.subset_idx is not None else p
            self._perm_epoch = epoch
        return self._perm


def scaling_code_sha():
    files = [HERE / 'train_125.py', TRAIN_DIR / 'train.py', TRAIN_DIR / 'data.py', TRAIN_DIR / 'schedule.py']
    return hashlib.sha256(json.dumps([(p.name, file_sha(p)) for p in files]).encode()).hexdigest()


class ScalingRun:
    def __init__(self, args, cache, subset_idx):
        self.dir = Path(args.run_dir)
        self.args = args
        n_eff = len(subset_idx) if subset_idx is not None else cache.n_train
        self.identity = {
            'arm': args.arm, 'seed': args.seed, 'peak_lr': args.peak_lr, 'batch_size': args.batch_size,
            'weight_decay': args.weight_decay, 'clip': args.clip, 'warmup': args.warmup,
            'decay_frac': DECAY_FRAC, 'final_ratio': FINAL_RATIO, 'hf_repo': HF_REPO,
            'hf_revision': HF_REVISION, 'cache': cache.identity(), 'torch': torch.__version__,
            'data_frac': args.data_frac, 'n_train_eff': n_eff,
            'subset_seed': SUBSET_SEED if subset_idx is not None else None,
            'subset_hash': short_hash(subset_idx) if subset_idx is not None else 'full',
        }
        self.code = scaling_code_sha()
        path = self.dir / 'run.json'
        if path.exists():
            known = json.loads(path.read_text())
            if known['identity'] != self.identity:
                diff = {k: (known['identity'].get(k), v)
                        for k, v in self.identity.items() if known['identity'].get(k) != v}
                if args.allow_torch_change and set(diff) == {'torch'}:
                    change = {'from': diff['torch'][0], 'to': diff['torch'][1], 'host': platform.node(),
                              'cmd': args.cmd, 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
                    known.setdefault('torch_changes', []).append(change)
                    atomic_json(path, known)
                    print(f'WARNING: resuming {self.dir} with torch {change["to"]}', flush=True)
                else:
                    raise ValueError(f'{self.dir}: run identity differs {diff}')
            if known['code_sha256'] != self.code and not args.allow_code_change:
                raise ValueError(f'{self.dir}: code changed since run started (use --allow-code-change)')
        else:
            atomic_json(path, {'identity': self.identity, 'code_sha256': self.code, 'host': platform.node(),
                               'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})

    def state_path(self, step):
        return self.dir / 'states' / f'step_{step:06d}.pt'

    def latest_path(self, tag):
        return self.dir / 'states' / f'latest_{tag}.pt'

    def log_path(self, tag):
        return self.dir / 'logs' / f'steps_{tag}.jsonl'


def train_steps_scaling(model, opt, run, cache, subset_idx, device, start, stop, lr_fn, tag, keep=(), on_keep=None):
    a = run.args
    stream = SubsetTrainStream(cache, a.seed, a.batch_size, start, stop, subset_idx=subset_idx)
    loader = DataLoader(stream, batch_size=None, shuffle=False, num_workers=a.num_workers,
                        pin_memory=device.type == 'cuda', prefetch_factor=2 if a.num_workers else None,
                        generator=loader_generator())
    log_path = run.log_path(tag)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    truncate_log(log_path, start)
    log = open(log_path, 'a')
    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    timings = []
    t_prev = time.time()
    try:
        for batch in loader:
            step = batch['step']
            lr = lr_fn(step)
            for g in opt.param_groups:
                g['lr'] = lr
            loss, _, _ = masked_loss(model, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at step {step}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f'non-finite gradient norm at step {step}')
            opt.step()
            done = step + 1
            now = time.time()
            timings.append(now - t_prev)
            t_prev = now
            rec = {'step': step, 'epoch': batch['epoch'], 'lr': lr, 'loss': float(loss.detach()),
                   'grad_norm': grad_norm, 'clipped': grad_norm > a.clip,
                   'idx': batch['idx_hash'], 'mask': batch['mask_hash'], 'sec': timings[-1]}
            if a.val_every and done % a.val_every == 0:
                rec['val_subset'] = evaluate(model, cache, device, a.batch_size, a.val_subset)
                t_prev = time.time()
            log.write(json.dumps(rec) + '\n')
            if done % 50 == 0 or done == stop:
                log.flush()
                print(f'[{tag}] step {done}/{stop} (ep {done / stream.steps_per_epoch:.2f}) '
                      f'loss {rec["loss"]:.5f} lr {lr:.3e} gnorm {grad_norm:.3f} '
                      f'{np.mean(timings[-50:]):.3f}s/step', flush=True)
            if done in keep and on_keep is not None:
                log.flush()
                on_keep(done)
                t_prev = time.time()
            elif a.save_every and done % a.save_every == 0 and done != stop:
                atomic_save(capture_state(done, model, opt, run, tag), run.latest_path(tag))
                t_prev = time.time()
    finally:
        log.close()
    return timings


def cmd_stable(args, run, cache, subset_idx, device):
    model = build_model(args.arm, args.seed).to(device)
    opt = make_optimizer(model, args.peak_lr, args.weight_decay)
    keep = sorted(set(args.keep) | {args.until})
    saved = (sorted(int(p.stem.split('_')[1]) for p in (run.dir / 'states').glob('step_*.pt'))
             if (run.dir / 'states').exists() else [])
    latest = run.latest_path('stable')
    candidates = [(s, run.state_path(s)) for s in saved if s <= args.until]
    if latest.exists():
        candidates.append((torch.load(latest, map_location='cpu', weights_only=False)['step'], latest))
    start = 0
    if candidates:
        start, path = max(candidates)
        start = restore_state(torch.load(path, map_location='cpu', weights_only=False), model, opt, run)
        print(f'Resumed stable from step {start} ({path.name})', flush=True)
    else:
        torch.manual_seed(derived_seed(args.seed, DROPOUT_TAG))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(derived_seed(args.seed, DROPOUT_TAG))
        save_eval_model(model, run.dir / 'models' / 'model_N000000.pth', {**run.identity, 'budget': 0, 'step': 0})
    if start >= args.until:
        print(f'stable already at step {start} >= {args.until}', flush=True)
        return

    def on_keep(done):
        atomic_save(capture_state(done, model, opt, run, 'stable'), run.state_path(done))
        val = evaluate(model, cache, device, args.batch_size) if args.full_val else None
        with open(run.dir / 'logs' / 'val_full.jsonl', 'a') as f:
            f.write(json.dumps({'phase': 'stable', 'step': done, 'val_loss': val}) + '\n')
        print(f'  saved stable state at step {done}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)

    timings = train_steps_scaling(model, opt, run, cache, subset_idx, device, start, args.until,
                                  lambda s: stable_lr(s, args.peak_lr, warmup=args.warmup), 'stable', keep, on_keep)
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir / 'logs' / f'timing_stable_{start}_{args.until}.json', timing_summary(timings))


def cmd_decay(args, run, cache, subset_idx, device):
    budget = args.budget
    branch = branch_step(budget)
    if branch < args.warmup:
        print(f'WARNING: budget={budget} branches at {branch} < warmup={args.warmup}', flush=True)
    out = run.dir / 'models' / f'model_N{budget:06d}.pth'
    if out.exists():
        print(f'{out} exists; nothing to do', flush=True)
        return
    model = build_model(args.arm, args.seed).to(device)
    opt = make_optimizer(model, args.peak_lr, args.weight_decay)
    tag = f'decay_N{budget:06d}'
    latest = run.latest_path(tag)
    source = latest if latest.exists() else run.state_path(branch)
    if not source.exists():
        raise FileNotFoundError(f'{source}: run `stable --keep {branch}` first')
    start = restore_state(torch.load(source, map_location='cpu', weights_only=False), model, opt, run)
    print(f'Decay N={budget}: from step {start} ({source.name}) to {budget}', flush=True)
    timings = train_steps_scaling(model, opt, run, cache, subset_idx, device, start, budget,
                                  lambda s: decay_lr(s, budget, args.peak_lr), tag)
    val = evaluate(model, cache, device, args.batch_size) if args.full_val else None
    save_eval_model(model, out, {**run.identity, 'budget': budget, 'step': budget, 'branch_step': branch, 'val_loss': val})
    with open(run.dir / 'logs' / 'val_full.jsonl', 'a') as f:
        f.write(json.dumps({'phase': tag, 'step': budget, 'val_loss': val}) + '\n')
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir / 'logs' / f'timing_{tag}.json', timing_summary(timings))
    print(f'Saved {out}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--run-dir', required=True)
    a.add_argument('--arm', choices=['A1', 'A2'], required=True)
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--data-frac', type=float, default=0.125)
    a.add_argument('--warmup', type=int, default=500)
    a.add_argument('--peak-lr', type=float, default=1e-3)
    a.add_argument('--batch-size', type=int, default=2048)
    a.add_argument('--weight-decay', type=float, default=0.01)
    a.add_argument('--clip', type=float, default=1.0)
    a.add_argument('--num-workers', type=int, default=4)
    a.add_argument('--val-every', type=int, default=1000)
    a.add_argument('--val-subset', type=int, default=32768)
    a.add_argument('--no-full-val', dest='full_val', action='store_false')
    a.add_argument('--save-every', type=int, default=1000)
    a.add_argument('--cache', default=None)
    a.add_argument('--device', default='cuda')
    a.add_argument('--allow-code-change', action='store_true')
    a.add_argument('--allow-torch-change', action='store_true', default=True)
    a.add_argument('--no-prewarm', dest='prewarm', action='store_false')
    sub = a.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stable')
    s.add_argument('--until', type=int, required=True)
    s.add_argument('--keep', type=int, nargs='*', default=[])
    d = sub.add_parser('decay')
    d.add_argument('--budget', type=int, required=True)
    return a.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    cache = WindowCache(args.cache) if args.cache else WindowCache()
    subset_idx = fixed_subset_indices(cache.n_train, args.data_frac)
    n_eff = len(subset_idx) if subset_idx is not None else cache.n_train
    print(f'Data scaling: frac={args.data_frac} n_train={n_eff}/{cache.n_train} '
          f'({n_eff // args.batch_size} steps/ep) warmup={args.warmup} '
          f'subset_hash={short_hash(subset_idx) if subset_idx is not None else "full"}', flush=True)
    run = ScalingRun(args, cache, subset_idx)
    if args.prewarm:
        prewarm(cache)
    {'stable': cmd_stable, 'decay': cmd_decay}[args.cmd](args, run, cache, subset_idx, device)


if __name__ == '__main__':
    main()
