#!/usr/bin/env python3
"""Fast WSD Pretraining for MOMENT-1-Large RQ2 (Domain Composition: M, B, MB x CPT/Scratch).

Matches:
  - Large FastT5 optimizations (grad_ckpt=False, mb=1024 x 2 = B=2048, patch_t5_fast, torch.compile, fused AdamW)
  - Exact MOMENT-1-Large CPT (A1_large) & Scratch (A2_large) initializations
  - Existing RQ2 v2 domain-split caches under /mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy/cache/
    ({M,B,MB}_v2_seq512, all sharing the exact 66,651-window R/M/B validation set)
  - Optional --subset-per-field (e.g. 500000 for MB=1M = 500k M + 500k B stratified by field)
    while default None uses the full cache (M=1M, B=1M, MB=2M, exact parity with Small RQ2)
  - Per-field (R, M, B) validation reconstruction loss logged automatically at each decay checkpoint
  - Full WSD resumability (run 1k..32k first, optionally extend 28.8k -> 57.6k -> 64k with zero wasted compute)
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
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
CPT_ROOT = HERE.parent
TRAIN_DIR = CPT_ROOT / 'train'
LARGE_DIR = CPT_ROOT / 'large_cpt_64k'

sys.path.insert(0, str(LARGE_DIR))
sys.path.insert(0, str(TRAIN_DIR))

from data import ORDER_TAG, PATCH_LEN, TrainStream, ValStream, WindowCache, short_hash  # noqa: E402
from fast_t5 import patch_t5_fast                                                       # noqa: E402
from schedule import DECAY_FRAC, FINAL_RATIO, WARMUP, branch_step, decay_lr, stable_lr  # noqa: E402
from train import (                                                                     # noqa: E402
    DROPOUT_TAG, INIT_TAG, NO_DECAY, atomic_json, atomic_save, derived_seed,
    evaluate, file_sha, loader_generator, masked_loss, prewarm,
    restore_state, timing_summary, truncate_log,
)

HF_REPO_LARGE = 'AutonLab/MOMENT-1-large'
HF_REV_LARGE = 'ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc'
SUBSET_SEED = 20261129


def stratified_subset_indices(cache_dir: Path, subset_per_field: int):
    """Deterministically sample `subset_per_field` windows per field from train_meta.parquet."""
    if subset_per_field is None:
        return None
    meta = pd.read_parquet(Path(cache_dir) / 'train_meta.parquet', columns=['field'])
    fields = sorted(meta['field'].unique().tolist())
    rng = np.random.default_rng(np.random.SeedSequence([SUBSET_SEED]))
    picks = []
    for f in fields:
        rows = np.flatnonzero(meta['field'].to_numpy() == f)
        if subset_per_field > len(rows):
            raise ValueError(f'Requested {subset_per_field} rows for field {f}, only {len(rows)} available')
        chosen = rng.choice(rows, size=subset_per_field, replace=False)
        picks.append(np.sort(chosen))
    return np.sort(np.concatenate(picks))


class SubsetTrainStream(TrainStream):
    """TrainStream over either full cache or a fixed subset of train window indices."""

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


def clean_state_dict(model):
    return {
        k.replace('._orig_mod.', '.').removeprefix('_orig_mod.'): v
        for k, v in model.state_dict().items()
    }


def capture_state_clean(step, model, opt, run, phase):
    return {
        'step': step,
        'phase': phase,
        'identity': run.identity,
        'code_sha256': run.code,
        'model': clean_state_dict(model),
        'optimizer': opt.state_dict(),
        'grad_scaler': None,
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def save_eval_model_clean(model, path, meta):
    atomic_save({'model_state_dict': clean_state_dict(model), 'meta': meta}, path)


def evaluate_uncompiled(model, cache, device, batch_size, subset=None):
    enc = model.encoder
    orig = getattr(enc, '_orig_mod', None)
    if orig is not None:
        model.encoder = orig
    try:
        return evaluate(model, cache, device, batch_size, subset)
    finally:
        if orig is not None:
            model.encoder = enc


@torch.no_grad()
def evaluate_per_field_uncompiled(model, cache, cache_dir: Path, device, batch_size):
    """Compute exact per-field (R, M, B) and pooled val reconstruction loss on the 66.6k val set."""
    val_meta_path = Path(cache_dir) / 'val_meta.parquet'
    if not val_meta_path.exists():
        return None
    enc = model.encoder
    orig = getattr(enc, '_orig_mod', None)
    if orig is not None:
        model.encoder = orig
    was_train = model.training
    model.eval()
    try:
        se = np.zeros(cache.n_val, dtype=np.float64)
        cnt = np.zeros(cache.n_val, dtype=np.float64)
        vs = ValStream(cache, batch_size)
        for b, batch in enumerate(DataLoader(vs, batch_size=None, num_workers=0, generator=loader_generator())):
            rows = vs.rows[b * batch_size:(b + 1) * batch_size]
            x = batch['x'].to(device).unsqueeze(1)
            im = batch['input_mask'].to(device).long()
            pm = batch['patch_mask'].to(device).float()
            w = im.unsqueeze(1).float()
            n = w.sum(-1, keepdim=True).clamp(min=1.0)
            mean = (x * w).sum(-1, keepdim=True) / n
            std = (((x - mean) ** 2 * w).sum(-1, keepdim=True) / n).sqrt().clamp(min=1e-8)
            xn = (x - mean) / std * w
            seq_mask = pm.repeat_interleave(PATCH_LEN, dim=1)
            target = (1 - seq_mask) * im
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                out = model(x_enc=xn, input_mask=im, mask=seq_mask)
            sq = (out.reconstruction.float() - xn) ** 2 * target.unsqueeze(1)
            se[rows] = sq.sum(dim=(1, 2)).double().cpu().numpy()
            cnt[rows] = target.sum(-1).double().cpu().numpy()
        meta = pd.read_parquet(val_meta_path)
        meta['se'] = se
        meta['cnt'] = cnt
        pooled = lambda g: float(g.se.sum() / g.cnt.sum())
        by_field = {f: pooled(meta[meta.field == f]) for f in 'RMB' if (meta.field == f).any()}
        by_dataset = {f'{f}:{d}': pooled(g) for (f, d), g in meta.groupby(['field', 'dataset'])}
        all_pooled = pooled(meta)
        return {
            'loss_R': by_field.get('R'),
            'loss_M': by_field.get('M'),
            'loss_B': by_field.get('B'),
            'primary_mean3': float(np.mean(list(by_field.values()))) if by_field else all_pooled,
            'pooled_all_val': all_pooled,
            'by_dataset': by_dataset,
        }
    finally:
        if was_train:
            model.train()
        if orig is not None:
            model.encoder = enc


def make_fast_optimizer(model, lr, weight_decay, device):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {'params': [p for n, p in named if not any(k in n for k in NO_DECAY)], 'weight_decay': weight_decay},
        {'params': [p for n, p in named if any(k in n for k in NO_DECAY)], 'weight_decay': 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), fused=(device.type == 'cuda'))


def build_large_model_fast(arm, seed, grad_ckpt=False):
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline
    snapshot = Path(snapshot_download(HF_REPO_LARGE, revision=HF_REV_LARGE, local_files_only=True))
    kwargs = {
        'task_name': 'reconstruction',
        'freeze_encoder': False,
        'freeze_embedder': False,
        'freeze_head': False,
        'head_dropout': 0.1,
    }
    if arm == 'A1':
        model = MOMENTPipeline.from_pretrained(snapshot, model_kwargs=dict(kwargs))
        model.init()
    elif arm == 'A2':
        public = MOMENTPipeline.from_pretrained(snapshot, model_kwargs=dict(kwargs))
        public.init()
        torch.manual_seed(derived_seed(seed, INIT_TAG))
        model = MOMENTPipeline(config=json.loads((snapshot / 'config.json').read_text()), model_kwargs=dict(kwargs))
        model.init()
        public_buffers = dict(public.named_buffers())
        with torch.no_grad():
            for name, buf in model.named_buffers():
                buf.copy_(public_buffers[name])
        del public
    else:
        raise ValueError(f'Unknown arm: {arm}')

    if grad_ckpt:
        model.encoder.gradient_checkpointing_enable()
    else:
        model.encoder.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def rq2_large_code_sha():
    files = [
        HERE / 'train_large_rq2_fast.py',
        LARGE_DIR / 'fast_t5.py',
        TRAIN_DIR / 'train.py',
        TRAIN_DIR / 'data.py',
        TRAIN_DIR / 'schedule.py',
    ]
    return hashlib.sha256(json.dumps([(p.name, file_sha(p)) for p in files]).encode()).hexdigest()


class LargeRQ2Run:
    def __init__(self, args, cache, subset_idx):
        self.dir = Path(args.run_dir)
        self.args = args
        n_eff = len(subset_idx) if subset_idx is not None else cache.n_train
        self.identity = {
            'corpus': args.corpus,
            'arm': f'{args.arm}_large',
            'seed': args.seed,
            'peak_lr': args.peak_lr,
            'batch_size': args.batch_size,
            'weight_decay': args.weight_decay,
            'clip': args.clip,
            'warmup': args.warmup,
            'decay_frac': DECAY_FRAC,
            'final_ratio': FINAL_RATIO,
            'hf_repo': HF_REPO_LARGE,
            'hf_revision': HF_REV_LARGE,
            'cache': cache.identity(),
            'torch': torch.__version__,
            'subset_per_field': args.subset_per_field,
            'n_train_eff': n_eff,
            'subset_seed': SUBSET_SEED if subset_idx is not None else None,
            'subset_hash': short_hash(subset_idx) if subset_idx is not None else 'full',
        }
        self.code = rq2_large_code_sha()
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
            atomic_json(path, {
                'identity': self.identity,
                'code_sha256': self.code,
                'host': platform.node(),
                'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            })

    def state_path(self, step):
        return self.dir / 'states' / f'step_{step:06d}.pt'

    def latest_path(self, tag):
        return self.dir / 'states' / f'latest_{tag}.pt'

    def log_path(self, tag):
        return self.dir / 'logs' / f'steps_{tag}.jsonl'


def train_steps_large_rq2(model, opt, run, cache, subset_idx, device, start, stop, lr_fn, tag, keep=(), on_keep=None):
    a = run.args
    mb = a.micro_batch_size
    stream = SubsetTrainStream(cache, a.seed, a.batch_size, start, stop, subset_idx=subset_idx)
    loader = DataLoader(
        stream, batch_size=None, shuffle=False, num_workers=a.num_workers,
        pin_memory=device.type == 'cuda', prefetch_factor=2 if a.num_workers else None,
        generator=loader_generator(),
    )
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
            opt.zero_grad(set_to_none=True)

            B = len(batch['x'])
            if mb >= B:
                loss, _, _ = masked_loss(model, batch, device)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'non-finite loss at step {step}')
                loss.backward()
                loss_val = float(loss.detach())
            else:
                im_full = batch['input_mask'].long()
                pm_full = batch['patch_mask'].float()
                seq_mask_full = pm_full.repeat_interleave(PATCH_LEN, dim=1)
                total_count = float(((1.0 - seq_mask_full) * im_full).sum().item()) + 1e-8
                total_sq = 0.0
                for i in range(0, B, mb):
                    sub = {k: batch[k][i:i + mb] for k in ('x', 'input_mask', 'patch_mask')}
                    sub_loss, sub_sq, sub_cnt = masked_loss(model, sub, device)
                    if not torch.isfinite(sub_loss):
                        raise FloatingPointError(f'non-finite loss at step {step} chunk {i}')
                    (sub_loss * (float(sub_cnt.item()) / total_count)).backward()
                    total_sq += float(sub_sq.item())
                loss_val = total_sq / total_count

            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, a.clip))
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f'non-finite gradient norm at step {step}')
            opt.step()
            done = step + 1
            now = time.time()
            timings.append(now - t_prev)
            t_prev = now
            rec = {
                'step': step,
                'epoch': batch['epoch'],
                'lr': lr,
                'loss': loss_val,
                'grad_norm': grad_norm,
                'clipped': grad_norm > a.clip,
                'idx': batch['idx_hash'],
                'mask': batch['mask_hash'],
                'sec': timings[-1],
            }
            if a.val_every and done % a.val_every == 0:
                rec['val_subset'] = evaluate_uncompiled(model, cache, device, min(mb, a.batch_size), a.val_subset)
                t_prev = time.time()
            log.write(json.dumps(rec) + '\n')
            if done % 50 == 0 or done == 1 or done == stop:
                log.flush()
                vs = f' val_sub {rec["val_subset"]:.5f}' if 'val_subset' in rec else ''
                print(
                    f'[{tag}] step {done}/{stop} (ep {done / stream.steps_per_epoch:.2f}) '
                    f'loss {rec["loss"]:.5f}{vs} lr {lr:.3e} gnorm {grad_norm:.3f} '
                    f'{np.mean(timings[-50:]):.3f}s/step',
                    flush=True,
                )
            if done in keep and on_keep is not None:
                log.flush()
                on_keep(done)
                t_prev = time.time()
            elif a.save_every and done % a.save_every == 0 and done != stop:
                atomic_save(capture_state_clean(done, model, opt, run, tag), run.latest_path(tag))
                t_prev = time.time()
    finally:
        log.close()
    return timings


def activate_fast_encoder(model, args):
    counts = patch_t5_fast(model.encoder)
    print(f'FastT5 patched: {counts}, grad_ckpt={args.grad_ckpt}, compile={args.compile}, mb={args.micro_batch_size}', flush=True)
    if args.compile:
        model.encoder = torch.compile(model.encoder)


def cmd_stable(args, run, cache, subset_idx, device):
    model = build_large_model_fast(args.arm, args.seed, grad_ckpt=args.grad_ckpt).to(device)
    opt = make_fast_optimizer(model, args.peak_lr, args.weight_decay, device)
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
        save_eval_model_clean(model, run.dir / 'models' / 'model_N000000.pth', {**run.identity, 'budget': 0, 'step': 0})
    if start >= args.until:
        print(f'stable already at step {start} >= {args.until}', flush=True)
        return

    activate_fast_encoder(model, args)

    def on_keep(done):
        atomic_save(capture_state_clean(done, model, opt, run, 'stable'), run.state_path(done))
        val = evaluate_uncompiled(model, cache, device, min(args.micro_batch_size, args.batch_size)) if args.full_val else None
        with open(run.dir / 'logs' / 'val_full.jsonl', 'a') as f:
            f.write(json.dumps({'phase': 'stable', 'step': done, 'val_loss': val}) + '\n')
        print(f'  saved stable state at step {done}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)

    timings = train_steps_large_rq2(
        model, opt, run, cache, subset_idx, device, start, args.until,
        lambda s: stable_lr(s, args.peak_lr, warmup=args.warmup), 'stable', keep, on_keep,
    )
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
    model = build_large_model_fast(args.arm, args.seed, grad_ckpt=args.grad_ckpt).to(device)
    opt = make_fast_optimizer(model, args.peak_lr, args.weight_decay, device)
    tag = f'decay_N{budget:06d}'
    latest = run.latest_path(tag)
    source = latest if latest.exists() else run.state_path(branch)
    if not source.exists():
        raise FileNotFoundError(f'{source}: run `stable --keep {branch}` first')
    start = restore_state(torch.load(source, map_location='cpu', weights_only=False), model, opt, run)
    print(f'Decay N={budget}: from step {start} ({source.name}) to {budget}', flush=True)

    activate_fast_encoder(model, args)

    timings = train_steps_large_rq2(
        model, opt, run, cache, subset_idx, device, start, budget,
        lambda s: decay_lr(s, budget, args.peak_lr), tag,
    )
    pf = evaluate_per_field_uncompiled(model, cache, Path(args.cache), device, min(args.micro_batch_size, args.batch_size)) if args.full_val else None
    val = pf['pooled_all_val'] if pf is not None else (
        evaluate_uncompiled(model, cache, device, min(args.micro_batch_size, args.batch_size)) if args.full_val else None
    )
    save_eval_model_clean(model, out, {**run.identity, 'budget': budget, 'step': budget, 'branch_step': branch, 'val_loss': val})
    with open(run.dir / 'logs' / 'val_full.jsonl', 'a') as f:
        f.write(json.dumps({'phase': tag, 'step': budget, 'val_loss': val}) + '\n')
    if pf is not None:
        atomic_json(run.dir / 'logs' / f'val_rmb_model_N{budget:06d}.json', {
            'run': run.dir.name, 'model': out.name, 'corpus': args.corpus, 'arm': run.identity['arm'],
            'peak_lr': args.peak_lr, **pf,
        })
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir / 'logs' / f'timing_{tag}.json', timing_summary(timings))
    pf_str = f"  R={pf['loss_R']:.5f} M={pf['loss_M']:.5f} B={pf['loss_B']:.5f}" if pf else ''
    print(f'Saved {out}' + (f'  full val {val:.6f}{pf_str}' if val is not None else ''), flush=True)


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--run-dir', required=True)
    a.add_argument('--corpus', choices=['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB'], required=True)
    a.add_argument('--arm', choices=['A1', 'A2'], required=True, help='A1=CPT (MOMENT-1-Large), A2=Scratch (random init)')
    a.add_argument('--cache', required=True, help='Path to RQ2 domain cache dir (e.g. .../cache/MB_v2_seq512)')
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--subset-per-field', type=int, default=None,
                   help='Optional stratified sample size per field (e.g. 500000 on MB -> 500k M + 500k B = 1M total)')
    a.add_argument('--peak-lr', type=float, default=3e-4)
    a.add_argument('--warmup', type=int, default=WARMUP)
    a.add_argument('--batch-size', type=int, default=2048)
    a.add_argument('--micro-batch-size', type=int, default=1024)
    a.add_argument('--weight-decay', type=float, default=0.01)
    a.add_argument('--clip', type=float, default=1.0)
    a.add_argument('--num-workers', type=int, default=4)
    a.add_argument('--val-every', type=int, default=1000)
    a.add_argument('--val-subset', type=int, default=32768)
    a.add_argument('--no-full-val', dest='full_val', action='store_false')
    a.add_argument('--save-every', type=int, default=1000)
    a.add_argument('--device', default='cuda')
    a.add_argument('--allow-code-change', action='store_true')
    a.add_argument('--allow-torch-change', action='store_true', default=True)
    a.add_argument('--no-prewarm', dest='prewarm', action='store_false')
    a.add_argument('--grad-ckpt', action='store_true', default=False)
    a.add_argument('--no-compile', dest='compile', action='store_false', default=True)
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
    cache = WindowCache(args.cache)
    subset_idx = stratified_subset_indices(Path(args.cache), args.subset_per_field)
    n_eff = len(subset_idx) if subset_idx is not None else cache.n_train
    print(
        f'Large RQ2: corpus={args.corpus} arm={args.arm}_large '
        f'n_train={n_eff}/{cache.n_train} ({n_eff // args.batch_size} steps/ep) '
        f'n_val={cache.n_val} lr={args.peak_lr} warmup={args.warmup} '
        f'subset_per_field={args.subset_per_field} '
        f'subset_hash={short_hash(subset_idx) if subset_idx is not None else "full"}',
        flush=True,
    )
    run = LargeRQ2Run(args, cache, subset_idx)
    if args.prewarm:
        prewarm(cache)
    {'stable': cmd_stable, 'decay': cmd_decay}[args.cmd](args, run, cache, subset_idx, device)


if __name__ == '__main__':
    main()
