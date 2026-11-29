#!/usr/bin/env python3
"""Fast WSD Scratch Pretraining for MOMENT-1-Large (A2_large, random init, 65-domain corpus).

Mathematically equivalent to train_large_scratch_wsd.py and 100% checkpoint-compatible (restores
from and saves identical state_dict keys without _orig_mod prefixes), with ~3.38x speedup on H200:
  - gradient_checkpointing_disable() + micro_batch_size=1024 (2x exact grad accum = B=2048)
  - fast_t5.patch_t5_fast (SDPA scale=1.0, F.gelu tanh, no fp32 wo upcast, F.rms_norm)
  - torch.compile(model.encoder)
  - fused AdamW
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAIN_DIR))

from data import PATCH_LEN, TrainStream, WindowCache                    # noqa: E402
from fast_t5 import patch_t5_fast                                       # noqa: E402
from schedule import DECAY_FRAC, FINAL_RATIO, WARMUP, branch_step, decay_lr, stable_lr  # noqa: E402
from train import (                                                     # noqa: E402
    DROPOUT_TAG, INIT_TAG, NO_DECAY, atomic_json, atomic_save,
    derived_seed, evaluate, file_sha, loader_generator, masked_loss,
    prewarm, restore_state, timing_summary, truncate_log,
)

HF_REPO_LARGE = 'AutonLab/MOMENT-1-large'
HF_REV_LARGE = 'ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc'


def clean_state_dict(model):
    """Strip torch.compile _orig_mod prefixes so checkpoints stay 100% compatible with eager scripts."""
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
    """Run eval with unwrapped FastT5 encoder to avoid extra eval-mode / tail-batch recompilations."""
    enc = model.encoder
    orig = getattr(enc, '_orig_mod', None)
    if orig is not None:
        model.encoder = orig
    try:
        return evaluate(model, cache, device, batch_size, subset)
    finally:
        if orig is not None:
            model.encoder = enc


def make_fast_optimizer(model, lr, weight_decay, device):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {'params': [p for n, p in named if not any(k in n for k in NO_DECAY)], 'weight_decay': weight_decay},
        {'params': [p for n, p in named if any(k in n for k in NO_DECAY)], 'weight_decay': 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), fused=(device.type == 'cuda'))


def build_large_scratch_fast(seed, grad_ckpt=False):
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline
    snapshot = Path(snapshot_download(HF_REPO_LARGE, revision=HF_REV_LARGE, local_files_only=True))
    kwargs = {'task_name': 'reconstruction', 'freeze_encoder': False, 'freeze_embedder': False,
              'freeze_head': False, 'head_dropout': 0.1}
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
    if grad_ckpt:
        model.encoder.gradient_checkpointing_enable()
    else:
        model.encoder.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def scratch_code_sha():
    files = [HERE / 'train_large_scratch_wsd_fast.py', HERE / 'fast_t5.py',
             TRAIN_DIR / 'train.py', TRAIN_DIR / 'data.py', TRAIN_DIR / 'schedule.py']
    return hashlib.sha256(json.dumps([(p.name, file_sha(p)) for p in files]).encode()).hexdigest()


class LargeScratchRun:
    def __init__(self, args, cache):
        self.dir = Path(args.run_dir)
        self.args = args
        self.identity = {
            'arm': 'A2_large', 'seed': args.seed, 'peak_lr': args.peak_lr, 'batch_size': args.batch_size,
            'weight_decay': args.weight_decay, 'clip': args.clip, 'warmup': args.warmup,
            'decay_frac': DECAY_FRAC, 'final_ratio': FINAL_RATIO,
            'hf_repo': HF_REPO_LARGE, 'hf_revision': HF_REV_LARGE,
            'cache': cache.identity(), 'torch': torch.__version__,
        }
        self.code = scratch_code_sha()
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


def train_steps_large(model, opt, run, cache, device, start, stop, lr_fn, tag, keep=(), on_keep=None):
    a = run.args
    mb = a.micro_batch_size
    stream = TrainStream(cache, a.seed, a.batch_size, start, stop)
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
            rec = {'step': step, 'epoch': batch['epoch'], 'lr': lr, 'loss': loss_val, 'grad_norm': grad_norm,
                   'clipped': grad_norm > a.clip, 'idx': batch['idx_hash'], 'mask': batch['mask_hash'], 'sec': timings[-1]}
            if a.val_every and done % a.val_every == 0:
                rec['val_subset'] = evaluate_uncompiled(model, cache, device, min(mb, a.batch_size), a.val_subset)
                t_prev = time.time()
            log.write(json.dumps(rec) + '\n')
            if done % 50 == 0 or done == 1 or done == stop:
                log.flush()
                vs = f' val_sub {rec["val_subset"]:.5f}' if 'val_subset' in rec else ''
                print(f'[{tag}] step {done}/{stop} loss {rec["loss"]:.5f}{vs} lr {lr:.3e} gnorm {grad_norm:.3f} '
                      f'{np.mean(timings[-50:]):.3f}s/step', flush=True)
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


def cmd_stable(args, run, cache, device):
    model = build_large_scratch_fast(args.seed, grad_ckpt=args.grad_ckpt).to(device)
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

    timings = train_steps_large(model, opt, run, cache, device, start, args.until,
                                lambda s: stable_lr(s, args.peak_lr, warmup=args.warmup), 'stable', keep, on_keep)
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir / 'logs' / f'timing_stable_{start}_{args.until}.json', timing_summary(timings))


def cmd_decay(args, run, cache, device):
    budget = args.budget
    branch = branch_step(budget)
    out = run.dir / 'models' / f'model_N{budget:06d}.pth'
    if out.exists():
        print(f'{out} exists; nothing to do', flush=True)
        return
    model = build_large_scratch_fast(args.seed, grad_ckpt=args.grad_ckpt).to(device)
    opt = make_fast_optimizer(model, args.peak_lr, args.weight_decay, device)
    tag = f'decay_N{budget:06d}'
    latest = run.latest_path(tag)
    source = latest if latest.exists() else run.state_path(branch)
    if not source.exists():
        raise FileNotFoundError(f'{source}: run `stable --keep {branch}` first')
    start = restore_state(torch.load(source, map_location='cpu', weights_only=False), model, opt, run)
    print(f'Decay N={budget}: from step {start} ({source.name}) to {budget}', flush=True)

    activate_fast_encoder(model, args)

    timings = train_steps_large(model, opt, run, cache, device, start, budget,
                                lambda s: decay_lr(s, budget, args.peak_lr), tag)
    val = evaluate_uncompiled(model, cache, device, min(args.micro_batch_size, args.batch_size)) if args.full_val else None
    save_eval_model_clean(model, out, {**run.identity, 'budget': budget, 'step': budget, 'branch_step': branch, 'val_loss': val})
    with open(run.dir / 'logs' / 'val_full.jsonl', 'a') as f:
        f.write(json.dumps({'phase': tag, 'step': budget, 'val_loss': val}) + '\n')
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir / 'logs' / f'timing_{tag}.json', timing_summary(timings))
    print(f'Saved {out}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--run-dir', required=True)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--peak-lr', type=float, required=True)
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
    a.add_argument('--cache', default=None)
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
    cache = WindowCache(args.cache) if args.cache else WindowCache()
    run = LargeScratchRun(args, cache)
    if args.prewarm:
        prewarm(cache)
    {'stable': cmd_stable, 'decay': cmd_decay}[args.cmd](args, run, cache, device)


if __name__ == '__main__':
    main()
