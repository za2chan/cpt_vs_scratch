#!/usr/bin/env python3
"""MOMENT-small masked-reconstruction training for the CPT-vs-scratch study.

  A1 = public MOMENT-1-small weights (CPT), A2 = same config, random init (scratch).

Two subcommands share one run directory:
  stable --until U --keep S...   warmup + constant peak LR from the latest saved state up to step U,
                                 saving a full resume state at every step in --keep
  decay  --budget N              load the stable state at 0.9N, run 0.1N cosine-decay updates,
                                 save models/model_N<N>.pth (the budget-N model)

The objective matches final_retrain_v3 (mfm MOMENTForecasting.joint_pretrain): per-window
normalization over observed points, 30% patch masking among fully observed patches,
MSE on masked observed points, MOMENT-internal RevIN, bf16 autocast, AdamW with no decay on
biases and LayerNorm weights. Gradient checkpointing is off.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from data import PATCH_LEN, TrainStream, ValStream, WindowCache   # noqa: E402
from schedule import DECAY_FRAC, FINAL_RATIO, WARMUP, branch_step, decay_lr, stable_lr   # noqa: E402

HF_REPO = 'AutonLab/MOMENT-1-small'
HF_REVISION = '411e288267f82cce86296dbe4d6c8bc533cc162f'
INIT_TAG, DROPOUT_TAG = 11, 12
NO_DECAY = ('bias', 'LayerNorm.weight', 'layer_norm.weight')   # same grouping as mfm create_optimizer


def derived_seed(seed, tag):
    return int(np.random.SeedSequence([seed, tag]).generate_state(1)[0])


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def code_sha():
    files = [ROOT/'train.py', ROOT/'data.py', ROOT/'schedule.py']
    return hashlib.sha256(json.dumps([(p.name, file_sha(p)) for p in files]).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(tmp, path)


def atomic_save(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ── Model ───────────────────────────────────────────────────────────────────

def build_model(arm, seed):
    """A1: public weights. A2: random init by momentfm's constructor (HF T5 init for the encoder,
    orthogonal gain-1.41 patch embedding and head, zero mask embedding), seeded per training seed.
    The fixed sinusoidal position buffer is copied from the public checkpoint into A2: the stored
    buffer differs from a fresh computation by up to 2.4e-4, and it is not a learned weight."""
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline
    snapshot = Path(snapshot_download(HF_REPO, revision=HF_REVISION, local_files_only=True))
    kwargs = {'task_name': 'reconstruction', 'freeze_encoder': False, 'freeze_embedder': False,
              'freeze_head': False, 'head_dropout': 0.1}
    public = MOMENTPipeline.from_pretrained(snapshot, model_kwargs=dict(kwargs))
    public.init()
    if arm == 'A1':
        model = public
    elif arm == 'A2':
        torch.manual_seed(derived_seed(seed, INIT_TAG))
        model = MOMENTPipeline(config=json.loads((snapshot/'config.json').read_text()), model_kwargs=dict(kwargs))
        model.init()
        public_buffers = dict(public.named_buffers())
        with torch.no_grad():
            for name, buf in model.named_buffers():
                buf.copy_(public_buffers[name])
        del public
    else:
        raise ValueError(arm)
    model.encoder.gradient_checkpointing_disable()
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def make_optimizer(model, lr, weight_decay):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{'params': [p for n, p in named if not any(k in n for k in NO_DECAY)], 'weight_decay': weight_decay},
              {'params': [p for n, p in named if any(k in n for k in NO_DECAY)], 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


def masked_loss(model, batch, device):
    """Returns (mean loss, summed squared error, number of loss points)."""
    x = batch['x'].to(device, non_blocking=True).unsqueeze(1)                 # [B,1,T]
    im = batch['input_mask'].to(device, non_blocking=True).long()             # [B,T] 1 = observed
    pm = batch['patch_mask'].to(device, non_blocking=True).float()            # [B,P] 1 = visible
    w = im.unsqueeze(1).float()
    n = w.sum(-1, keepdim=True).clamp(min=1.0)
    mean = (x * w).sum(-1, keepdim=True) / n
    std = (((x - mean) ** 2 * w).sum(-1, keepdim=True) / n).sqrt().clamp(min=1e-8)
    xn = (x - mean) / std * w
    seq_mask = pm.repeat_interleave(PATCH_LEN, dim=1)
    target = (1 - seq_mask) * im                                              # masked and observed
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        out = model(x_enc=xn, input_mask=im, mask=seq_mask)
    sq = (out.reconstruction.float() - xn) ** 2 * target.unsqueeze(1)
    count = target.sum()
    return sq.sum() / (count + 1e-8), sq.sum().detach(), count.detach()


@torch.no_grad()
def evaluate(model, cache, device, batch_size, subset=None):
    model.eval()
    total, count = torch.zeros((), device=device, dtype=torch.float64), torch.zeros((), device=device, dtype=torch.float64)
    for batch in DataLoader(ValStream(cache, batch_size, subset), batch_size=None, num_workers=0, generator=loader_generator()):
        _, s, c = masked_loss(model, batch, device)
        total += s.double(); count += c.double()
    model.train()
    return float(total / count)


def loader_generator():
    """DataLoader draws its worker base seed from this instead of torch's global RNG, so creating a
    loader (fresh, resumed, or for validation) never shifts the dropout stream. The datasets are
    deterministic and never use the worker seed."""
    return torch.Generator().manual_seed(0)


def save_eval_model(model, path, meta):
    atomic_save({'model_state_dict': model.state_dict(), 'meta': meta}, path)


# ── Run directory ───────────────────────────────────────────────────────────

class Run:
    def __init__(self, args, cache):
        self.dir = Path(args.run_dir)
        self.args = args
        self.identity = {'arm': args.arm, 'seed': args.seed, 'peak_lr': args.peak_lr, 'batch_size': args.batch_size,
                         'weight_decay': args.weight_decay, 'clip': args.clip, 'warmup': WARMUP,
                         'decay_frac': DECAY_FRAC, 'final_ratio': FINAL_RATIO, 'hf_repo': HF_REPO,
                         'hf_revision': HF_REVISION, 'cache': cache.identity(), 'torch': torch.__version__}
        self.code = code_sha()
        path = self.dir/'run.json'
        if path.exists():
            known = json.loads(path.read_text())
            if known['identity'] != self.identity:
                diff = {k: (known['identity'].get(k), v) for k, v in self.identity.items() if known['identity'].get(k) != v}
                if args.allow_torch_change and set(diff) == {'torch'}:
                    # Resume under a different torch build (e.g. cu130 -> cu128 on an older driver); record it.
                    change = {'from': diff['torch'][0], 'to': diff['torch'][1], 'host': platform.node(),
                              'cmd': args.cmd, 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
                    known.setdefault('torch_changes', []).append(change)
                    atomic_json(path, known)
                    print(f'WARNING: resuming {self.dir} with torch {change["to"]} (run started with {change["from"]})', flush=True)
                else:
                    raise ValueError(f'{self.dir}: run identity differs {diff}')
            if known['code_sha256'] != self.code and not args.allow_code_change:
                raise ValueError(f'{self.dir}: training code changed since this run started (use --allow-code-change)')
        else:
            atomic_json(path, {'identity': self.identity, 'code_sha256': self.code, 'host': platform.node(),
                               'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})

    def state_path(self, step):
        return self.dir/'states'/f'step_{step:06d}.pt'

    def latest_path(self, tag):
        return self.dir/'states'/f'latest_{tag}.pt'

    def log_path(self, tag):
        return self.dir/'logs'/f'steps_{tag}.jsonl'


def capture_state(step, model, opt, run, phase):
    return {'step': step, 'phase': phase, 'identity': run.identity, 'code_sha256': run.code,
            'model': model.state_dict(), 'optimizer': opt.state_dict(), 'grad_scaler': None,  # bf16: no scaler
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_state(state, model, opt, run):
    ignore = {'torch'} if run.args.allow_torch_change else set()
    strip = lambda ident: {k: v for k, v in ident.items() if k not in ignore}
    if strip(state['identity']) != strip(run.identity):
        raise ValueError('state identity does not match run')
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step']


def truncate_log(path, start):
    """Keep step records < start (a resumed run rewrites the rest)."""
    if not path.exists():
        return
    keep = [l for l in path.read_text().splitlines() if l and json.loads(l)['step'] < start]
    path.write_text(''.join(l + '\n' for l in keep))


# ── Training loop ───────────────────────────────────────────────────────────

def train_steps(model, opt, run, cache, device, start, stop, lr_fn, tag, keep=(), on_keep=None):
    a = run.args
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
            loss, _, _ = masked_loss(model, batch, device)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'non-finite loss at step {step}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, a.clip))   # norm before clipping
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f'non-finite gradient norm at step {step}')
            opt.step()
            done = step + 1                                   # optimizer updates completed
            now = time.time(); timings.append(now - t_prev); t_prev = now
            rec = {'step': step, 'epoch': batch['epoch'], 'lr': lr, 'loss': float(loss), 'grad_norm': grad_norm,
                   'clipped': grad_norm > a.clip, 'idx': batch['idx_hash'], 'mask': batch['mask_hash'], 'sec': timings[-1]}
            if a.val_every and done % a.val_every == 0:
                rec['val_subset'] = evaluate(model, cache, device, a.batch_size, a.val_subset)
                t_prev = time.time()
            log.write(json.dumps(rec) + '\n')
            if done % 50 == 0:
                log.flush()
                print(f'[{tag}] step {done}/{stop} loss {rec["loss"]:.5f} lr {lr:.3e} gnorm {grad_norm:.3f} '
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


def cmd_stable(args, run, cache, device):
    model = build_model(args.arm, args.seed).to(device)
    opt = make_optimizer(model, args.peak_lr, args.weight_decay)
    keep = sorted(set(args.keep) | {args.until})
    saved = sorted(int(p.stem.split('_')[1]) for p in (run.dir/'states').glob('step_*.pt')) if (run.dir/'states').exists() else []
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
        save_eval_model(model, run.dir/'models'/'model_N000000.pth', {**run.identity, 'budget': 0, 'step': 0})
    if start >= args.until:
        print(f'stable already at step {start} >= {args.until}', flush=True)
        return

    def on_keep(done):
        atomic_save(capture_state(done, model, opt, run, 'stable'), run.state_path(done))
        val = evaluate(model, cache, device, args.batch_size) if args.full_val else None
        with open(run.dir/'logs'/'val_full.jsonl', 'a') as f:
            f.write(json.dumps({'phase': 'stable', 'step': done, 'val_loss': val}) + '\n')
        print(f'  saved stable state at step {done}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)

    timings = train_steps(model, opt, run, cache, device, start, args.until,
                          lambda s: stable_lr(s, args.peak_lr), 'stable', keep, on_keep)
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir/'logs'/f'timing_stable_{start}_{args.until}.json', timing_summary(timings))


def cmd_decay(args, run, cache, device):
    budget = args.budget
    branch = branch_step(budget)
    out = run.dir/'models'/f'model_N{budget:06d}.pth'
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
    timings = train_steps(model, opt, run, cache, device, start, budget,
                          lambda s: decay_lr(s, budget, args.peak_lr), tag)
    val = evaluate(model, cache, device, args.batch_size) if args.full_val else None
    save_eval_model(model, out, {**run.identity, 'budget': budget, 'step': budget, 'branch_step': branch, 'val_loss': val})
    with open(run.dir/'logs'/'val_full.jsonl', 'a') as f:
        f.write(json.dumps({'phase': tag, 'step': budget, 'val_loss': val}) + '\n')
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir/'logs'/f'timing_{tag}.json', timing_summary(timings))
    print(f'Saved {out}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)


def timing_summary(timings):
    t = np.asarray(timings[20:] if len(timings) > 40 else timings)
    return {'steps': len(timings), 'sec_per_step_mean': float(t.mean()) if len(t) else None,
            'sec_per_step_median': float(np.median(t)) if len(t) else None, 'total_sec': float(np.sum(timings))}


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--run-dir', required=True)
    a.add_argument('--arm', choices=['A1', 'A2'], required=True)
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--peak-lr', type=float, required=True)
    a.add_argument('--batch-size', type=int, default=2048)
    a.add_argument('--weight-decay', type=float, default=0.01)
    a.add_argument('--clip', type=float, default=1.0)
    a.add_argument('--num-workers', type=int, default=4)
    a.add_argument('--val-every', type=int, default=1000, help='fixed-subset val loss every N steps (0 = off)')
    a.add_argument('--val-subset', type=int, default=32768)
    a.add_argument('--no-full-val', dest='full_val', action='store_false', help='skip full val at saved states')
    a.add_argument('--save-every', type=int, default=1000, help='crash-recovery state every N steps (0 = off)')
    a.add_argument('--cache', default=None)
    a.add_argument('--device', default='cuda')
    a.add_argument('--allow-code-change', action='store_true')
    a.add_argument('--allow-torch-change', action='store_true',
                   help='resume a run whose recorded torch version differs (logged to run.json torch_changes)')
    a.add_argument('--no-prewarm', dest='prewarm', action='store_false', help='skip the sequential page-cache read')
    sub = a.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stable'); s.add_argument('--until', type=int, required=True)
    s.add_argument('--keep', type=int, nargs='*', default=[])
    d = sub.add_parser('decay'); d.add_argument('--budget', type=int, required=True)
    return a.parse_args(argv)


def prewarm(cache, chunk=64 << 20):
    """Read the cache files sequentially once so random batch reads hit the OS page cache
    (random 2 KB reads from NFS made cold steps ~3x slower). Does not change any data."""
    t = time.time(); total = 0
    for name in ('train_windows.bin', 'val_windows.bin'):
        with open(cache.root/name, 'rb', buffering=0) as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                total += len(b)
    print(f'prewarm: read {total/1e9:.1f} GB in {time.time()-t:.0f}s', flush=True)


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    cache = WindowCache(args.cache) if args.cache else WindowCache()
    run = Run(args, cache)
    if args.prewarm:
        prewarm(cache)
    {'stable': cmd_stable, 'decay': cmd_decay}[args.cmd](args, run, cache, device)


if __name__ == '__main__':
    main()
