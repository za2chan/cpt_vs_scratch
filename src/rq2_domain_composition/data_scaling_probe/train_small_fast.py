#!/usr/bin/env python3
"""Fast WSD Pretraining for MOMENT-1-small with --mask-mode {random,fixed} and safe --init-state resume.

Built for RQ2 data-scaling & fixed-mask ablation without modifying any existing code/runs/results.
Applies the exact same Large-run speedups to MOMENT-1-small:
  1. fast_t5.patch_t5_fast (SDPA scale=1.0, F.gelu tanh, no fp32 wo upcast, F.rms_norm)
  2. torch.compile(model.encoder) with uncompiled eval & clean _orig_mod-stripped checkpoints
  3. fused AdamW optimizer
  4. Multi-worker DataLoader (file_system sharing strategy to respect 64 MiB /dev/shm)

Mask modes:
  - random (default): SeedSequence([seed, MASK_TAG=2, step]) — 100% identical to ../train/ and ../data_scaling_125/
  - fixed           : SeedSequence([seed, FIXED_MASK_TAG=5, orig_window_idx]) — same original corpus window
                      always receives the exact same mask across all epochs and across 1/8 vs full subsets.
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

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', '/mnt/workspace/jaechan_lee/.cache/huggingface')

HERE = Path(__file__).resolve().parent
CPT_ROOT = HERE.parent
TRAIN_DIR = CPT_ROOT / 'train'
LARGE_DIR = CPT_ROOT / 'large_cpt_64k'

sys.path.insert(0, str(LARGE_DIR))
sys.path.insert(0, str(TRAIN_DIR))

from data import (                                                           # noqa: E402
    MASK_RATIO, MASK_TAG, N_PATCHES, ORDER_TAG, PATCH_LEN, SEQ_LEN,
    TrainStream, ValStream, WindowCache, input_mask, patch_mask, read_rows, short_hash,
)
from fast_t5 import patch_t5_fast                                            # noqa: E402
from schedule import DECAY_FRAC, FINAL_RATIO, WARMUP, branch_step, decay_lr, stable_lr  # noqa: E402
from train import (                                                          # noqa: E402
    DROPOUT_TAG, HF_REPO, HF_REVISION, NO_DECAY,
    atomic_json, atomic_save, build_model, derived_seed, file_sha,
    loader_generator, masked_loss, prewarm, timing_summary, truncate_log,
)

SUBSET_SEED = 20261121
FIXED_MASK_TAG = 5


def fixed_subset_indices(n_train, data_frac):
    """Deterministic subset independent of training seed (identical to data_scaling_125/train_125.py)."""
    if data_frac >= 1.0 - 1e-12:
        return None
    if not (0.0 < data_frac <= 1.0):
        raise ValueError(f'data_frac must be in (0, 1], got {data_frac}')
    rng = np.random.default_rng(np.random.SeedSequence([SUBSET_SEED]))
    perm = rng.permutation(n_train)
    k = int(round(n_train * data_frac))
    return np.sort(perm[:k])


def fixed_patch_mask(observed, orig_idx, seed, tag=FIXED_MASK_TAG):
    """[B, 64] uint8, 1 = visible, 0 = masked.

    Deterministic per-window mask keyed by original corpus window index:
      rng_j = default_rng(SeedSequence([seed, tag, orig_idx[j]]))
    Uses the exact same observed-patch masking rule as data.patch_mask().
    """
    b = len(observed)
    first_full = -(-(SEQ_LEN - observed.astype(np.int64)) // PATCH_LEN)
    n_full = N_PATCHES - first_full
    n_masked = np.floor(n_full * MASK_RATIO + 1e-9).astype(np.int64)
    scores = np.empty((b, N_PATCHES), dtype=np.float64)
    seed_i = int(seed)
    tag_i = int(tag)
    for j, w in enumerate(orig_idx):
        scores[j] = np.random.default_rng(np.random.SeedSequence([seed_i, tag_i, int(w)])).random(N_PATCHES)
    scores[np.arange(N_PATCHES)[None, :] < first_full[:, None]] = np.inf
    rank = np.empty((b, N_PATCHES), dtype=np.int64)
    rank[np.arange(b)[:, None], np.argsort(scores, axis=1, kind='stable')] = np.arange(N_PATCHES)
    return (rank >= n_masked[:, None]).astype(np.uint8)


class FlexibleTrainStream(TrainStream):
    """TrainStream supporting fixed data subset and --mask-mode {random,fixed}."""

    def __init__(self, cache, seed, batch_size, start, stop, subset_idx=None, mask_mode='random'):
        if mask_mode not in ('random', 'fixed'):
            raise ValueError(f'Unknown mask_mode: {mask_mode}')
        self.cache = cache
        self.seed = seed
        self.batch_size = batch_size
        self.start = start
        self.stop = stop
        self.subset_idx = subset_idx
        self.mask_mode = mask_mode
        self.n_effective = len(subset_idx) if subset_idx is not None else cache.n_train
        self.steps_per_epoch = self.n_effective // batch_size
        if self.steps_per_epoch < 1:
            raise ValueError(f'batch_size {batch_size} larger than effective train split {self.n_effective}')
        self._perm_epoch, self._perm = None, None

    def permutation(self, epoch):
        if self._perm_epoch != epoch:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, ORDER_TAG, epoch]))
            p = rng.permutation(self.n_effective)
            # Always returns original corpus window indices in [0, cache.n_train).
            self._perm = self.subset_idx[p] if self.subset_idx is not None else p
            self._perm_epoch = epoch
        return self._perm

    def compute_masks(self, step):
        idx = self.indices(step)
        obs = self.cache.observed['train'][idx]
        if self.mask_mode == 'random':
            pm = patch_mask(obs, np.random.default_rng(np.random.SeedSequence([self.seed, MASK_TAG, step])))
        else:
            pm = fixed_patch_mask(obs, idx, self.seed, tag=FIXED_MASK_TAG)
        return idx, obs, pm

    def batch(self, step):
        idx, obs, pm = self.compute_masks(step)
        x = read_rows(self.cache.windows('train'), idx)
        if not np.isfinite(x).all():
            raise ValueError(f'non-finite values in train batch for step {step}')
        return {
            'step': step,
            'epoch': step // self.steps_per_epoch,
            'idx_hash': short_hash(idx),
            'mask_hash': short_hash(pm),
            'x': torch.from_numpy(x),
            'input_mask': torch.from_numpy(input_mask(obs)),
            'patch_mask': torch.from_numpy(pm),
        }


def clean_state_dict(model):
    """Strip torch.compile _orig_mod prefixes so checkpoints remain 100% compatible with eager scripts."""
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


def _normalize_identity(ident, allow_torch_change=True):
    d = dict(ident)
    if allow_torch_change:
        d.pop('torch', None)
    # Legacy train_125 checkpoints did not record mask_mode (always 'random').
    if d.get('mask_mode') == 'random':
        d.pop('mask_mode', None)
    return d


def restore_state_compat(state, model, opt, run, device):
    """Restore model, optimizer (including unfused -> fused AdamW compatibility), and RNG states."""
    got = _normalize_identity(state['identity'], allow_torch_change=run.args.allow_torch_change)
    exp = _normalize_identity(run.identity, allow_torch_change=run.args.allow_torch_change)
    if got != exp:
        diff = {k: (got.get(k), exp.get(k)) for k in set(got) | set(exp) if got.get(k) != exp.get(k)}
        raise ValueError(f'state identity does not match run: {diff}')
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    # Ensure optimizer state tensors reside on target device (required for fused AdamW after loading CPU/legacy state).
    if device.type == 'cuda':
        is_fused = any(g.get('fused', False) for g in opt.param_groups)
        for st in opt.state.values():
            for k, v in list(st.items()):
                if torch.is_tensor(v):
                    if k == 'step':
                        if is_fused:
                            st[k] = v.to(device=device, dtype=torch.float32)
                        elif v.device.type != 'cpu':
                            st[k] = v.cpu()
                    elif v.device != device:
                        st[k] = v.to(device)
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step']


def make_fast_optimizer(model, lr, weight_decay, device):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {'params': [p for n, p in named if not any(k in n for k in NO_DECAY)], 'weight_decay': weight_decay},
        {'params': [p for n, p in named if any(k in n for k in NO_DECAY)], 'weight_decay': 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), fused=(device.type == 'cuda'))


@torch.no_grad()
def evaluate_fast(model, cache, device, batch_size, subset=None, num_workers=4):
    """Exact same ValStream (batch_size MUST match 2048 for identical val masks) with uncompiled FastT5."""
    enc = model.encoder
    orig = getattr(enc, '_orig_mod', None)
    if orig is not None:
        model.encoder = orig
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    count = torch.zeros((), device=device, dtype=torch.float64)
    try:
        loader = DataLoader(
            ValStream(cache, batch_size, subset),
            batch_size=None,
            num_workers=num_workers,
            pin_memory=(device.type == 'cuda'),
            prefetch_factor=2 if num_workers else None,
            generator=loader_generator(),
        )
        for batch in loader:
            _, s, c = masked_loss(model, batch, device)
            total += s.double()
            count += c.double()
    finally:
        model.train()
        if orig is not None:
            model.encoder = enc
    return float(total / count)


def activate_fast_encoder(model, args):
    counts = patch_t5_fast(model.encoder)
    print(f'FastT5 patched (MOMENT-1-small): {counts}, compile={args.compile}', flush=True)
    if args.compile:
        model.encoder = torch.compile(model.encoder)


def probe_code_sha():
    files = [
        HERE / 'train_small_fast.py',
        LARGE_DIR / 'fast_t5.py',
        TRAIN_DIR / 'train.py',
        TRAIN_DIR / 'data.py',
        TRAIN_DIR / 'schedule.py',
    ]
    return hashlib.sha256(json.dumps([(p.name, file_sha(p)) for p in files]).encode()).hexdigest()


class SmallFastRun:
    def __init__(self, args, cache, subset_idx):
        self.dir = Path(args.run_dir)
        self.args = args
        n_eff = len(subset_idx) if subset_idx is not None else cache.n_train
        self.identity = {
            'arm': args.arm,
            'seed': args.seed,
            'peak_lr': args.peak_lr,
            'batch_size': args.batch_size,
            'weight_decay': args.weight_decay,
            'clip': args.clip,
            'warmup': args.warmup,
            'decay_frac': DECAY_FRAC,
            'final_ratio': FINAL_RATIO,
            'hf_repo': HF_REPO,
            'hf_revision': HF_REVISION,
            'cache': cache.identity(),
            'torch': torch.__version__,
            'data_frac': args.data_frac,
            'n_train_eff': n_eff,
            'subset_seed': SUBSET_SEED if subset_idx is not None else None,
            'subset_hash': short_hash(subset_idx) if subset_idx is not None else 'full',
        }
        # Only add mask_mode to identity when fixed, preserving 100% legacy identity parity for random mode.
        if args.mask_mode != 'random':
            self.identity['mask_mode'] = args.mask_mode
            self.identity['fixed_mask_tag'] = FIXED_MASK_TAG
        self.code = probe_code_sha()
        path = self.dir / 'run.json'
        if path.exists():
            known = json.loads(path.read_text())
            if _normalize_identity(known['identity'], args.allow_torch_change) != _normalize_identity(self.identity, args.allow_torch_change):
                diff = {
                    k: (known['identity'].get(k), self.identity.get(k))
                    for k in set(known['identity']) | set(self.identity)
                    if known['identity'].get(k) != self.identity.get(k)
                }
                raise ValueError(f'{self.dir}: run identity differs {diff}')
            if known['code_sha256'] != self.code and not args.allow_code_change:
                raise ValueError(f'{self.dir}: code changed since run started (use --allow-code-change)')
        else:
            atomic_json(path, {
                'identity': self.identity,
                'mask_mode': args.mask_mode,
                'code_sha256': self.code,
                'host': platform.node(),
                'init_state': str(Path(args.init_state).resolve()) if getattr(args, 'init_state', None) else None,
                'created': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            })

    def state_path(self, step):
        return self.dir / 'states' / f'step_{step:06d}.pt'

    def latest_path(self, tag):
        return self.dir / 'states' / f'latest_{tag}.pt'

    def log_path(self, tag):
        return self.dir / 'logs' / f'steps_{tag}.jsonl'


def train_steps_fast(model, opt, run, cache, subset_idx, device, start, stop, lr_fn, tag, keep=(), on_keep=None):
    a = run.args
    stream = FlexibleTrainStream(
        cache, a.seed, a.batch_size, start, stop, subset_idx=subset_idx, mask_mode=a.mask_mode
    )
    loader = DataLoader(
        stream, batch_size=None, shuffle=False, num_workers=a.num_workers,
        pin_memory=(device.type == 'cuda'), prefetch_factor=2 if a.num_workers else None,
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
            rec = {
                'step': step,
                'epoch': batch['epoch'],
                'lr': lr,
                'loss': float(loss.detach()),
                'grad_norm': grad_norm,
                'clipped': grad_norm > a.clip,
                'idx': batch['idx_hash'],
                'mask': batch['mask_hash'],
                'sec': timings[-1],
            }
            if a.val_every and done % a.val_every == 0:
                rec['val_subset'] = evaluate_fast(
                    model, cache, device, a.batch_size, a.val_subset, num_workers=min(4, a.num_workers)
                )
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


def cmd_stable(args, run, cache, subset_idx, device):
    model = build_model(args.arm, args.seed).to(device)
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
        start = restore_state_compat(torch.load(path, map_location='cpu', weights_only=False), model, opt, run, device)
        print(f'Resumed stable from step {start} ({path.name})', flush=True)
    elif args.init_state:
        init_p = Path(args.init_state).resolve()
        if not init_p.exists():
            raise FileNotFoundError(f'--init-state not found: {init_p}')
        start = restore_state_compat(torch.load(init_p, map_location='cpu', weights_only=False), model, opt, run, device)
        print(f'Initialized new run dir {run.dir} read-only from {init_p} (step={start})', flush=True)
    else:
        torch.manual_seed(derived_seed(args.seed, DROPOUT_TAG))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(derived_seed(args.seed, DROPOUT_TAG))
        save_eval_model_clean(
            model, run.dir / 'models' / 'model_N000000.pth',
            {**run.identity, 'mask_mode': args.mask_mode, 'budget': 0, 'step': 0},
        )
    if start >= args.until:
        print(f'stable already at step {start} >= {args.until}', flush=True)
        return

    activate_fast_encoder(model, args)

    def on_keep(done):
        atomic_save(capture_state_clean(done, model, opt, run, 'stable'), run.state_path(done))
        val = evaluate_fast(model, cache, device, args.batch_size, num_workers=min(4, args.num_workers)) if args.full_val else None
        with open(run.dir / 'logs' / 'val_full.jsonl', 'a') as f:
            f.write(json.dumps({'phase': 'stable', 'step': done, 'val_loss': val}) + '\n')
        print(f'  saved stable state at step {done}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)

    timings = train_steps_fast(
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
    model = build_model(args.arm, args.seed).to(device)
    opt = make_fast_optimizer(model, args.peak_lr, args.weight_decay, device)
    tag = f'decay_N{budget:06d}'
    latest = run.latest_path(tag)
    source = latest if latest.exists() else run.state_path(branch)
    if not source.exists():
        raise FileNotFoundError(f'{source}: run `stable --keep {branch}` first')
    start = restore_state_compat(torch.load(source, map_location='cpu', weights_only=False), model, opt, run, device)
    print(f'Decay N={budget}: from step {start} ({source.name}) to {budget}', flush=True)

    activate_fast_encoder(model, args)

    timings = train_steps_fast(
        model, opt, run, cache, subset_idx, device, start, budget,
        lambda s: decay_lr(s, budget, args.peak_lr), tag,
    )
    val = evaluate_fast(model, cache, device, args.batch_size, num_workers=min(4, args.num_workers)) if args.full_val else None
    save_eval_model_clean(
        model, out,
        {**run.identity, 'mask_mode': args.mask_mode, 'budget': budget, 'step': budget, 'branch_step': branch, 'val_loss': val},
    )
    with open(run.dir / 'logs' / 'val_full.jsonl', 'a') as f:
        f.write(json.dumps({'phase': tag, 'step': budget, 'val_loss': val}) + '\n')
    if latest.exists():
        latest.unlink()
    atomic_json(run.dir / 'logs' / f'timing_{tag}.json', timing_summary(timings))
    print(f'Saved {out}' + (f'  full val {val:.6f}' if val is not None else ''), flush=True)


def cmd_verify_masks(args, cache):
    """Verify:
    1) mask_mode='random' preserves 100% identical batches & hashes vs legacy TrainStream / SubsetTrainStream.
    2) mask_mode='fixed' on 1/8 gives the EXACT same mask to the same original window across epochs 0, 1, 2
       AND gives the exact same mask to that window under data_frac=1.0.
    3) mask_mode='random' gives DIFFERENT masks to the same window across epochs 0 vs 1 vs 2.
    """
    seed = args.seed
    bs = args.batch_size
    sub_idx = fixed_subset_indices(cache.n_train, 0.125)
    spe = len(sub_idx) // bs

    print('=== [VERIFY 1] Default random-mask hash parity vs legacy TrainStream ===', flush=True)
    legacy_full = TrainStream(cache, seed, bs, 0, 3)
    new_full = FlexibleTrainStream(cache, seed, bs, 0, 3, subset_idx=None, mask_mode='random')
    for st in (0, 1, 2):
        b_old = legacy_full.batch(st)
        b_new = new_full.batch(st)
        assert b_old['idx_hash'] == b_new['idx_hash'], f'idx_hash mismatch at step {st}'
        assert b_old['mask_hash'] == b_new['mask_hash'], f'mask_hash mismatch at step {st}'
        assert torch.equal(b_old['patch_mask'], b_new['patch_mask']), f'patch_mask mismatch at step {st}'
        print(f'  full step {st}: idx_hash={b_new["idx_hash"]} mask_hash={b_new["mask_hash"]} [EXACT MATCH]', flush=True)

    print('\n=== [VERIFY 2] Fixed-mask consistency across Epoch 1 vs Epoch 2 (and Epoch 3) on 1/8 ===', flush=True)
    s_fix = FlexibleTrainStream(cache, seed, bs, 0, spe * 3, subset_idx=sub_idx, mask_mode='fixed')
    s_rnd = FlexibleTrainStream(cache, seed, bs, 0, spe * 3, subset_idx=sub_idx, mask_mode='random')
    p0 = s_fix.permutation(0)[:spe * bs]
    p1 = s_fix.permutation(1)[:spe * bs]
    p2 = s_fix.permutation(2)[:spe * bs]
    pos1 = {int(w): i for i, w in enumerate(p1)}
    pos2 = {int(w): i for i, w in enumerate(p2)}

    # Sample windows appearing in all 3 epochs (0-indexed epochs 0, 1, 2 => human epochs 1, 2, 3)
    sample_windows = []
    for i0, w in enumerate(p0):
        wi = int(w)
        if wi in pos1 and wi in pos2:
            sample_windows.append((wi, i0, pos1[wi], pos2[wi]))
            if len(sample_windows) >= args.n_samples:
                break

    records = []
    # Cache batches we pull so we don't recompute
    b_fix_cache, b_rnd_cache = {}, {}

    def get_mask(stream, cache_dict, step, row_in_batch):
        if step not in cache_dict:
            _, _, pm = stream.compute_masks(step)
            cache_dict[step] = pm
        return cache_dict[step][row_in_batch]

    for wi, i0, i1, i2 in sample_windows:
        st0, r0 = divmod(i0, bs)
        st1, r1 = divmod(i1, bs)
        st2, r2 = divmod(i2, bs)
        st1 += spe
        st2 += 2 * spe
        m_fix_e1 = get_mask(s_fix, b_fix_cache, st0, r0)
        m_fix_e2 = get_mask(s_fix, b_fix_cache, st1, r1)
        m_fix_e3 = get_mask(s_fix, b_fix_cache, st2, r2)

        # Direct call using original index (same call path as data_frac=1.0!)
        obs_w = cache.observed['train'][np.array([wi])]
        m_fix_full = fixed_patch_mask(obs_w, np.array([wi]), seed, tag=FIXED_MASK_TAG)[0]

        m_rnd_e1 = get_mask(s_rnd, b_rnd_cache, st0, r0)
        m_rnd_e2 = get_mask(s_rnd, b_rnd_cache, st1, r1)

        assert np.array_equal(m_fix_e1, m_fix_e2), f'Fixed mask mismatch ep1 vs ep2 for window {wi}'
        assert np.array_equal(m_fix_e1, m_fix_e3), f'Fixed mask mismatch ep1 vs ep3 for window {wi}'
        assert np.array_equal(m_fix_e1, m_fix_full), f'Fixed mask mismatch 1/8 vs full for window {wi}'
        assert not np.array_equal(m_rnd_e1, m_rnd_e2), f'Random mask unexpectedly identical for window {wi}'

        masked_idx = np.where(m_fix_e1 == 0)[0].tolist()
        rec = {
            'orig_window_idx': wi,
            'obs_len': int(obs_w[0]),
            'n_masked_patches': len(masked_idx),
            'ep1_step': int(st0),
            'ep2_step': int(st1),
            'ep3_step': int(st2),
            'fixed_mask_sha1_ep1': short_hash(m_fix_e1),
            'fixed_mask_sha1_ep2': short_hash(m_fix_e2),
            'fixed_mask_sha1_ep3': short_hash(m_fix_e3),
            'fixed_mask_sha1_full': short_hash(m_fix_full),
            'random_mask_sha1_ep1': short_hash(m_rnd_e1),
            'random_mask_sha1_ep2': short_hash(m_rnd_e2),
            'masked_patches': masked_idx,
            'fixed_ep1_eq_ep2': True,
            'fixed_125_eq_full': True,
            'random_ep1_ne_ep2': True,
        }
        records.append(rec)
        print(
            f'  win={wi:8d} | ep1(step={st0:4d}) sha={rec["fixed_mask_sha1_ep1"]} == '
            f'ep2(step={st1:4d}) sha={rec["fixed_mask_sha1_ep2"]} == '
            f'full sha={rec["fixed_mask_sha1_full"]} (n_mask={len(masked_idx)}, patches[:6]={masked_idx[:6]}) | '
            f'random ep1!=ep2 ({rec["random_mask_sha1_ep1"]} != {rec["random_mask_sha1_ep2"]})',
            flush=True,
        )

    out_path = Path(args.out) if args.out else (HERE / 'logs' / 'verify_fixed_mask.json')
    atomic_json(out_path, {
        'seed': seed,
        'fixed_mask_tag': FIXED_MASK_TAG,
        'subset_seed': SUBSET_SEED,
        'subset_hash_0125': short_hash(sub_idx),
        'steps_per_epoch_0125': spe,
        'n_samples_verified': len(records),
        'all_passed': True,
        'samples': records,
    })
    print(f'\n[VERIFY PASSED] Saved verification log to {out_path}', flush=True)


def parse_args(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--run-dir', default=None)
    a.add_argument('--arm', choices=['A1', 'A2'], default='A1')
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--data-frac', type=float, default=0.125)
    a.add_argument('--mask-mode', choices=['random', 'fixed'], default='random')
    a.add_argument('--warmup', type=int, default=WARMUP)
    a.add_argument('--peak-lr', type=float, default=1e-3)
    a.add_argument('--batch-size', type=int, default=2048)
    a.add_argument('--weight-decay', type=float, default=0.01)
    a.add_argument('--clip', type=float, default=1.0)
    a.add_argument('--num-workers', type=int, default=6)
    a.add_argument('--val-every', type=int, default=1000)
    a.add_argument('--val-subset', type=int, default=32768)
    a.add_argument('--no-full-val', dest='full_val', action='store_false')
    a.add_argument('--save-every', type=int, default=1000)
    a.add_argument('--cache', default=None)
    a.add_argument('--device', default='cuda')
    a.add_argument('--allow-code-change', action='store_true', default=True)
    a.add_argument('--allow-torch-change', action='store_true', default=True)
    a.add_argument('--no-prewarm', dest='prewarm', action='store_false')
    a.add_argument('--no-compile', dest='compile', action='store_false', default=True)
    a.add_argument('--init-state', default=None,
                   help='Read-only initial state .pt to resume into a NEW --run-dir (never modifies source)')
    sub = a.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('stable')
    s.add_argument('--until', type=int, required=True)
    s.add_argument('--keep', type=int, nargs='*', default=[])
    d = sub.add_parser('decay')
    d.add_argument('--budget', type=int, required=True)
    v = sub.add_parser('verify-masks')
    v.add_argument('--n-samples', type=int, default=10)
    v.add_argument('--out', default=None)
    return a.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.num_workers > 0:
        torch.multiprocessing.set_sharing_strategy('file_system')
    cache = WindowCache(args.cache) if args.cache else WindowCache()
    if args.cmd == 'verify-masks':
        cmd_verify_masks(args, cache)
        return
    if not args.run_dir:
        raise ValueError('--run-dir is required for stable and decay')
    device = torch.device(args.device)
    subset_idx = fixed_subset_indices(cache.n_train, args.data_frac)
    n_eff = len(subset_idx) if subset_idx is not None else cache.n_train
    print(
        f'Small Fast WSD: arm={args.arm} seed={args.seed} frac={args.data_frac} '
        f'mask_mode={args.mask_mode} n_train={n_eff}/{cache.n_train} '
        f'({n_eff // args.batch_size} steps/ep) lr={args.peak_lr} warmup={args.warmup} '
        f'subset_hash={short_hash(subset_idx) if subset_idx is not None else "full"}',
        flush=True,
    )
    run = SmallFastRun(args, cache, subset_idx)
    if args.prewarm:
        prewarm(cache)
    {'stable': cmd_stable, 'decay': cmd_decay}[args.cmd](args, run, cache, subset_idx, device)


if __name__ == '__main__':
    main()
