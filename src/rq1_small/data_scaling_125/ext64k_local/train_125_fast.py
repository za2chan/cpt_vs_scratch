#!/usr/bin/env python3
"""FAST wrapper for MOMENT-1-Small 0.125 data-scaling training (data_scaling_125/train_125.py).

Runs train_125.py's own code paths (subset, stream, schedule, resume, logging, run identity) and only swaps
the compute kernels, exactly as large_data_scaling_125/train_large_125_fast.py does for Large:
  * fast_t5.patch_t5_fast on the encoder (SDPA scale=1.0, F.gelu tanh, no fp32 wo upcast, F.rms_norm)
  * torch.compile(model.encoder)   (disable with --no-compile)
  * fused AdamW (same param groups / betas / weight decay)
  * clean state_dict keys (no _orig_mod prefixes) for states and eval models; eval runs uncompiled
Not bit-identical to train_125.py (kernel numerics and the dropout RNG stream inside SDPA differ).
Because the code hash differs from the run's original one, every invocation that resumes a run created by
train_125.py appends a record to run.json["code_changes"] (from/to sha, command, step range, host, time).
Usage: identical to train_125.py, plus optional --no-compile.
"""
import hashlib
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import torch

DS = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125')
LARGE_DIR = DS.parent / 'large_cpt_64k'
sys.path.insert(0, str(LARGE_DIR))

spec = importlib.util.spec_from_file_location('train_125', DS / 'train_125.py')
T = importlib.util.module_from_spec(spec)
sys.modules['train_125'] = T
spec.loader.exec_module(T)
import train as TR                       # noqa: E402  (../train/train.py, already on sys.path via train_125)
from fast_t5 import patch_t5_fast        # noqa: E402

COMPILE = True
ORIG_CODE = T.scaling_code_sha()


def fast_code_sha():
    files = [Path(__file__).resolve(), DS / 'train_125.py', LARGE_DIR / 'fast_t5.py',
             T.TRAIN_DIR / 'train.py', T.TRAIN_DIR / 'data.py', T.TRAIN_DIR / 'schedule.py']
    return hashlib.sha256(json.dumps([(p.name, TR.file_sha(p)) for p in files]).encode()).hexdigest()


def clean_state_dict(model):
    return {k.replace('._orig_mod.', '.').removeprefix('_orig_mod.'): v for k, v in model.state_dict().items()}


def capture_state_clean(step, model, opt, run, phase):
    st = TR.capture_state(step, model, opt, run, phase)
    st['model'] = clean_state_dict(model)
    return st


def save_eval_model_clean(model, path, meta):
    TR.atomic_save({'model_state_dict': clean_state_dict(model), 'meta': meta}, path)


def evaluate_uncompiled(model, cache, device, batch_size, subset=None):
    enc = model.encoder
    orig = getattr(enc, '_orig_mod', None)
    if orig is not None:
        model.encoder = orig
    try:
        return TR.evaluate(model, cache, device, batch_size, subset)
    finally:
        if orig is not None:
            model.encoder = enc


def make_fast_optimizer(model, lr, weight_decay):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{'params': [p for n, p in named if not any(k in n for k in TR.NO_DECAY)], 'weight_decay': weight_decay},
              {'params': [p for n, p in named if any(k in n for k in TR.NO_DECAY)], 'weight_decay': 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), fused=torch.cuda.is_available())


_orig_train_steps = T.train_steps_scaling


def train_steps_fast(model, *a, **k):
    # called after build + restore_state, before the first step -> activate fast kernels here
    if not getattr(model, '_fast_active', False):
        counts = patch_t5_fast(model.encoder)
        print(f'FastT5 patched: {counts}, compile={COMPILE}, fused_adamw=True', flush=True)
        if COMPILE:
            model.encoder = torch.compile(model.encoder)
        model._fast_active = True
    return _orig_train_steps(model, *a, **k)


T.make_optimizer = make_fast_optimizer
T.capture_state = capture_state_clean
T.save_eval_model = save_eval_model_clean
T.evaluate = evaluate_uncompiled
T.train_steps_scaling = train_steps_fast
T.scaling_code_sha = fast_code_sha


def main(argv=None):
    global COMPILE
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--no-compile' in argv:
        argv.remove('--no-compile')
        COMPILE = False
    args = T.parse_args(argv)
    device = torch.device(args.device)
    cache = T.WindowCache(args.cache) if args.cache else T.WindowCache()
    subset_idx = T.fixed_subset_indices(cache.n_train, args.data_frac)
    n_eff = len(subset_idx) if subset_idx is not None else cache.n_train
    print(f'[FAST] Data scaling: frac={args.data_frac} n_train={n_eff}/{cache.n_train} '
          f'({n_eff // args.batch_size} steps/ep) warmup={args.warmup} '
          f'subset_hash={T.short_hash(subset_idx) if subset_idx is not None else "full"}', flush=True)
    rj = Path(args.run_dir) / 'run.json'
    known_code = json.loads(rj.read_text())['code_sha256'] if rj.exists() else None
    new_code = fast_code_sha()
    if known_code is not None and known_code != new_code:
        args.allow_code_change = True      # identity is still checked strictly by ScalingRun / restore_state
    run = T.ScalingRun(args, cache, subset_idx)
    if known_code is not None and known_code != new_code:
        known = json.loads(rj.read_text())
        known.setdefault('code_changes', []).append({
            'from': known_code, 'to': new_code, 'original_train_125_sha': ORIG_CODE,
            'code': 'train_125_fast.py (FastT5 + torch.compile + fused AdamW)', 'compile': COMPILE,
            'cmd': args.cmd, 'until': getattr(args, 'until', None), 'budget': getattr(args, 'budget', None),
            'host': platform.node(), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
        T.atomic_json(rj, known)
        print(f'[FAST] code change recorded in {rj}', flush=True)
    if args.prewarm:
        T.prewarm(cache)
    {'stable': T.cmd_stable, 'decay': T.cmd_decay}[args.cmd](args, run, cache, subset_idx, device)


if __name__ == '__main__':
    main()
