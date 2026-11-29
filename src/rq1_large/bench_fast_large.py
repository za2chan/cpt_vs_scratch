#!/usr/bin/env python3
"""Verify numerical equivalence, peak VRAM, and step throughput for MOMENT-1-Large optimizations.

Does NOT modify any existing training files or checkpoints (safe to run alongside active server02/03 runs).
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent / 'train'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TRAIN_DIR))

from data import PATCH_LEN, TrainStream, WindowCache
from fast_t5 import patch_t5_fast
from train import NO_DECAY, masked_loss
from train_large_wsd import build_large_cpt


def make_opt(model, lr=3e-4, wd=0.01, fused=False):
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {'params': [p for n, p in named if not any(k in n for k in NO_DECAY)], 'weight_decay': wd},
        {'params': [p for n, p in named if any(k in n for k in NO_DECAY)], 'weight_decay': 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999), fused=fused)


def set_dropout(model, p):
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = p
        if hasattr(m, 'dropout') and isinstance(m.dropout, float):
            m.dropout = p


def step_once(model, opt, batch, device, mb):
    opt.zero_grad(set_to_none=True)
    B = len(batch['x'])
    if mb >= B:
        loss, _, _ = masked_loss(model, batch, device)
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
            (sub_loss * (float(sub_cnt.item()) / total_count)).backward()
            total_sq += float(sub_sq.item())
        loss_val = total_sq / total_count
    params = [p for p in model.parameters() if p.requires_grad]
    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    opt.step()
    return loss_val, gnorm


def verify_numerical_equivalence(batches, device):
    print('\n=== 1. NUMERICAL EQUIVALENCE CHECK (dropout=0, B=512, 3 steps) ===', flush=True)
    small_batches = [{k: (v[:512] if torch.is_tensor(v) else v) for k, v in b.items()} for b in batches[:3]]

    # Reference: original eager + grad_ckpt ON + unfused AdamW
    m_ref = build_large_cpt().to(device)
    set_dropout(m_ref, 0.0)
    m_ref.train()
    opt_ref = make_opt(m_ref, fused=False)
    ref_losses, ref_gnorms = [], []
    for b in small_batches:
        lv, gn = step_once(m_ref, opt_ref, b, device, mb=512)
        ref_losses.append(lv)
        ref_gnorms.append(gn)
    ref_w = {k: v.detach().cpu().float() for k, v in m_ref.state_dict().items()}
    del m_ref, opt_ref
    gc.collect(); torch.cuda.empty_cache()

    # Optimized: fast_t5 + grad_ckpt OFF + fused AdamW + torch.compile(encoder)
    m_opt = build_large_cpt().to(device)
    m_opt.encoder.gradient_checkpointing_disable()
    counts = patch_t5_fast(m_opt.encoder)
    print(f'Patched modules: {counts}', flush=True)
    set_dropout(m_opt, 0.0)
    m_opt.encoder = torch.compile(m_opt.encoder)
    m_opt.train()
    opt_fast = make_opt(m_opt, fused=True)
    opt_losses, opt_gnorms = [], []
    for b in small_batches:
        lv, gn = step_once(m_opt, opt_fast, b, device, mb=512)
        opt_losses.append(lv)
        opt_gnorms.append(gn)
    opt_w = {k.replace('_orig_mod.', ''): v.detach().cpu().float() for k, v in m_opt.state_dict().items()}

    max_w_diff = max((ref_w[k] - opt_w[k]).abs().max().item() for k in ref_w)
    rel_w_diffs = []
    for k in ref_w:
        denom = ref_w[k].norm().item()
        if denom > 0:
            rel_w_diffs.append((ref_w[k] - opt_w[k]).norm().item() / denom)
    print('Step | Ref Loss   | Opt Loss   | Abs Diff  | Ref gnorm | Opt gnorm', flush=True)
    for i in range(len(ref_losses)):
        print(f'  {i+1}  | {ref_losses[i]:.8f} | {opt_losses[i]:.8f} | {abs(ref_losses[i]-opt_losses[i]):.2e}  | '
              f'{ref_gnorms[i]:.6f}  | {opt_gnorms[i]:.6f}', flush=True)
    print(f'After 3 steps: max |dW| = {max_w_diff:.3e}, max rel ||dW||/||W|| = {max(rel_w_diffs):.3e}', flush=True)

    del m_opt, opt_fast, ref_w, opt_w
    gc.collect(); torch.cuda.empty_cache()


def run_bench(name, batches, device, *, grad_ckpt, fast_patch, compile_enc, fused_opt, mb, warmup=3, steps=10):
    torch._dynamo.reset()
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    model = None
    opt = None
    try:
        model = build_large_cpt().to(device)
        if grad_ckpt:
            model.encoder.gradient_checkpointing_enable()
        else:
            model.encoder.gradient_checkpointing_disable()
        if fast_patch:
            patch_t5_fast(model.encoder)
        if compile_enc:
            model.encoder = torch.compile(model.encoder)
        model.train()
        opt = make_opt(model, fused=fused_opt)

        # Warmup (includes torch.compile compilation time)
        t_w0 = time.time()
        for i in range(warmup):
            lv, gn = step_once(model, opt, batches[i % len(batches)], device, mb=mb)
        torch.cuda.synchronize()
        warmup_sec = time.time() - t_w0

        # Measure steady-state steps
        times = []
        for i in range(steps):
            torch.cuda.synchronize()
            t0 = time.time()
            lv, gn = step_once(model, opt, batches[(warmup + i) % len(batches)], device, mb=mb)
            torch.cuda.synchronize()
            times.append(time.time() - t0)

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        med = float(np.median(times))
        mean = float(np.mean(times))
        mfu = 245.0 / (med * 835.0) * 100.0  # ~245 TFLOPs/step vs H200 NVL 835 TFLOPS BF16
        print(f'{name:44s} | {med:6.3f}s (mean {mean:.3f}s) | peak {peak_gb:6.2f} GiB | MFU ~{mfu:4.1f}% | warmup {warmup_sec:5.1f}s | loss={lv:.4f}', flush=True)
        res = {'name': name, 'status': 'ok', 'median_s': med, 'mean_s': mean, 'peak_gib': peak_gb, 'mfu_pct': mfu, 'warmup_s': warmup_sec}
    except torch.OutOfMemoryError:
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        print(f'{name:44s} | OOM (peak alloc before OOM: {peak_gb:.2f} GiB)', flush=True)
        res = {'name': name, 'status': 'oom', 'peak_gib': peak_gb}
    finally:
        del model, opt
        torch._dynamo.reset()
        gc.collect(); torch.cuda.empty_cache()
    return res


def main():
    device = torch.device('cuda')
    print(f'GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GiB', flush=True)
    print(f'PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}', flush=True)

    # Load 14 real batches into RAM once so DataLoader/NFS noise doesn't confound GPU kernel timing
    cache = WindowCache()
    stream = TrainStream(cache, seed=0, batch_size=2048, start=0, stop=14)
    print('Loading 14 real B=2048 batches from WindowCache into RAM...', flush=True)
    batches = [stream[i] for i in range(14)]

    verify_numerical_equivalence(batches, device)

    print('\n=== 2. SPEED & PEAK VRAM BENCHMARK (Real B=2048 batches, dropout=0.1) ===', flush=True)
    # Run lower-VRAM configs before B=2048 non-ckpt because ixGPU OOM can poison the CUDA context.
    configs = [
        ('1. Baseline (ckpt=ON, eager, mb=2048)',          dict(grad_ckpt=True,  fast_patch=False, compile_enc=False, fused_opt=False, mb=2048)),
        ('2. FastT5 + ckpt=ON  + compile + fused, 2048',   dict(grad_ckpt=True,  fast_patch=True,  compile_enc=True,  fused_opt=True,  mb=2048)),
        ('3. FastT5 + ckpt=OFF + fused, mb=1024',          dict(grad_ckpt=False, fast_patch=True,  compile_enc=False, fused_opt=True,  mb=1024)),
        ('4. FastT5 + ckpt=OFF + compile + fused, 1024',   dict(grad_ckpt=False, fast_patch=True,  compile_enc=True,  fused_opt=True,  mb=1024)),
        ('5. FastT5 + ckpt=OFF + fused, mb=2048',          dict(grad_ckpt=False, fast_patch=True,  compile_enc=False, fused_opt=True,  mb=2048)),
        ('6. FastT5 + ckpt=OFF + compile + fused, 2048',   dict(grad_ckpt=False, fast_patch=True,  compile_enc=True,  fused_opt=True,  mb=2048)),
    ]
    results = []
    for name, kw in configs:
        results.append(run_bench(name, batches, device, **kw))

    out = HERE / 'logs' / 'bench_fast_large.json'
    out.write_text(json.dumps(results, indent=2))
    print(f'\nSaved benchmark summary to {out}', flush=True)


if __name__ == '__main__':
    main()
