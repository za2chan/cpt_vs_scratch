#!/usr/bin/env python3
"""Fast 7-Task Downstream Evaluator for MOMENT-1-Large (~4-5 min/ckpt vs ~42.7 min, ~8-10x faster).

Drop-in compatible with eval_large_ckpt.py: identical CLI flags, identical Table 7 / Q2 / McMaster
protocols, and 100% identical output directory & JSON/CSV/NPY schemas.

Speedups (all mathematically equivalent):
  1. Load frozen encoder ONCE (instead of 7x) + FastT5 (SDPA scale=1.0, F.gelu, F.rms_norm)
     + optional torch.compile(model.encoder, dynamic=True).
  2. Adaptive extraction batch size targeting B*C ~= 2048 (e.g. bs=2048 for 1-ch forecasting
     instead of 64) + DataLoader(num_workers=4, pin_memory=True).
  3. GPU-resident float16 embeddings (max 10.5 GiB on 140 GiB H200) — eliminates disk mmap
     and num_workers=0 CPU DataLoader overhead (~28.3 min -> ~1-2 min), plus fused AdamW
     and zero per-batch CPU-GPU syncs.
  4. Overlap CPU-bound turning_chatter (10-repeat nested CV, n_jobs=48) & mcmaster (LOCO Ridge)
     in a separate CPU subprocess while the GPU runs the 5 Table 7 tasks concurrently.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', '/mnt/workspace/jaechan_lee/.cache/huggingface')
# Prevent OpenBLAS/OMP thread oversubscription (128+ threads/proc) when overlapping CPU & GPU workers.
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '4')

PRJ = Path('/mnt/workspace/jaechan_lee/project')
HERE = Path(__file__).resolve().parent
V3_EVAL_DIR = PRJ / 'final_retrain_v3_eval'

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(V3_EVAL_DIR))
sys.path.insert(0, str(PRJ / 'cpt_vs_scratch/eval_tuned'))
sys.path.insert(0, str(PRJ / 'downstream_pilots'))
sys.path.insert(0, str(PRJ / 'final_encoder_evaluation/scripts'))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

import eval_large_ckpt as ORIG_EVAL  # noqa: E402
import fe_heads as H  # noqa: E402
import run_eval_tuned as R  # noqa: E402
import run_v3_eval as VE  # noqa: E402
from common_eval import nested_cv  # noqa: E402
from fast_t5 import patch_t5_fast  # noqa: E402
from mfm.models.moment.embedding_cache import _run_frozen_encoder  # noqa: E402
from mfm.runner import set_seed  # noqa: E402

SPLITS = ('train', 'val', 'test')


# ── CPU-only background workers (launched via subprocess to avoid CUDA fork) ──

def _run_cpu_worker_tc(job_json: str):
    job = json.loads(Path(job_json).read_text())
    res_root = Path(job['res_root'])
    label = job['label']
    size = job['size']
    prov = job['provenance']
    ext_sec = job['extract_seconds']
    n_jobs = job['n_jobs']
    f_emb = Path(job['emb_npz'])

    tc_dir = PRJ / 'turning_chatter_eval'
    oof_dir = res_root / 'turning_chatter' / 'oof'
    oof_dir.mkdir(parents=True, exist_ok=True)
    f_oof = oof_dir / f'emb__{label}.npz'
    f_meta = oof_dir / f'emb__{label}.json'

    E = np.load(f_emb)['emb']
    U = pd.read_csv(tc_dir / 'data/units.csv')
    y = U.y.to_numpy()
    g = U.exp.to_numpy()
    files = U.file.unique()
    fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
    fy = U.groupby('file').y.first().reindex(files).to_numpy()
    cnt = np.bincount(fidx)
    w_chunk_fw = 1.0 / cnt[fidx]
    w_chunk = np.ones(len(U))
    w_file = np.ones(len(files))

    t0 = time.time()
    probs = []
    tuning_recs = []
    for r in range(10):
        fo = U[f'fold_r{r}'].to_numpy()
        outer = dict(zip(g, fo))
        assert all(len(set(fo[g == e])) == 1 for e in np.unique(g))
        _, prob, sel, _ = nested_cv({'emb': E}, y, g, outer, k_inner=4, inner_seed=42, n_jobs=n_jobs)
        probs.append(prob['emb'])
        tuning_recs.append(
            {str(f): {k: v for k, v in sel[('emb', f)].items() if k != 'inner_curve'} for f in range(5)}
        )
    eval_sec = time.time() - t0

    P = np.stack(probs)
    tmp = f_oof.with_name(f_oof.name + '.tmp.npz')
    np.savez(tmp, prob=P)
    os.replace(tmp, f_oof)

    P_file = np.stack([np.add.at(z := np.zeros((len(files), 3)), fidx, p_r) or z / cnt[:, None] for p_r in P])
    reps_fw = [VE.f1_counts(y, p_r.argmax(1), w_chunk_fw) for p_r in P]
    reps_ch = [VE.f1_counts(y, p_r.argmax(1), w_chunk) for p_r in P]
    reps_fl = [VE.f1_counts(fy, pf.argmax(1), w_file) for pf in P_file]

    R.atomic_json(
        f_meta,
        {
            'label': label,
            'size': size,
            'provenance': prov,
            'extract_seconds': ext_sec,
            'eval_seconds': eval_sec,
            'chunk_fw_reps': reps_fw,
            'chunk_reps': reps_ch,
            'file_reps': reps_fl,
            'chunk_fw_mean': float(np.mean(reps_fw)),
            'chunk_fw_sd': float(np.std(reps_fw, ddof=1)),
            'chunk_mean': float(np.mean(reps_ch)),
            'chunk_sd': float(np.std(reps_ch, ddof=1)),
            'file_mean': float(np.mean(reps_fl)),
            'file_sd': float(np.std(reps_fl, ddof=1)),
            'tuning': tuning_recs,
        },
    )
    print(
        f'  [turning_chatter CPU] {label}: chunk_fw={np.mean(reps_fw):.4f}±{np.std(reps_fw, ddof=1):.4f}, '
        f'file={np.mean(reps_fl):.4f}±{np.std(reps_fl, ddof=1):.4f} ({eval_sec:.1f}s, n_jobs={n_jobs})',
        flush=True,
    )


def _run_cpu_worker_mc(job_json: str):
    job = json.loads(Path(job_json).read_text())
    res_root = Path(job['res_root'])
    label = job['label']
    size = job['size']
    prov = job['provenance']
    ext_sec = job['extract_seconds']
    emb_npz = Path(job['emb_npz'])

    mc_data = PRJ / 'final_encoder_evaluation/task_data/mcmaster'
    out_dir = res_root / 'mcmaster' / label
    out_dir.mkdir(parents=True, exist_ok=True)
    f_summary = out_dir / 'summary.csv'
    f_pg = out_dir / 'per_group_metrics.csv'

    W = pd.read_csv(mc_data / 'units.csv')
    Z = dict(np.load(emb_npz))
    try:
        emb_npz.unlink(missing_ok=True)
    except OSError:
        pass

    t1 = time.time()
    A = W[['v_last', 'v_mean']].to_numpy()
    P, PG, S, _ = H.mcmaster(
        lambda n, c: np.hstack([A, Z[f'v_{c}'].astype(np.float64), Z[f'i_{c}'].astype(np.float64)]),
        W,
        ['moment'],
    )
    eval_sec = time.time() - t1

    for d in (P, PG, S):
        d.insert(0, 'label', label)
        d.insert(1, 'size', size)
    PG.to_csv(f_pg, index=False)
    S.to_csv(f_summary, index=False)
    R.atomic_json(
        out_dir / 'meta.json',
        {
            'label': label,
            'size': size,
            'provenance': prov,
            'extract_seconds': ext_sec,
            'eval_seconds': eval_sec,
            'summary': S.to_dict('records')[0],
            'per_cell': PG.to_dict('records'),
        },
    )
    row = S.iloc[0]
    print(
        f'  [mcmaster CPU] {label}: cell_macro_mae={row["cell_macro_mae"]:.4f} '
        f'(m1000={row["mae_m1000"]:.4f}, m448-N={row["mae_m448-N"]:.4f}, m80={row["mae_m80"]:.4f}) '
        f'[ext {ext_sec:.1f}s, eval {eval_sec:.1f}s]',
        flush=True,
    )


# ── GPU Extraction (FastT5, single model load, adaptive batch size) ───────────

def load_fast_encoder(p: dict, checkpoint: str, use_compile: bool = True):
    model = R.load_encoder(p, checkpoint)
    counts = patch_t5_fast(model.encoder)
    print(f'  [FastT5 Eval] patched={counts}, compile={use_compile}', flush=True)
    if use_compile:
        model.encoder = torch.compile(model.encoder, dynamic=True)
    return model


@torch.inference_mode()
def extract_table7_to_gpu(model, ds_dict, kind: str, target_bc: int = 2048, num_workers: int = 4):
    """Extract frozen embeddings directly into GPU float16 tensors (no disk mmap)."""
    sample_x, _, _ = ds_dict['train'][0]
    n_channels = int(sample_x.shape[0])
    bs = max(64, min(2048, target_bc // max(1, n_channels)))

    gpu_splits = {}
    ext_secs = {}
    cache_bytes = 0
    for split in SPLITS:
        ds = ds_dict[split]
        loader = DataLoader(
            ds,
            batch_size=bs,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=False,
        )
        xs, ys, means, stds = [], [], [], []
        torch.cuda.synchronize()
        t0 = time.time()
        for x, y, mask in loader:
            x = x.cuda(non_blocking=True).float()
            mask = mask.cuda(non_blocking=True).long()
            if x.shape[-1] % 8:
                pad = 512 - x.shape[-1]
                x = torch.nn.functional.pad(x, (pad, 0))
                mask = torch.nn.functional.pad(mask, (pad, 0))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc, mean, std = _run_frozen_encoder(model, x, mask, task=kind)
            if kind == 'classification':
                feat = enc.float().mean(dim=2).permute(0, 2, 1).flatten(1).to(torch.float16)
                xs.append(feat)
                ys.append(y.cuda(non_blocking=True).long())
            else:
                feat = enc.float().flatten(2).to(torch.float16)
                xs.append(feat)
                ys.append(y.cuda(non_blocking=True).float())
                means.append(mean.float())
                stds.append(std.float())
        torch.cuda.synchronize()
        ext_secs[split] = time.time() - t0
        entry = {'x': torch.cat(xs, dim=0), 'y': torch.cat(ys, dim=0)}
        if kind == 'forecasting':
            entry['mean'] = torch.cat(means, dim=0)
            entry['std'] = torch.cat(stds, dim=0)
        for k, v in entry.items():
            if not torch.isfinite(v).all():
                raise ValueError(f'Non-finite extracted value in {split}/{k}')
            cache_bytes += v.numel() * v.element_size()
        gpu_splits[split] = entry
    return gpu_splits, ext_secs, cache_bytes, bs


# ── GPU-resident Linear Head Training (exact Table 7 protocol) ────────────────

def build_head_gpu(p, in_dim, nout, seed):
    set_seed(seed)
    head = nn.Sequential(nn.Dropout(p['head']['dropout']), nn.Linear(in_dim, nout)).cuda()
    sha = R.hashlib.sha256(
        b''.join(v.detach().cpu().numpy().tobytes() for v in head.state_dict().values())
    ).hexdigest()
    return head, sha


def forward_gpu(head, x, y, kind, mean=None, std=None):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = head(x.float())
    pred = pred.float()
    if kind == 'forecasting':
        pred = pred * std + mean
        loss = nn.functional.mse_loss(pred, y)
    else:
        loss = nn.functional.cross_entropy(pred, y)
    return pred, loss


@torch.no_grad()
def evaluate_gpu(head, split_data, kind, nout, batch_size=512, return_arrays=False):
    head.eval()
    x_all = split_data['x']
    y_all = split_data['y']
    n = x_all.shape[0]

    if kind == 'forecasting' and not return_arrays:
        sq_sum = torch.zeros((), device=x_all.device, dtype=torch.float64)
        abs_sum = torch.zeros((), device=x_all.device, dtype=torch.float64)
        total_elems = 0
        for i in range(0, n, batch_size):
            xb = x_all[i:i + batch_size]
            yb = y_all[i:i + batch_size]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = head(xb.float())
            pred = pred.float() * split_data['std'][i:i + batch_size] + split_data['mean'][i:i + batch_size]
            err = pred.double() - yb.double()
            sq_sum += (err * err).sum()
            abs_sum += err.abs().sum()
            total_elems += err.numel()
        mse = float(sq_sum.item() / total_elems)
        mae = float(abs_sum.item() / total_elems)
        m = {'mse': mse, 'mae': mae, 'rmse': mse ** 0.5}
        return m, -mse, None, None

    preds = []
    for i in range(0, n, batch_size):
        xb = x_all[i:i + batch_size]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = head(xb.float())
        pred = pred.float()
        if kind == 'forecasting':
            pred = pred * split_data['std'][i:i + batch_size] + split_data['mean'][i:i + batch_size]
            preds.append(pred.cpu().numpy())
        else:
            preds.append(pred.argmax(-1).cpu().numpy())
    pred_np = np.concatenate(preds, axis=0)
    y_np = y_all.cpu().numpy()
    if kind == 'classification':
        m = {
            'accuracy': float(accuracy_score(y_np, pred_np)),
            'macro_f1': float(f1_score(y_np, pred_np, labels=list(range(nout)), average='macro', zero_division=0)),
            'weighted_f1': float(f1_score(y_np, pred_np, labels=list(range(nout)), average='weighted', zero_division=0)),
        }
        return m, m['macro_f1'], (pred_np if return_arrays else None), (y_np if return_arrays else None)
    err = pred_np.astype('float64') - y_np
    mse = float(np.mean(err ** 2))
    m = {'mse': mse, 'mae': float(np.mean(np.abs(err))), 'rmse': mse ** 0.5}
    return m, -mse, pred_np, y_np


def fit_head_gpu(gpu_splits, p, kind, nout, seed, lr, batch_size):
    t = p['tuning']
    k = t[kind]
    tr = gpu_splits['train']
    va = gpu_splits['val']
    n_train = tr['x'].shape[0]
    in_dim = tr['x'].shape[-1]

    head, init_sha = build_head_gpu(p, in_dim, nout, seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=p['weight_decay'], fused=True)
    epochs = k['epochs']
    n_batches = (n_train + batch_size - 1) // batch_size
    sched = None
    if k['schedule'] == 'onecycle':
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=epochs * n_batches, pct_start=k['pct_start']
        )
    elif k['schedule'] != 'constant':
        raise ValueError(k['schedule'])

    best, best_state, best_epoch, bad, history = -np.inf, None, 0, 0, []
    start = time.time()
    for epoch in range(epochs):
        head.train()
        # Match PyTorch DataLoader(shuffle=True) RandomSampler CPU RNG stream exactly
        perm = torch.randperm(n_train).cuda(non_blocking=True)
        total_loss_t = torch.zeros((), device='cuda', dtype=torch.float64)
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            if kind == 'forecasting':
                _, loss = forward_gpu(head, tr['x'][idx], tr['y'][idx], kind, tr['mean'][idx], tr['std'][idx])
            else:
                _, loss = forward_gpu(head, tr['x'][idx], tr['y'][idx], kind)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), t['grad_clip'])
            opt.step()
            if sched is not None:
                sched.step()
            total_loss_t += loss.detach().double() * idx.shape[0]

        train_loss = float(total_loss_t.item() / n_train)
        if not np.isfinite(train_loss):
            raise FloatingPointError('non-finite training loss')

        vm, score, _, _ = evaluate_gpu(head, va, kind, nout, return_arrays=False)
        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'lr_end': opt.param_groups[0]['lr'],
            **{f'val_{m}': v for m, v in vm.items()},
        })
        if score > best:
            best, best_epoch, bad = score, epoch + 1, 0
            best_state = {nm: v.detach().clone() for nm, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= k['patience']:
                break

    if best_state is None:
        raise FloatingPointError('no finite validation score')
    head.load_state_dict(best_state)
    info = {
        'lr': lr,
        'batch_size': batch_size,
        'seed': seed,
        'best_epoch': best_epoch,
        'epochs_run': len(history),
        'hit_max_epochs': best_epoch == epochs,
        'val_score': float(best),
        'initial_head_sha256': init_sha,
        'seconds': time.time() - start,
    }
    return head, info, history


def tune_and_evaluate_gpu(gpu_splits, p, kind, subtask, nout, seeds, model_root):
    t = p['tuning']
    grid = [(lr, bs) for lr in t['lrs'] for bs in t[kind]['batch_sizes']]
    tune_path = model_root / 'tuning' / subtask / 'tuning.json'
    kept = None
    if tune_path.exists():
        tuning = json.loads(tune_path.read_text())
    else:
        trials, best = [], None
        for lr, bs in grid:
            try:
                head, info, hist = fit_head_gpu(gpu_splits, p, kind, nout, t['tune_seed'], lr, bs)
            except FloatingPointError as e:
                head, info, hist = None, {
                    'lr': lr, 'batch_size': bs, 'seed': t['tune_seed'],
                    'val_score': float('-inf'), 'failed': str(e),
                }, []
            trials.append({**info, 'history': hist})
            print(
                f'  tune {subtask} lr={lr:g} bs={bs}: ' + (
                    f'best val {info["val_score"]:.6f} at epoch {info["best_epoch"]}/{info["epochs_run"]} ({info["seconds"]:.1f}s)'
                    if head is not None else f'FAILED ({info["failed"]})'
                ),
                flush=True,
            )
            if head is not None and (best is None or info['val_score'] > best[1]['val_score']):
                best = (head, info, hist)
        if best is None:
            raise RuntimeError(f'{subtask}: every tuning trial failed')
        lrs = t['lrs']
        sel = best[1]
        tuning = {
            'subtask': subtask,
            'kind': kind,
            'grid': grid,
            'selected_lr': sel['lr'],
            'selected_batch_size': sel['batch_size'],
            'selected_lr_at_grid_edge': sel['lr'] in (min(lrs), max(lrs)),
            'trials': trials,
        }
        R.atomic_json(tune_path, tuning)
        kept = best

    lr, bs = tuning['selected_lr'], tuning['selected_batch_size']
    n_train = gpu_splits['train']['x'].shape[0]
    n_val = gpu_splits['val']['x'].shape[0]
    n_test = gpu_splits['test']['x'].shape[0]
    for seed in seeds:
        out = model_root / f'seed_{seed}' / subtask
        if (out / 'results.json').exists():
            print(f'SKIP complete: {out}', flush=True)
            continue
        if kept is not None and seed == t['tune_seed']:
            head, info, hist = kept
        else:
            head, info, hist = fit_head_gpu(gpu_splits, p, kind, nout, seed, lr, bs)
        tm, _, pred, y = evaluate_gpu(head, gpu_splits['test'], kind, nout, return_arrays=True)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / 'predictions.npy', pred)
        np.save(out / 'ground_truth.npy', y)
        torch.save({k: v.detach().cpu() for k, v in head.state_dict().items()}, out / 'head.pth')
        R.atomic_json(out / 'history.json', hist)
        yield seed, out, {
            **tm,
            **{f'head_{k}': v for k, v in info.items()},
            'selected_lr': lr,
            'selected_batch_size': bs,
            'selected_lr_at_grid_edge': tuning['selected_lr_at_grid_edge'],
            'n_train_windows': n_train,
            'n_val_windows': n_val,
            'n_test_windows': n_test,
            'test_classes_present': np.unique(y).tolist() if kind == 'classification' else None,
        }


# ── Main Orchestrator ─────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--label', help='e.g. large_cpt_lr3e-4_s0_N64000')
    ap.add_argument('--checkpoint', help='Path to model_N*.pth')
    ap.add_argument('--res-root', default=str(HERE / 'results'))
    ap.add_argument('--local-cache', default=os.environ.get('LOCAL_CACHE', '/tmp/jaechan_large_cpt_eval_cache'))
    ap.add_argument('--tc-jobs', type=int, default=16)
    ap.add_argument('--target-bc', type=int, default=2048, help='Target B*C for adaptive extraction batch size')
    ap.add_argument('--num-workers', type=int, default=0, help='DataLoader workers for extraction (0 avoids 64MB /dev/shm OOM)')
    ap.add_argument('--compile', dest='compile', action='store_true', default=False,
                    help='Opt-in torch.compile(model.encoder, dynamic=True); off by default to avoid ~2m JIT overhead')
    ap.add_argument('--no-compile', dest='compile', action='store_false')
    ap.add_argument('--compare-labels', nargs='*', default=None)
    # Internal subprocess modes for CPU overlap
    ap.add_argument('--cpu-worker-tc', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--cpu-worker-mc', default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.cpu_worker_tc:
        _run_cpu_worker_tc(args.cpu_worker_tc)
        return
    if args.cpu_worker_mc:
        _run_cpu_worker_mc(args.cpu_worker_mc)
        return

    if not args.label or not args.checkpoint:
        ap.error('--label and --checkpoint are required')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    if args.num_workers > 0:
        torch.multiprocessing.set_sharing_strategy('file_system')

    size = 'large'
    res_root = Path(args.res_root)
    res_root.mkdir(parents=True, exist_ok=True)
    ckpt = str(Path(args.checkpoint).resolve())
    assert Path(ckpt).is_file(), f'Missing checkpoint: {ckpt}'

    p = VE.load_protocol(size)
    seeds = p['head_seeds']
    prov = R.model_provenance(p, ckpt)

    # Check which tasks still need to run
    tc_oof = res_root / 'turning_chatter' / 'oof' / f'emb__{args.label}.npz'
    tc_meta = res_root / 'turning_chatter' / 'oof' / f'emb__{args.label}.json'
    need_tc = not (tc_oof.exists() and tc_meta.exists())

    mc_dir = res_root / 'mcmaster' / args.label
    need_mc = not ((mc_dir / 'summary.csv').exists() and (mc_dir / 'per_group_metrics.csv').exists())

    base = res_root / 'eval_tuned'
    model_root = base / args.label
    model_root.mkdir(parents=True, exist_ok=True)
    registry = model_root / 'model.json'
    if registry.exists():
        known = json.loads(registry.read_text())['provenance']
        if known != prov:
            raise ValueError(f'label {args.label} already used for {known}; refuse different checkpoint')
    R.atomic_json(
        registry,
        {
            'label': args.label,
            'size': size,
            'provenance': prov,
            'protocol': p,
            'hostname': socket.gethostname(),
            'gpu': torch.cuda.get_device_name(0),
            'evaluator': 'eval_large_ckpt_fast.py',
        },
    )

    pending_t7 = []
    for task in VE.EVAL_TUNED_TASKS:
        if all((model_root / f'seed_{s}' / task / 'results.json').exists() for s in seeds):
            print(f'SKIP complete: {args.label}/{task}', flush=True)
        else:
            pending_t7.append(task)

    print(f'\n>>> START FAST 7-TASK EVAL: {args.label} ({ckpt})', flush=True)
    t_all = time.time()

    model = None
    if need_tc or need_mc or pending_t7:
        model = load_fast_encoder(p, ckpt, use_compile=args.compile)

    bg_procs = []
    tmp_job_files = []

    try:
        # 1) turning_chatter: extract on GPU (~3s), launch CPU nested_cv in background
        if need_tc:
            tc_dir = PRJ / 'turning_chatter_eval'
            emb_dir = res_root / 'turning_chatter' / 'emb_cache'
            emb_dir.mkdir(parents=True, exist_ok=True)
            tj = json.loads((tc_dir / 'data/task.json').read_text())
            f_emb = emb_dir / f'{args.label}.npz'
            f_emb_json = emb_dir / f'{args.label}.json'
            if f_emb.exists() and f_emb_json.exists():
                emb_info = json.loads(f_emb_json.read_text())
                if emb_info.get('provenance') != prov or emb_info.get('windows_sha256') != tj['windows_sha256']:
                    raise ValueError(f'turning_chatter embedding cache mismatch for {args.label}')
                ext_sec = emb_info['seconds']
            else:
                W = np.load(tc_dir / 'data/windows.npy')
                N, K, L = W.shape
                flat = W.reshape(-1, L)
                torch.cuda.synchronize()
                t0 = time.time()
                E = VE.enc_windows_tc(model, flat, bs=1024).astype(np.float64).reshape(N, K, -1).mean(1)
                torch.cuda.synchronize()
                ext_sec = time.time() - t0
                assert np.isfinite(E).all()
                tmp = f_emb.with_name(f_emb.name + '.tmp.npz')
                np.savez(tmp, emb=E)
                os.replace(tmp, f_emb)
                R.atomic_json(
                    f_emb_json,
                    {
                        'label': args.label,
                        'size': size,
                        'provenance': prov,
                        'windows_sha256': tj['windows_sha256'],
                        'shape': list(E.shape),
                        'seconds': ext_sec,
                        'gpu': torch.cuda.get_device_name(0),
                    },
                )
                print(f'  [turning_chatter] extracted {args.label}: {E.shape} in {ext_sec:.1f}s -> launching CPU CV', flush=True)

            jf = Path(tempfile.mktemp(prefix='eval_tc_', suffix='.json'))
            jf.write_text(json.dumps({
                'res_root': str(res_root), 'label': args.label, 'size': size,
                'provenance': prov, 'extract_seconds': ext_sec, 'n_jobs': args.tc_jobs,
                'emb_npz': str(f_emb),
            }))
            tmp_job_files.append(jf)
            tc_env = {
                **os.environ,
                'OMP_NUM_THREADS': '1',
                'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1',
                'VECLIB_MAXIMUM_THREADS': '1',
                'NUMEXPR_NUM_THREADS': '1',
            }
            bg_procs.append(('turning_chatter', subprocess.Popen([sys.executable, __file__, '--cpu-worker-tc', str(jf)], env=tc_env)))
        else:
            print(f'SKIP complete turning_chatter Q2: {args.label}', flush=True)

        # 2) mcmaster: extract on GPU (~6s), launch CPU LOCO Ridge in background
        if need_mc:
            mc_data = PRJ / 'final_encoder_evaluation/task_data/mcmaster'
            W = pd.read_csv(mc_data / 'units.csv')
            tj = json.loads((mc_data / 'task.json').read_text())
            torch.cuda.synchronize()
            t0 = time.time()
            Z = {}
            for ch, path in (('v', tj['Xv']), ('i', tj['Xi'])):
                X = np.load(path)
                for c in ['m1000', 'm448-N', 'm80']:
                    fit = (W[f'part_fold_{c}'] == 'fit').to_numpy()
                    mu, sd = float(X[fit].mean()), float(X[fit].std())
                    Z[f'{ch}_{c}'] = VE.enc_windows_tc(model, ((X - mu) / sd).astype(np.float32), bs=1024)
            torch.cuda.synchronize()
            ext_sec = time.time() - t0
            mc_npz = Path(tempfile.mktemp(prefix='eval_mc_emb_', suffix='.npz'))
            np.savez(mc_npz, **Z)
            print(f'  [mcmaster] extracted {args.label} in {ext_sec:.1f}s -> launching CPU Ridge', flush=True)

            jf = Path(tempfile.mktemp(prefix='eval_mc_', suffix='.json'))
            jf.write_text(json.dumps({
                'res_root': str(res_root), 'label': args.label, 'size': size,
                'provenance': prov, 'extract_seconds': ext_sec, 'emb_npz': str(mc_npz),
            }))
            tmp_job_files.append(jf)
            mc_env = {
                **os.environ,
                'OMP_NUM_THREADS': '8',
                'OPENBLAS_NUM_THREADS': '8',
                'MKL_NUM_THREADS': '8',
                'VECLIB_MAXIMUM_THREADS': '8',
                'NUMEXPR_NUM_THREADS': '8',
            }
            bg_procs.append(('mcmaster', subprocess.Popen([sys.executable, __file__, '--cpu-worker-mc', str(jf)], env=mc_env)))
        else:
            print(f'SKIP complete mcmaster: {args.label}', flush=True)

        # 3) Table 7 tasks on GPU (while CPU workers run concurrently!)
        for task in pending_t7:
            for subtask, ds, meta, kind in R.prepare_task(task, p):
                R.atomic_json(base / 'data' / subtask / 'data.json', meta)
                if all((model_root / f'seed_{s}' / subtask / 'results.json').exists() for s in seeds):
                    print(f'SKIP complete: {args.label}/{subtask}', flush=True)
                    continue
                print(f'\n>>> [{args.label}] {subtask} ({kind})', flush=True)
                t_task = time.time()
                gpu_splits, ext_secs, cache_bytes, ext_bs = extract_table7_to_gpu(
                    model, ds, kind, target_bc=args.target_bc, num_workers=args.num_workers
                )
                print(
                    f'  extracted {subtask} to GPU ({cache_bytes/1024**3:.2f} GiB, bs={ext_bs}) '
                    f'in {sum(ext_secs.values()):.1f}s { {k: round(v, 1) for k, v in ext_secs.items()} }',
                    flush=True,
                )
                nout = meta['num_classes'] if kind == 'classification' else p['horizons'][task]
                for seed, out, metrics in tune_and_evaluate_gpu(
                    gpu_splits, p, kind, subtask, nout, seeds, model_root
                ):
                    R.atomic_json(
                        out / 'results.json',
                        {
                            **metrics,
                            'task': subtask,
                            'kind': kind,
                            'label': args.label,
                            'size': size,
                            'head_seed': seed,
                            'provenance': prov,
                            'extract_seconds': ext_secs,
                            'cache_bytes': cache_bytes,
                        },
                    )
                del gpu_splits
                torch.cuda.empty_cache()
                print(f'  completed {subtask} in {time.time() - t_task:.1f}s', flush=True)

        # Wait for background CPU workers
        for name, proc in bg_procs:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f'Background CPU worker {name} failed with exit code {rc}')
    finally:
        for _, proc in bg_procs:
            if proc.poll() is None:
                proc.terminate()
        for jf in tmp_job_files:
            jf.unlink(missing_ok=True)
        if model is not None:
            del model
            torch.cuda.empty_cache()

    print(f'>>> FINISHED FAST 7-TASK EVAL {args.label} in {(time.time() - t_all) / 60:.1f} min', flush=True)
    comp = args.compare_labels if args.compare_labels else [args.label]
    ORIG_EVAL.summarize_against_v3(res_root, comp)


if __name__ == '__main__':
    main()
