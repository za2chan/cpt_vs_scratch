#!/usr/bin/env python3
"""Frozen-encoder downstream evaluation with the Table 7 decoder protocol (MOMENT-small).

Same data, splits and frozen features as ../eval/run_eval.py. The decoder and its tuning follow
Table 7 ("decoder training settings and hyperparameter search space, shared by both encoders"):
  * decoder: dropout 0.1 then one linear layer on the frozen embeddings
    (classification: patch-mean-pooled, channel-concatenated; forecasting: flattened patch
    embeddings per channel, then RevIN de-normalization);
  * AdamW, weight decay 0.01, gradient-norm clipping 0.5;
  * LR grid {1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1};
  * forecasting: one-cycle schedule peaking at 30% of steps, 20 epochs, patience 3,
    batch {128, 256}, validation MSE; classification: constant LR, 10 epochs, patience 3,
    batch {64, 128}, validation macro-F1.
For every encoder and subtask, (LR, batch) is chosen with head seed `tune_seed` by the best
validation score over epochs (the best epoch is restored); the selected configuration is then
trained for every head seed and only it is scored on test.
"""
import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vendor'))
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from mfm.config import MFMConfig
from mfm.data.dataset import TEPClassificationDataset
from mfm.data.dataloader import _stratified_val_split
from mfm.data.preprocessing import load_target_data, load_tep_data, load_sk_chemical_data
from mfm.data.downstream_cls import load_downstream_cls
from mfm.data.downstream_fc import load_downstream_fc
from mfm.models.moment.embedding_cache import _run_frozen_encoder
from mfm.runner import set_seed

TASKS = ['samyang', 'appliances_energy', 'tetouan_power', 'coal_fired_boiler',
         'tep', 'sk_chemical', 'turning_chatter', 'hydraulic_system']
SPLITS = ('train', 'val', 'test')
ENCODER_PREFIXES = ('encoder.', 'patch_embedding.')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_sha():
    files = sorted(ROOT.glob('*.py')) + sorted((ROOT / 'vendor/mfm').rglob('*.py'))
    return digest([(str(p.relative_to(ROOT)), file_sha(p)) for p in files])


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def dir_bytes(path):
    return sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a+') as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                print(f'Waiting for shared lock: {path}', flush=True)
                time.sleep(15)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# ── Data (unchanged from label_efficiency_v1) ────────────────────────────────

class ForecastDataset(Dataset):
    def __init__(self, values, starts, horizon):
        self.values, self.starts, self.horizon = values, starts, horizon
    def __len__(self):
        return len(self.starts)
    def __getitem__(self, i):
        t = self.starts[i]
        return (torch.from_numpy(self.values[t-512:t][None].copy()),
                torch.from_numpy(self.values[t:t+self.horizon][None].copy()),
                torch.ones(512, dtype=torch.long))


def fc_datasets(df, target, interval, horizon):
    df = df.sort_values('TimeStamp').reset_index(drop=True)
    ts = pd.to_datetime(df.TimeStamp)
    if ts.duplicated().any():
        raise ValueError('duplicate timestamps in forecasting data')
    values = pd.to_numeric(df[target], errors='coerce').to_numpy(dtype=np.float32)
    n = len(values)
    bad = ~np.isfinite(values)
    if 'outlier' in df:
        bad |= df.outlier.fillna(1).to_numpy() != 0
    gaps = np.r_[False, np.abs(np.diff(ts.astype('int64').to_numpy()) / 1e9 - interval * 60) > 1]
    bp = np.r_[0, np.cumsum(bad)]
    gp = np.r_[0, np.cumsum(gaps)]
    candidates = np.arange(512, n-horizon+1)
    good = (bp[candidates+horizon]-bp[candidates-512]) == 0
    good &= (gp[candidates+horizon]-gp[candidates-512+1]) == 0
    candidates = candidates[good]
    if len(candidates) < 10:
        raise ValueError('too few valid forecasting windows')
    # Split valid origins chronologically, then purge overlapping target ranges.
    b1, b2 = int(candidates[int(len(candidates)*.8)]), int(candidates[int(len(candidates)*.9)])
    mean, std = float(np.mean(values[:b1][~bad[:b1]])), float(np.std(values[:b1][~bad[:b1]]))
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError('invalid training normalization statistics')
    scaled = (values - mean) / std
    datasets, meta = {}, {}
    for name, lo, hi in [('train', 0, b1), ('val', b1, b2), ('test', b2, n)]:
        starts = candidates[(candidates >= lo) & (candidates+horizon <= hi)]
        if not len(starts):
            raise ValueError(f'{name} has no valid windows')
        datasets[name] = ForecastDataset(scaled, starts, horizon)
        meta[name] = {'n_windows': len(starts), 'target_start_min': int(starts.min()),
                      'target_end_max_exclusive': int(starts.max()+horizon),
                      'starts_sha256': hashlib.sha256(starts.tobytes()).hexdigest()}
    source_hash = hashlib.sha256(values.tobytes() + ts.astype('int64').to_numpy().tobytes() + bad.tobytes()).hexdigest()
    return datasets, {'source_sha256': source_hash, 'splits': meta, 'scaler_mean': mean, 'scaler_std': std}


def cls_datasets(task, p):
    base = Path(p['data_root'])
    MFMConfig()
    if task == 'tep':
        raw = load_tep_data(ROOT / 'data', include_fault_ids=[0,1,2,4,5,6,7,8,10,11,12,13,14,16,17,18,19,20])
        seq, stride = 500, 50
    elif task == 'sk_chemical':
        raw = load_sk_chemical_data(ROOT / 'data')
        seq, stride = p['classification_seq_lens']['sk_chemical'], 1
    else:
        raw = load_downstream_cls(task, str(base/'awesome_industrial_dataset'),
                                  seed=p['split_seed'], **({'exclude_prefixes':['u']} if task == 'turning_chatter' else {}))
        seq, stride = 512, (64 if task == 'turning_chatter' else 128)
    if 'val' not in raw:
        raw['train'], raw['val'] = _stratified_val_split(raw['train'], .1, p['split_seed'])
    datasets, scaler, h = {}, None, hashlib.sha256()
    for split in SPLITS:
        ds = TEPClassificationDataset(raw[split], seq, stride, scale=True, scaler=scaler)
        if split == 'train':
            scaler = ds.scaler
        if not len(ds):
            raise ValueError(f'{task}/{split} empty')
        datasets[split] = ds
        for r in raw[split]:
            a = np.ascontiguousarray(r['features'])
            h.update(split.encode()); h.update(str((a.shape, int(r['label']))).encode()); h.update(a.tobytes())
    expected = set(range(raw['num_classes']))
    for split, ds in datasets.items():
        if set(ds._labels) != expected:
            missing = sorted(expected-set(ds._labels))
            if split == 'train':
                raise ValueError(f'{task}/train: missing classes {missing}')
            print(f'WARNING {task}/{split}: no windows for classes {missing}; retain full output label set', flush=True)
    return datasets, {'source_sha256':h.hexdigest(), 'num_classes':raw['num_classes'],
                      'splits':{s:{'n_windows':len(ds), 'n_groups':len(set(g for g,_ in ds._index)), 'class_window_counts':{str(c):ds._labels.count(c) for c in sorted(expected)}} for s,ds in datasets.items()}}


def prepare_task(task, p):
    set_seed(p['split_seed'])
    if task not in p['horizons']:
        ds, meta = cls_datasets(task, p)
        return [(task, ds, meta, 'classification')]
    if task == 'samyang':
        target = 'SATURATOR_ML_SUPPLY_F_PV.Value'
        df, _ = load_target_data(Path(p['data_root'])/'downstream_task/forecasting/SAMYANG/data',
                                 'SAMYANG_dataset_full', target, cutoff_date=None)
        targets, interval = [target], 15
    else:
        df, targets, interval = load_downstream_fc(task, str(Path(p['data_root'])/'awesome_industrial_dataset'), keep_ratio=1.)
        targets = targets if isinstance(targets, list) else [targets]
    out = []
    for i, target in enumerate(targets):
        ds, meta = fc_datasets(df, target, interval, p['horizons'][task])
        meta['target'] = target
        out.append((task if len(targets)==1 else f'{task}_zone{i+1}', ds, meta, 'forecasting'))
    return out


# ── Model ───────────────────────────────────────────────────────────────────

def check_encoder_state(current_keys, current_shapes, state):
    """Return the encoder/patch-embedding subset of `state`, refusing partial or mismatched loads.

    After loading, no parameter or buffer outside the head may keep its public-MOMENT value.
    """
    wanted = {k: v for k, v in state.items() if not k.startswith('head.')}
    non_head = {k for k in current_keys if not k.startswith('head.')}
    stray = sorted(k for k in non_head if not k.startswith(ENCODER_PREFIXES))
    if stray:
        raise ValueError(f'Model has non-head keys outside encoder/patch_embedding: {stray[:10]}')
    missing = sorted(non_head - set(wanted))
    if missing:
        raise ValueError(f'Incomplete checkpoint load: missing {missing[:10]}')
    unexpected = sorted(set(wanted) - non_head)
    if unexpected:
        raise ValueError(f'Unexpected checkpoint keys: {unexpected[:10]}')
    bad_shape = sorted(k for k, v in wanted.items() if tuple(v.shape) != tuple(current_shapes[k]))
    if bad_shape:
        raise ValueError(f'Shape mismatch: {bad_shape[:10]}')
    return wanted


def load_encoder(p, checkpoint):
    from momentfm import MOMENTPipeline
    from huggingface_hub import snapshot_download
    model_id = f"AutonLab/MOMENT-1-{p['size']}"
    snapshot = snapshot_download(model_id, revision=p['hf_revision'], local_files_only=True)
    set_seed(0)
    model = MOMENTPipeline.from_pretrained(snapshot, model_kwargs={'task_name':'reconstruction',
              'freeze_encoder':True, 'freeze_embedder':True, 'freeze_head':True})
    model.init()
    if checkpoint != 'vanilla':
        ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
        state = ck['model_state_dict'] if isinstance(ck, dict) and 'model_state_dict' in ck else ck
        current = model.state_dict()
        wanted = check_encoder_state(set(current), {k: v.shape for k, v in current.items()}, state)
        model.load_state_dict(wanted, strict=False)
    model.eval().requires_grad_(False)
    model.to('cuda')
    if hasattr(model.encoder, 'gradient_checkpointing_disable'):
        model.encoder.gradient_checkpointing_disable()
    return model


def model_provenance(p, checkpoint):
    out = {'hf_model': f"AutonLab/MOMENT-1-{p['size']}", 'hf_revision': p['hf_revision'], 'checkpoint': checkpoint}
    if checkpoint != 'vanilla':
        path = Path(checkpoint).resolve()
        out.update({'checkpoint': str(path), 'checkpoint_sha256': file_sha(path)})
    return out


# ── Features ────────────────────────────────────────────────────────────────

def extract(model, ds, kind, path, batch_size):
    arrays = {}
    offset = 0
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    with torch.inference_mode():
        for batch in loader:
            x, y, mask = batch
            x, mask = x.cuda().float(), mask.cuda().long()
            # TEP's 500 samples are left-padded; SK's 16 samples stay 16.
            if x.shape[-1] % 8:
                pad = 512-x.shape[-1]
                x = torch.nn.functional.pad(x, (pad, 0)); mask = torch.nn.functional.pad(mask, (pad, 0))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                enc, mean, std = _run_frozen_encoder(model, x, mask, task=kind)
            if kind == 'classification':
                # Equivalent to upstream MLPClassificationHead mean-pooling, then concat C.
                feat = enc.float().mean(dim=2).permute(0, 2, 1).flatten(1)
                values = {'x':feat.cpu().numpy().astype('float16'), 'y':y.numpy().astype('int64')}
            else:
                feat = enc.float().flatten(2)  # [N,C,patch*d_model]
                values = {'x':feat.cpu().numpy().astype('float16'), 'y':y.numpy().astype('float32'),
                          'mean':mean.float().cpu().numpy(), 'std':std.float().cpu().numpy()}
            for key, val in values.items():
                if not np.isfinite(val).all():
                    raise ValueError(f'Non-finite cache value in {key}')
                if key not in arrays:
                    arrays[key] = np.lib.format.open_memmap(path/f'{key}.npy', mode='w+', dtype=val.dtype, shape=(len(ds), *val.shape[1:]))
                arrays[key][offset:offset+len(y)] = val
            offset += len(y)
            if offset == len(ds) or offset % (batch_size*100) == 0:
                print(f'  extract {path.name}: {offset}/{len(ds)}', flush=True)
    assert offset == len(ds)
    for arr in arrays.values():
        arr.flush()


def ensure_cache(task, ds, meta, kind, p, label, provenance, cache_root):
    cache = cache_root/label/task
    with lock(cache.with_suffix('.lock')):
        complete = cache/'complete.json'
        if complete.exists():
            info = json.loads(complete.read_text())
            if info['data'] != meta:
                raise ValueError(f'{cache}: data changed; refuse cache reuse')
            if info['provenance'] != provenance:
                raise ValueError(f'{cache}: checkpoint changed; refuse cache reuse')
            return cache, info
        model = load_encoder(p, provenance['checkpoint'])
        temp = cache.with_name(cache.name+'.building')
        if temp.exists():
            shutil.rmtree(temp)  # under exclusive lock; interrupted incomplete cache only
        temp.mkdir(parents=True)
        seconds = {}
        for split in SPLITS:
            (temp/split).mkdir()
            torch.cuda.synchronize(); start = time.time()
            extract(model, ds[split], kind, temp/split, p['extraction_batch_size'])
            torch.cuda.synchronize(); seconds[split] = time.time()-start
        info = {'data':meta, 'provenance':provenance, 'kind':kind,
                'extract_seconds':seconds, 'cache_bytes':dir_bytes(temp), 'gpu':torch.cuda.get_device_name(0)}
        atomic_json(temp/'complete.json', info)
        os.replace(temp, cache)
        del model
        torch.cuda.empty_cache()
        return cache, info


class CacheDataset(Dataset):
    def __init__(self, path):
        self.a = {f.stem:np.load(f, mmap_mode='r') for f in path.glob('*.npy')}
    def __len__(self): return len(self.a['y'])
    def __getitem__(self, i): return {k:torch.from_numpy(np.array(v[i], copy=True)) for k, v in self.a.items()}


# ── Head ────────────────────────────────────────────────────────────────────

def build_head(p, in_dim, nout, seed):
    set_seed(seed)
    head = nn.Sequential(nn.Dropout(p['head']['dropout']), nn.Linear(in_dim, nout)).cuda()
    sha = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in head.state_dict().values())).hexdigest()
    return head, sha


def forward(head, batch, kind):
    batch = {k: v.cuda() for k, v in batch.items()}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        pred = head(batch['x'].float())
    pred = pred.float()
    if kind == 'forecasting':
        pred = pred*batch['std'] + batch['mean']
    loss = (nn.functional.cross_entropy(pred, batch['y'].long()) if kind == 'classification'
            else nn.functional.mse_loss(pred, batch['y'].float()))
    return pred, batch['y'], loss


@torch.no_grad()
def evaluate(head, loader, kind, nout, smoke=False):
    from sklearn.metrics import accuracy_score, f1_score
    head.eval(); preds, truths = [], []
    for b in loader:
        pred, y, _ = forward(head, b, kind)
        preds.append((pred.argmax(-1) if kind == 'classification' else pred).cpu().numpy()); truths.append(y.cpu().numpy())
        if smoke: break
    pred, y = np.concatenate(preds), np.concatenate(truths)
    if kind == 'classification':
        m = {'accuracy': float(accuracy_score(y, pred)),
             'macro_f1': float(f1_score(y, pred, labels=list(range(nout)), average='macro', zero_division=0)),
             'weighted_f1': float(f1_score(y, pred, labels=list(range(nout)), average='weighted', zero_division=0))}
        score = m['macro_f1']
    else:
        err = pred.astype('float64') - y
        m = {'mse': float(np.mean(err**2)), 'mae': float(np.mean(np.abs(err)))}
        m['rmse'] = m['mse']**.5
        score = -m['mse']
    return m, score, pred, y


def fit_head(datasets, p, kind, nout, seed, lr, batch_size, smoke=False):
    """One decoder run: the kind's schedule and epochs, early stopping on the validation primary
    metric with the kind's patience, best-validation epoch restored."""
    t = p['tuning']; k = t[kind]
    head, init_sha = build_head(p, datasets['train'].a['x'].shape[-1], nout, seed)
    n_train = len(datasets['train'])
    train_loader = DataLoader(datasets['train'], batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)
    val_loader = DataLoader(datasets['val'], batch_size=256, shuffle=False, drop_last=False, num_workers=0)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=p['weight_decay'])
    epochs = 1 if smoke else k['epochs']
    sched = None
    if k['schedule'] == 'onecycle':
        steps = epochs * (1 if smoke else len(train_loader))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=k['pct_start'])
    elif k['schedule'] != 'constant':
        raise ValueError(k['schedule'])
    best, best_state, best_epoch, bad, history = -np.inf, None, 0, 0, []
    start = time.time()
    for epoch in range(epochs):
        head.train(); total = 0.; count = 0
        for b in train_loader:
            opt.zero_grad(set_to_none=True)
            _, y, loss = forward(head, b, kind)
            if not torch.isfinite(loss):
                raise FloatingPointError('non-finite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), t['grad_clip']); opt.step()
            if sched is not None:
                sched.step()
            total += loss.item()*len(y); count += len(y)
            if smoke: break
        if not smoke and count != n_train:
            raise AssertionError(f'epoch {epoch+1} used {count} of {n_train} train windows')
        vm, score, _, _ = evaluate(head, val_loader, kind, nout, smoke)
        history.append({'epoch': epoch+1, 'train_loss': total/count, 'lr_end': opt.param_groups[0]['lr'],
                        **{f'val_{m}': v for m, v in vm.items()}})
        if score > best:
            best, best_epoch, bad = score, epoch+1, 0
            best_state = {n: v.detach().cpu().clone() for n, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= k['patience']:
                break
    head.load_state_dict(best_state)
    info = {'lr': lr, 'batch_size': batch_size, 'seed': seed, 'best_epoch': best_epoch, 'epochs_run': len(history),
            'hit_max_epochs': best_epoch == epochs, 'val_score': float(best),
            'initial_head_sha256': init_sha, 'seconds': time.time()-start}
    return head, info, history


def run_trial(datasets, p, kind, nout, seed, lr, bs, smoke):
    """A diverging large-LR trial counts as failed instead of aborting the whole grid."""
    try:
        return fit_head(datasets, p, kind, nout, seed, lr, bs, smoke)
    except FloatingPointError as e:
        return None, {'lr': lr, 'batch_size': bs, 'seed': seed, 'val_score': float('-inf'), 'failed': str(e)}, []


def tune_and_evaluate(cache, p, kind, subtask, seeds, model_root, smoke=False):
    t = p['tuning']
    datasets = {s: CacheDataset(cache/s) for s in SPLITS}
    nout = (json.loads((cache/'complete.json').read_text())['data']['num_classes'] if kind == 'classification'
            else datasets['train'].a['y'].shape[-1])
    grid = [(lr, bs) for lr in t['lrs'] for bs in t[kind]['batch_sizes']]
    test_loader = DataLoader(datasets['test'], batch_size=256, shuffle=False, drop_last=False, num_workers=0)
    tune_path = model_root/'tuning'/subtask/'tuning.json'
    kept = None
    if tune_path.exists():
        tuning = json.loads(tune_path.read_text())
    else:
        trials, best = [], None
        for lr, bs in grid:
            head, info, hist = run_trial(datasets, p, kind, nout, t['tune_seed'], lr, bs, smoke)
            trials.append({**info, 'history': hist})
            print(f'  tune {subtask} lr={lr:g} bs={bs}: ' + (f'best val {info["val_score"]:.6f} at epoch {info["best_epoch"]}/{info["epochs_run"]}'
                  if head is not None else f'FAILED ({info["failed"]})'), flush=True)
            if head is not None and (best is None or info['val_score'] > best[1]['val_score']):   # ties keep the earlier = smaller LR/batch
                best = (head, info, hist)
        if best is None:
            raise RuntimeError(f'{subtask}: every tuning trial failed')
        lrs, bss = t['lrs'], t[kind]['batch_sizes']
        sel = best[1]
        tuning = {'subtask': subtask, 'kind': kind, 'grid': grid, 'selected_lr': sel['lr'], 'selected_batch_size': sel['batch_size'],
                  'selected_lr_at_grid_edge': sel['lr'] in (min(lrs), max(lrs)), 'trials': trials}
        atomic_json(tune_path, tuning)
        kept = best
    lr, bs = tuning['selected_lr'], tuning['selected_batch_size']
    for seed in seeds:
        out = model_root/f'seed_{seed}'/subtask
        if (out/'results.json').exists():
            print(f'SKIP complete: {out}', flush=True); continue
        if kept is not None and seed == t['tune_seed']:
            head, info, hist = kept
        else:
            head, info, hist = fit_head(datasets, p, kind, nout, seed, lr, bs, smoke)
        tm, _, pred, y = evaluate(head, test_loader, kind, nout, smoke)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out/'predictions.npy', pred); np.save(out/'ground_truth.npy', y)
        torch.save(head.state_dict(), out/'head.pth')
        atomic_json(out/'history.json', hist)
        yield seed, out, {**tm, **{f'head_{k}': v for k, v in info.items()}, 'selected_lr': lr, 'selected_batch_size': bs,
                          'selected_lr_at_grid_edge': tuning['selected_lr_at_grid_edge'],
                          'n_train_windows': len(datasets['train']), 'n_val_windows': len(datasets['val']),
                          'n_test_windows': len(datasets['test']),
                          'test_classes_present': np.unique(y).tolist() if kind == 'classification' else None}


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--label', required=True, help='model label, e.g. A0, v3_small, A1_lr1e-3_s0_N4000')
    a.add_argument('--checkpoint', required=True, help="'vanilla' (public MOMENT-1-small) or a .pth path")
    a.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    a.add_argument('--smoke', action='store_true', help='separate namespace; tiny splits, one update per head')
    a.add_argument('--data-check', action='store_true', help='build splits and print metadata only')
    args = a.parse_args()
    p = json.loads((ROOT/'protocol.json').read_text())
    seeds = p['head_seeds']
    if p['label_fraction'] != 1.0:
        raise ValueError('this study uses 100% of downstream train labels')
    if not args.data_check and not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    if args.checkpoint != 'vanilla' and not Path(args.checkpoint).is_file():
        raise FileNotFoundError(args.checkpoint)
    env = {name: importlib.metadata.version(name) for name in ['torch', 'momentfm', 'transformers', 'numpy', 'pandas', 'scikit-learn']}
    identity = {'protocol': p, 'code_sha256': code_sha(), 'packages': env, 'smoke': args.smoke}
    namespace = digest(identity)[:16]
    base = ROOT/('smoke_results' if args.smoke else 'results')/namespace
    cache_root = ROOT/('smoke_cache' if args.smoke else 'cache')/namespace
    provenance = model_provenance(p, args.checkpoint)
    model_root = base/args.label
    with lock(model_root/'model.lock'):
        registry = model_root/'model.json'
        if registry.exists():
            known = json.loads(registry.read_text())['provenance']
            if known != provenance:
                raise ValueError(f'label {args.label} already used for {known}; refuse different checkpoint')
        atomic_json(registry, {'label': args.label, 'provenance': provenance, 'identity': identity,
                               'hostname': socket.gethostname(),
                               'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
        for task in args.tasks:
            for subtask, ds, meta, kind in prepare_task(task, p):
                atomic_json(base/'data'/subtask/'data.json', meta)
                if args.data_check:
                    print(subtask, json.dumps(meta), flush=True); continue
                if all((model_root/f'seed_{s}'/subtask/'results.json').exists() for s in seeds):
                    print(f'SKIP complete: {model_root}/{subtask}', flush=True); continue
                if args.smoke:
                    for s in SPLITS:
                        n = min(32, len(ds[s])); ds[s] = Subset(ds[s], np.linspace(0, len(ds[s])-1, n, dtype=int).tolist())
                    meta = {**meta, 'smoke_indices': {s: ds[s].indices for s in SPLITS}}
                cache, info = ensure_cache(subtask, ds, meta, kind, p, args.label, provenance, cache_root)
                for seed, out, metrics in tune_and_evaluate(cache, p, kind, subtask, seeds, model_root, args.smoke):
                    atomic_json(out/'results.json', {**metrics, 'task': subtask, 'kind': kind, 'label': args.label,
                                'head_seed': seed, 'namespace': namespace, 'provenance': provenance,
                                'extract_seconds': info['extract_seconds'], 'cache_bytes': info['cache_bytes']})
    print(f'COMPLETE {model_root}', flush=True)


if __name__ == '__main__':
    main()
