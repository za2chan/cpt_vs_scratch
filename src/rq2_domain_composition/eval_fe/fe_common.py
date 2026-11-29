"""Shared pieces for the final encoder evaluation (config/downstream_protocols.yaml).

Encoder path (identical for every task and every checkpoint; same computation as the validated pilots):
  univariate window [N,1,512] (mask all ones) -> MOMENT RevIN (per window) -> patch embedding -> frozen encoder
  (eval, bf16 autocast) -> last hidden state mean over 64 patches -> d_model vector, rounded to float16
  (= run_eval_tuned.extract(kind='classification'); pilots showed batch size does not change the result, max |diff| 0.0).
Checkpoints are loaded with run_eval_tuned.load_encoder (refuses partial/mismatched loads).
"""
import hashlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

PRJ = Path('/mnt/workspace/jaechan_lee/project')
FE = PRJ / 'final_encoder_evaluation'
DATA = FE / 'task_data'
CACHE = FE / 'embedding_cache'
RES = FE / 'results' / 'final_encoder_evaluation'
L = 512
sys.path.insert(0, str(PRJ / 'cpt_vs_scratch/eval_tuned'))
import run_eval_tuned as R  # noqa: E402

REV = {'small': '411e288267f82cce86296dbe4d6c8bc533cc162f', 'base': '5e44b0ea26376a176360f87831124e018f876d96'}


def file_sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def tensor_sha(model):
    return hashlib.sha256(b''.join(v.detach().float().cpu().numpy().tobytes()
                                   for k, v in sorted(model.state_dict().items()) if not k.startswith('head.'))).hexdigest()


def arr_sha(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(a); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def encoder_registry():
    """encoder_key -> dict. Final encoders from config/encoder_manifest_resolved_candidate.csv (one row per checkpoint);
    PILOT_BASE_PUBLIC = public MOMENT-1-base used by all pilots (reproduction check only, not an encoder variant)."""
    m = pd.read_csv(FE / 'config' / 'encoder_manifest_resolved_candidate.csv')
    ext = FE / 'config' / 'encoder_manifest_scr_ext.csv'   # 2026-11-14: Scratch N=32k/64k extension (scripts/03_add_scr_ext.py)
    if ext.exists():
        m = pd.concat([m, pd.read_csv(ext)], ignore_index=True)
    probe = FE / 'config' / 'encoder_manifest_lr_probe.csv'   # 2026-11-17: RMB LR probe 3e-4/1e-4 (scripts/04_add_lr_probe.py)
    if probe.exists():
        m = pd.concat([m, pd.read_csv(probe)], ignore_index=True)
    q2 = FE / 'config' / 'encoder_manifest_q2_gapfill.csv'   # 2026-11-21: Q2 gap-fill M/B/MB seed0 CPT 32k/64k + seeds 1/2 (scripts/05_add_q2_gapfill.py)
    if q2.exists():
        m = pd.concat([m, pd.read_csv(q2)], ignore_index=True)
    reg = {}
    for r in m.itertuples():
        key = f'{r.encoder_family}@N{int(r.training_steps):06d}'
        assert key not in reg, key
        reg[key] = dict(encoder_key=key, encoder_family=r.encoder_family, size='small', checkpoint=r.checkpoint_path,
                        checkpoint_sha256=r.checkpoint_sha256, tensor_sha256=r.tensor_sha256, training_steps=int(r.training_steps),
                        seed=r.seed, status=r.verification_status, d_model=512)
    reg['PILOT_BASE_PUBLIC'] = dict(encoder_key='PILOT_BASE_PUBLIC', encoder_family='PILOT_BASE_PUBLIC', size='base', checkpoint='vanilla',
                                    checkpoint_sha256='vanilla:AutonLab/MOMENT-1-base@' + REV['base'], tensor_sha256=None,
                                    training_steps=None, seed=None, status='VERIFIED', d_model=768)
    return reg


def load_verified(enc):
    """Load + verify (file hash, tensor hash, d_model, frozen). Fails fast on any mismatch."""
    if enc['status'] != 'VERIFIED':
        raise RuntimeError(f"{enc['encoder_key']}: status {enc['status']}")
    if enc['checkpoint'] != 'vanilla':
        got = file_sha(enc['checkpoint'])
        if got != enc['checkpoint_sha256']:
            raise RuntimeError(f"{enc['encoder_key']}: checkpoint sha256 mismatch {got}")
    model = R.load_encoder({'size': enc['size'], 'hf_revision': REV[enc['size']]}, enc['checkpoint'])
    th = tensor_sha(model)
    if enc['tensor_sha256'] and th != enc['tensor_sha256']:
        raise RuntimeError(f"{enc['encoder_key']}: loaded tensor sha mismatch")
    d = model.encoder.config.d_model if hasattr(model.encoder, 'config') else None
    if d is not None and d != enc['d_model']:
        raise RuntimeError(f"{enc['encoder_key']}: d_model {d} != {enc['d_model']}")
    ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert ntr == 0 and not model.training
    return model, th


@torch.inference_mode()
def enc_windows(model, W, bs=4096):
    """W: float32 [N,512] -> float16 [N,d]."""
    out = []
    for i in range(0, len(W), bs):
        x = torch.from_numpy(np.ascontiguousarray(W[i:i + bs], dtype=np.float32)).cuda()[:, None, :]
        mask = torch.ones(len(x), L, dtype=torch.long, device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            e, _, _ = R._run_frozen_encoder(model, x, mask, task='classification')
        f = e.float().mean(dim=2).permute(0, 2, 1).flatten(1).cpu().numpy().astype('float16')
        if not np.isfinite(f).all():
            raise ValueError('non-finite embedding')
        out.append(f)
    return np.concatenate(out)


def atomic_save(path, **arrays):
    path = Path(path); tmp = path.with_name(path.name + '.tmp.npz')
    np.savez(tmp, **arrays); os.replace(tmp, path)


def atomic_json(path, obj):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=str)); os.replace(tmp, path)


def tool_macro(y, p, g, fn=lambda e: np.abs(e).mean()):
    return float(np.mean([fn(p[g == t] - y[g == t]) for t in np.unique(g)]))
