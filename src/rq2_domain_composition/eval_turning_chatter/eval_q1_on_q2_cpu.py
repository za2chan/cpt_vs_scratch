"""CPU-only evaluation of already-extracted Q1 Turning Chatter embeddings (69 checkpoints) on the Q2 protocol.
Can be run on any server with access to /mnt/workspace/jaechan_lee.
Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /mnt/workspace/jaechan_lee/project/cu128_env/bin/python -u \
  /mnt/workspace/jaechan_lee/project/turning_chatter_eval/scripts/eval_q1_on_q2_cpu.py [N_JOBS] [PRIORITY_ONLY]
  - N_JOBS: number of parallel workers (default: 32)
  - PRIORITY_ONLY: if 'seed0' is passed as 2nd arg, evaluates only seed 0 checkpoints first (28 checkpoints), then the rest.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

N_JOBS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 32
MODE = sys.argv[2] if len(sys.argv) > 2 else 'all'

TC = Path('/mnt/workspace/jaechan_lee/project/turning_chatter_eval')
OUT_DIR = TC / 'results/q1_on_q2_protocol'
EMB_DIR = OUT_DIR / 'emb_cache'
OOF_DIR = OUT_DIR / 'oof'
OOF_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, '/mnt/workspace/jaechan_lee/project/downstream_pilots')
from common_eval import nested_cv  # noqa

U = pd.read_csv(TC / 'data/units.csv'); y = U.y.to_numpy(); g = U.exp.to_numpy()
files = U.file.unique(); fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
fy = U.groupby('file').y.first().reindex(files).to_numpy()
cnt = np.bincount(fidx)

def f1_counts(y_true, y_pred, w):
    out = []
    for k in range(3):
        tp = (w * ((y_true == k) & (y_pred == k))).sum()
        fp = (w * ((y_true != k) & (y_pred == k))).sum()
        fn = (w * ((y_true == k) & (y_pred != k))).sum()
        out.append(2 * tp / max(2 * tp + fp + fn, 1e-12) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(out))

w_chunk_fw = 1.0 / cnt[fidx]
w_chunk = np.ones(len(U))
w_file = np.ones(len(files))

all_embs = sorted(EMB_DIR.glob('*.npz'))
# Order: seed 0 lr1e-3 (A1 then A2, 2k..16k..128k) FIRST so that main Q1-vs-Q2 comparison is ready in the first ~10 mins!
def sort_key(p):
    k = p.stem  # e.g. A1_s0_lr1e-3@N016000
    run_name, step_s = k.split('@N')
    step = int(step_s)
    parts = run_name.split('_')
    arm, seed, lr = parts[0], int(parts[1][1:]), parts[2]
    # Priority 0: seed 0, lr1e-3, steps <= 64000
    # Priority 1: seed 1 & 2, lr1e-3, steps <= 64000
    # Priority 2: extended steps (76700, 96000, 128000) and lr1e-4
    prio = 0 if (seed == 0 and lr == 'lr1e-3' and 0 < step <= 64000) else (
           1 if (lr == 'lr1e-3' and 0 < step <= 64000) else 2)
    return (prio, seed, lr, arm, step)

all_embs = sorted(all_embs, key=sort_key)
if MODE == 'seed0_1e3':
    all_embs = [p for p in all_embs if '_s0_lr1e-3@' in p.name]
elif MODE == 'lr1e3':
    all_embs = [p for p in all_embs if '_lr1e-3@' in p.name]

print(f'Evaluating {len(all_embs)} checkpoints with n_jobs={N_JOBS} (OMP_NUM_THREADS=1)...', flush=True)

def summarize_available():
    rows = []
    for f_oof in sorted(OOF_DIR.glob('emb__*.npz')):
        key = f_oof.stem.split('__', 1)[1]
        run_name, step_s = key.split('@N')
        step = int(step_s)
        P = np.load(f_oof)['prob']
        P_file = np.stack([np.add.at(z := np.zeros((len(files), 3)), fidx, p) or z / cnt[:, None] for p in P])
        reps_fw = np.array([f1_counts(y, p.argmax(1), w_chunk_fw) for p in P])
        reps_ch = np.array([f1_counts(y, p.argmax(1), w_chunk) for p in P])
        reps_fl = np.array([f1_counts(fy, pf.argmax(1), w_file) for pf in P_file])
        parts = run_name.split('_')
        arm, seed_str, lr_str = parts[0], parts[1], parts[2]
        rows.append(dict(
            key=key, run_name=run_name, arm=arm, seed=int(seed_str[1:]), lr=lr_str[2:], N=step,
            chunk_fw_mean=reps_fw.mean(), chunk_fw_sd=reps_fw.std(ddof=1),
            chunk_mean=reps_ch.mean(), chunk_sd=reps_ch.std(ddof=1),
            file_mean=reps_fl.mean(), file_sd=reps_fl.std(ddof=1),
            reps_fw=reps_fw.round(4).tolist()
        ))
    if not rows:
        return
    df = pd.DataFrame(rows).sort_values(['lr', 'arm', 'N', 'seed'])
    df.to_csv(OUT_DIR / 'q1_per_seed_summary.csv', index=False)
    agg = df.groupby(['arm', 'lr', 'N']).agg(
        n_seeds=('seed', 'count'),
        chunk_fw_mean=('chunk_fw_mean', 'mean'),
        chunk_fw_tseed_sd=('chunk_fw_mean', lambda x: x.std(ddof=1) if len(x) > 1 else np.nan),
        chunk_mean=('chunk_mean', 'mean'),
        file_mean=('file_mean', 'mean'),
    ).reset_index()
    agg.to_csv(OUT_DIR / 'q1_grouped_summary.csv', index=False)
    s0 = df[df.seed == 0].copy()
    s0.to_csv(OUT_DIR / 'q1_seed0_summary.csv', index=False)

for idx, f_emb in enumerate(all_embs):
    key = f_emb.stem
    f_oof = OOF_DIR / f'emb__{key}.npz'
    if f_oof.exists():
        print(f'[{idx+1}/{len(all_embs)}] {key} (cached)', flush=True)
        continue
    t0 = time.time()
    E = np.load(f_emb)['emb']
    feats = {'emb': E}
    probs = []
    for r in range(10):
        fo = U[f'fold_r{r}'].to_numpy(); outer = dict(zip(g, fo))
        _, prob, _, _ = nested_cv(feats, y, g, outer, k_inner=4, inner_seed=42, n_jobs=N_JOBS)
        probs.append(prob['emb'])
    tmp = f_oof.with_name(f_oof.name + f'.{os.getpid()}.tmp.npz')
    np.savez(tmp, prob=np.stack(probs))
    os.replace(tmp, f_oof)
    summarize_available()
    # Print instant metric for this checkpoint
    P = np.load(f_oof)['prob']
    fw = np.mean([f1_counts(y, p.argmax(1), w_chunk_fw) for p in P])
    fl = np.mean([f1_counts(fy, (np.add.at(z := np.zeros((len(files), 3)), fidx, p) or z / cnt[:, None]).argmax(1), w_file) for p in P])
    print(f'[{idx+1}/{len(all_embs)}] {key}: chunk_fw={fw:.4f}, file={fl:.4f} ({time.time()-t0:.1f}s)', flush=True)

summarize_available()
print('\n=== DONE ===', flush=True)
if (OUT_DIR / 'q1_grouped_summary.csv').exists():
    print(pd.read_csv(OUT_DIR / 'q1_grouped_summary.csv').round(4).to_string(index=False))
