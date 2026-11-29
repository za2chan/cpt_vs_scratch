#!/usr/bin/env bash
# Extend Seed 1 or Seed 2 (A1 1e-3 and A2 1e-3) from the saved 57,600 stable state to 115,200 (= 0.9 x 128k),
# run cosine decay to N=128,000, and evaluate on all 7 pure manufacturing tasks:
#   - eval_tuned     (Table 7 grid)     : tep sk_chemical hydraulic_system samyang coal_fired_boiler
#   - eval_tuned_ext (extended LR grid) : turning_chatter
#   - McMaster Battery SOC              : LOCO 3-fold AVIcat Ridge
# Also evaluates Seed 0's missing 128k tasks (samyang, turning_chatter) if not yet evaluated.
#
# Usage:
#   Server 1 (Seed 1):
#     cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train
#     nohup bash extend_s12_128k.sh 1 > logs/extend_s1_128k_$(hostname | cut -d- -f1).log 2>&1 < /dev/null &
#
#   Server 2 (Seed 2):
#     cd /mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train
#     nohup bash extend_s12_128k.sh 2 > logs/extend_s2_128k_$(hostname | cut -d- -f1).log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")"
SEED=${1:?Usage: bash extend_s12_128k.sh <SEED: 1 or 2>}
if [[ "$SEED" != "1" && "$SEED" != "2" ]]; then
  echo "ERROR: SEED must be 1 or 2 (got $SEED)"; exit 2
fi

export CUDA_VISIBLE_DEVICES=${GPU:-0}
export HF_HOME=${HF_HOME:-/mnt/workspace/jaechan_lee/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0

# Auto-select Python environment whose torch can initialize CUDA on this server's driver
PY_NOMAX=/mnt/workspace/jaechan_lee/project/nomax_env/bin/python
PY_CU128=/mnt/workspace/jaechan_lee/project/cu128_env/bin/python
if "$PY_NOMAX" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  PY=$PY_NOMAX
else
  PY=$PY_CU128
fi

E=/mnt/workspace/jaechan_lee/project/cpt_vs_scratch
N=128000
BRANCH=115200
LR=1e-3
stamp() { date -u +%FT%TZ; }

echo ">>> host $(hostname) | seed=$SEED | python=$PY | $(stamp)"

# 1. Pretraining extension: 57,600 -> 115,200 (stable) -> 128,000 (decay) for A1 and A2
for ARM in A1 A2; do
  RUN=runs/main/${ARM}_s${SEED}_lr${LR}
  [ -f "$RUN/run.json" ] || { echo "FAILED: no run $RUN"; exit 1; }
  COMMON=(--run-dir "$RUN" --arm "$ARM" --seed "$SEED" --peak-lr "$LR")
  # cu128 fallback (driver < CUDA 13): runs were started with torch cu130 -> allow + record torch change
  [ "$PY" = "$PY_CU128" ] && COMMON+=(--allow-torch-change --allow-code-change)
  echo ">>> [1/2] $ARM seed=$SEED lr=$LR stable 57600 -> $BRANCH  $(stamp)"
  "$PY" -u train.py "${COMMON[@]}" stable --until $BRANCH --keep $BRANCH || { echo "FAILED $ARM s$SEED stable"; exit 1; }
  echo ">>> [2/2] $ARM seed=$SEED lr=$LR decay N=$N  $(stamp)"
  "$PY" -u train.py "${COMMON[@]}" --no-prewarm decay --budget $N || { echo "FAILED $ARM s$SEED decay"; exit 1; }
  echo ">>> $ARM seed=$SEED lr=$LR N=$N training complete  $(stamp)"
done

# 2. Downstream evaluation on the 7 pure manufacturing tasks
#    (Writes directly into eval_tuned/results/fb14112cabd84c55 and eval_tuned_ext/results/458db89212175ec7
#     regardless of whether nomax_env or cu128_env is used, plus McMaster SOC evaluation)
echo ">>> Starting 7-task downstream evaluation for seed=$SEED (and seed=0 missing samyang/turning_chatter)  $(stamp)"
"$PY" - "$SEED" << 'PYEOF'
import json, os, shutil, socket, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

seed_arg = int(sys.argv[1])
PRJ = Path('/mnt/workspace/jaechan_lee/project')
S = PRJ / 'cpt_vs_scratch'
ET = S / 'eval_tuned'
ETE = S / 'eval_tuned_ext'
MAIN_RES = ET / 'results/fb14112cabd84c55'
EXT_RES = ETE / 'results/458db89212175ec7'
FE = PRJ / 'final_encoder_evaluation'
OUT_DIR = Path('/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch/results_65dom')
OUT_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / 'mcm_emb').mkdir(exist_ok=True)

sys.path.insert(0, str(ET))
import run_eval_tuned as RT
sys.path.insert(0, str(FE / 'scripts'))
import fe_common as FC

p_main = json.loads((ET / 'protocol.json').read_text())
p_ext = json.loads((ETE / 'protocol.json').read_text())

# Models to evaluate on this server:
# Always evaluate this server's seed (A1_lr1e-3_s{seed}_N128000, A2_lr1e-3_s{seed}_N128000) on all 7 tasks;
# On seed 1's server, also fill in seed 0's missing samyang & turning_chatter at 128k if not yet done.
eval_plan = [
    (f'A1_lr1e-3_s{seed_arg}_N128000', S / f'train/runs/main/A1_s{seed_arg}_lr1e-3/models/model_N128000.pth',
     ['tep', 'sk_chemical', 'hydraulic_system', 'samyang', 'coal_fired_boiler'], ['turning_chatter'], True),
    (f'A2_lr1e-3_s{seed_arg}_N128000', S / f'train/runs/main/A2_s{seed_arg}_lr1e-3/models/model_N128000.pth',
     ['tep', 'sk_chemical', 'hydraulic_system', 'samyang', 'coal_fired_boiler'], ['turning_chatter'], True),
]
if seed_arg == 1:
    for arm, lr in [('A1', '1e-3'), ('A2', '1e-3'), ('A1', '1e-4')]:
        eval_plan.append((f'{arm}_lr{lr}_s0_N128000', S / f'train/runs/main/{arm}_s0_lr{lr}/models/model_N128000.pth',
                          ['samyang'], ['turning_chatter'], False))

# Pre-load McMaster data
W_mcm = pd.read_csv(FE / 'task_data/mcmaster/units.csv')
tj_mcm = json.load(open(FE / 'task_data/mcmaster/task.json'))
Xv_mcm, Xi_mcm = np.load(tj_mcm['Xv']), np.load(tj_mcm['Xi'])
A_mcm = W_mcm[['v_last', 'v_mean']].to_numpy(dtype=np.float64)
s_mcm = W_mcm.soc_pct.to_numpy(dtype=np.float64)
MC_ALPHAS = [float(10 ** k) for k in np.arange(-3, 5.01, 0.5)]
MC_CELLS = ['m1000', 'm448-N', 'm80']

# Cache prepared tasks so each dataset is loaded only once
prepared_main = {}
prepared_ext = {}

for label, ckpt_path, main_tasks, ext_tasks, do_mcm in eval_plan:
    ckpt = str(ckpt_path.resolve())
    assert Path(ckpt).is_file(), f'Missing checkpoint: {ckpt}'
    prov_main = RT.model_provenance(p_main, ckpt)
    prov_ext = RT.model_provenance(p_ext, ckpt)

    # A. Main protocol tasks (tep, sk_chemical, hydraulic_system, samyang, coal_fired_boiler)
    mroot = MAIN_RES / label
    mroot.mkdir(parents=True, exist_ok=True)
    if not (mroot / 'model.json').exists():
        RT.atomic_json(mroot / 'model.json', {'label': label, 'provenance': prov_main, 'hostname': socket.gethostname(),
                                              'gpu': torch.cuda.get_device_name(0)})
    for task in main_tasks:
        if task not in prepared_main:
            prepared_main[task] = RT.prepare_task(task, p_main)
        for subtask, ds, meta, kind in prepared_main[task]:
            if all((mroot / f'seed_{s}' / subtask / 'results.json').exists() for s in p_main['head_seeds']):
                print(f'SKIP complete: {label}/{subtask}', flush=True)
                continue
            t0 = time.time()
            croot = OUT_DIR / f'tmp_cache_main_{socket.gethostname()}'
            cache, info = RT.ensure_cache(subtask, ds, meta, kind, p_main, label, prov_main, croot)
            for hs, out, metrics in RT.tune_and_evaluate(cache, p_main, kind, subtask, p_main['head_seeds'], mroot, False):
                RT.atomic_json(out / 'results.json', {**metrics, 'task': subtask, 'kind': kind, 'label': label,
                               'head_seed': hs, 'namespace': 'fb14112cabd84c55', 'provenance': prov_main,
                               'extract_seconds': info['extract_seconds'], 'cache_bytes': info['cache_bytes']})
            shutil.rmtree(croot / label / subtask, ignore_errors=True)
            print(f'DONE {label}/{subtask} in {time.time()-t0:.1f}s', flush=True)

    # B. Extended LR grid task (turning_chatter)
    eroot = EXT_RES / label
    eroot.mkdir(parents=True, exist_ok=True)
    if not (eroot / 'model.json').exists():
        RT.atomic_json(eroot / 'model.json', {'label': label, 'provenance': prov_ext, 'hostname': socket.gethostname(),
                                              'gpu': torch.cuda.get_device_name(0)})
    for task in ext_tasks:
        if task not in prepared_ext:
            prepared_ext[task] = RT.prepare_task(task, p_ext)
        for subtask, ds, meta, kind in prepared_ext[task]:
            if all((eroot / f'seed_{s}' / subtask / 'results.json').exists() for s in p_ext['head_seeds']):
                print(f'SKIP complete: {label}/{subtask} (ext)', flush=True)
                continue
            t0 = time.time()
            croot = OUT_DIR / f'tmp_cache_ext_{socket.gethostname()}'
            cache, info = RT.ensure_cache(subtask, ds, meta, kind, p_ext, label, prov_ext, croot)
            for hs, out, metrics in RT.tune_and_evaluate(cache, p_ext, kind, subtask, p_ext['head_seeds'], eroot, False):
                RT.atomic_json(out / 'results.json', {**metrics, 'task': subtask, 'kind': kind, 'label': label,
                               'head_seed': hs, 'namespace': '458db89212175ec7', 'provenance': prov_ext,
                               'extract_seconds': info['extract_seconds'], 'cache_bytes': info['cache_bytes']})
            shutil.rmtree(croot / label / subtask, ignore_errors=True)
            print(f'DONE {label}/{subtask} (ext) in {time.time()-t0:.1f}s', flush=True)

    # C. McMaster Battery SOC embedding extraction
    if do_mcm:
        mcm_f = OUT_DIR / 'mcm_emb' / f'{label}.npz'
        if not mcm_f.exists():
            t0 = time.time()
            model = RT.load_encoder({'size': 'small', 'hf_revision': FC.REV['small']}, ckpt)
            out_m = {}
            for ch, X in (('v', Xv_mcm), ('i', Xi_mcm)):
                for c in MC_CELLS:
                    fit = (W_mcm[f'part_fold_{c}'] == 'fit').to_numpy()
                    mu, sd = float(X[fit].mean()), float(X[fit].std())
                    out_m[f'{ch}_{c}'] = FC.enc_windows(model, ((X - mu) / sd).astype(np.float32))
                    out_m[f'scaler_{ch}_{c}'] = np.array([mu, sd])
            FC.atomic_save(mcm_f, **out_m, unit_id=W_mcm.window_id.to_numpy().astype(str), group_id=W_mcm.cell_id.to_numpy().astype(str))
            del model
            torch.cuda.empty_cache()
            print(f'DONE {label}/mcmaster embedding in {time.time()-t0:.1f}s', flush=True)
        else:
            print(f'SKIP complete: {label}/mcmaster embedding', flush=True)

print(f'ALL EVALUATIONS FOR SEED {seed_arg} COMPLETE!', flush=True)
PYEOF
echo ">>> extend_s12_128k.sh seed=$SEED ALL DONE  $(stamp)"
