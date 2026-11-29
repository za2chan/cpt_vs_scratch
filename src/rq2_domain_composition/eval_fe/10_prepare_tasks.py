"""validate_dataset_manifests + validate_split_manifests (encoder independent; run once).
Freezes, from the validated pilot artifacts, the units / labels / groups / outer folds / inner roles / window manifests
for the three downstream tasks, checks the protocol counts and group leakage, and records hashes used as cache keys.
Outputs task_data/<task>/{units.csv, task.json}."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa

PIL = PRJ / 'downstream_pilots'
out = {}

# ---------------- Paderborn (R) ----------------
d = DATA / 'paderborn'; d.mkdir(parents=True, exist_ok=True)
F = pd.read_csv(PIL / 'paderborn/audit/files_audit.csv'); B = pd.read_csv(PIL / 'paderborn/audit/bearing_labels.csv').set_index('bearing_id')
F['label'] = F.bearing_id.map(B.label); F = F[F.label.isin(['healthy', 'inner', 'outer'])].reset_index(drop=True)
SM = pd.read_csv(PIL / 'paderborn/results/split_manifest.csv')
assert (SM.file_idx.to_numpy() == F.file_idx.to_numpy()).all() and (SM.file == F.file).all()
U = F[['file_idx', 'file', 'bearing_id', 'label', 'op_cond', 'win_C', 'off_C']].copy(); U['fold'] = SM.fold.to_numpy()
assert len(U) == 2159 and U.bearing_id.nunique() == 27
assert U.label.value_counts().to_dict() == {'outer': 959, 'inner': 720, 'healthy': 480}
assert (U.groupby('bearing_id').fold.nunique() == 1).all() and U.fold.nunique() == 5
for f in range(5):
    assert not set(U.bearing_id[U.fold == f]) & set(U.bearing_id[U.fold != f])
    assert U.label[U.fold == f].nunique() == 3
assert (U.win_C > 0).all()
sig = PIL / 'paderborn/data/sig_C.npy'
starts = np.concatenate([o + L * np.arange(n) for o, n in zip(U.off_C, U.win_C)])
sigarr = np.load(sig, mmap_mode='r'); assert starts.max() + L <= len(sigarr)
U.to_csv(d / 'units.csv', index=False)
out['paderborn'] = dict(units=len(U), groups=27, n_windows=int(U.win_C.sum()), signal=str(sig), signal_sha256=file_sha(sig),
                        preprocessing='vibration_1, scipy.signal.resample_poly(up=1, down=16) on full file (pilot 02_signals.py, condition C, 4 kHz), float32, no pre-scaling',
                        window_manifest_sha256=arr_sha(starts, np.repeat(U.file_idx.to_numpy(), U.win_C)),
                        split='pilot results/split_manifest.csv fold (StratifiedGroupKFold(5) over bearings, seed 42); inner StratifiedGroupKFold(4, seed 42) in common_eval')

# ---------------- CNC milling (M) ----------------
d = DATA / 'cnc'; d.mkdir(parents=True, exist_ok=True)
SM = pd.read_csv(PIL / 'cnc_milling/results/split_manifest.csv')
VIB = Path('/mnt/workspace/jaechan_lee/data/cnc_milling_2025/vib')
assert len(SM) == 967 and SM.ToolIndex.nunique() == 13 and 11 not in set(SM.ToolIndex) and SM.fold.nunique() == 13
assert (SM.groupby('ToolIndex').fold.nunique() == 1).all() and (SM.groupby('fold').ToolIndex.nunique() == 1).all()
y = SM.CycleToFailureNormalized.to_numpy(float); assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1
nw, shas = [], []
for e in SM.ExperimentIndex:
    a = np.load(VIB / f'{e}.npy', mmap_mode='r'); assert a.shape[0] == 8 and a.dtype == np.int16
    nw.append(a.shape[1] // L); shas.append(file_sha(VIB / f'{e}.npy'))
nw = np.array(nw); assert (nw == SM.n_win.to_numpy()).all() and (nw > 0).all()
SM['file_sha256'] = shas
SM.to_csv(d / 'units.csv', index=False)
out['cnc'] = dict(units=len(SM), groups=13, n_channel_windows=int(nw.sum() * 8), vib_dir=str(VIB), vib_files_sha256=arr_sha(np.array(shas)),
                  preprocessing='raw int16 ADC counts -> float32, 8 vibration channels, 25 kHz, no resampling, no pre-scaling',
                  window_manifest_sha256=arr_sha(nw), split='LOTO by fold column (13 folds); inner GroupKFold(4) over training tools')

# ---------------- McMaster (B) ----------------
d = DATA / 'mcmaster'; d.mkdir(parents=True, exist_ok=True)
SOC = PRJ / 'battery_mcmaster/soc4_pilot/data'
W = pd.read_csv(SOC / 'windows_cls.csv')
cells = ['m1000', 'm448-N', 'm80']; assert sorted(W.cell_id.unique()) == sorted(cells) and len(W) == 7022
for c in cells:
    p = W[f'part_fold_{c}']
    assert set(W.cell_id[p == 'test']) == {c} and c not in set(W.cell_id[p != 'test'])
    assert (p.isin(['fit', 'val', 'test'])).all()
    assert (W[p != 'test'].groupby('record_id')[f'part_fold_{c}'].nunique() == 1).all()   # whole records in fit or val
Xv, Xi = np.load(SOC / 'Xv.npy'), np.load(SOC / 'Xi.npy'); assert Xv.shape == Xi.shape == (7022, L)
# voltage summary features come from the input window only
assert np.allclose(W.v_last, Xv[:, -1]) and np.allclose(W.v_mean, Xv.mean(1))
assert np.isfinite(W.soc_pct).all()
W.to_csv(d / 'units.csv', index=False)
out['mcmaster'] = dict(units=len(W), groups=3, Xv=str(SOC / 'Xv.npy'), Xi=str(SOC / 'Xi.npy'), Xv_sha256=file_sha(SOC / 'Xv.npy'), Xi_sha256=file_sha(SOC / 'Xi.npy'),
                       preprocessing='per LOCO fold, per channel z-score with fit-window mean/std (pilot 02_embed.py), then MOMENT RevIN',
                       window_manifest_sha256=arr_sha(W.window_id.to_numpy().astype(str)),
                       split='LOCO; inner = pilot record-level fit/val roles (2 records per temperature per training cell, seed 42) [DECISIONS.md]')
for k, v in out.items():
    atomic_json(DATA / k / 'task.json', v); print(k, v)
