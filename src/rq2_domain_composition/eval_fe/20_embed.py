"""extract_or_load_embeddings. Usage: python 20_embed.py ENCODER_KEY [ENCODER_KEY ...] [--tasks paderborn,cnc,mcmaster]
Per (encoder, task) writes embedding_cache/<task>/<encoder_key>.npz + .json (cache key fields of the protocol).
An existing cache is reused only if every key field matches; otherwise it is rebuilt.
  paderborn: [2159, d]  float64 mean over the file's 4 kHz windows (float16 window embeddings)
  cnc:       [967, 8, d] float64 per-channel mean over the cycle's 25 kHz windows
  mcmaster:  v_<cell>, i_<cell>: [7022, d] float16 per window, channel z-scored with LOCO-fold fit stats (pilot)"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa

ap = argparse.ArgumentParser(); ap.add_argument('encoders', nargs='+'); ap.add_argument('--tasks', default='paderborn,cnc,mcmaster')
args = ap.parse_args(); TASKS = args.tasks.split(',')
REG = encoder_registry()
POOL = {'paderborn': 'window: mean over 64 patches; file: mean over windows', 'cnc': 'window: mean over 64 patches; channel-cycle: mean over windows; 8 channels kept separate',
        'mcmaster': 'window: mean over 64 patches (soc4 pilot exact)'}


def key_of(enc, task, tj, th):
    return dict(encoder_family=enc['encoder_family'], encoder_key=enc['encoder_key'], checkpoint_sha256=enc['checkpoint_sha256'], tensor_sha256=th,
                architecture=f"MOMENT-1-{enc['size']}", dataset=task, preprocessing_hash=arr_sha(np.frombuffer(tj['preprocessing'].encode(), np.uint8)),
                data_sha256=tj.get('signal_sha256') or tj.get('vib_files_sha256') or (tj.get('Xv_sha256', '') + tj.get('Xi_sha256', '')),
                window_manifest_hash=tj['window_manifest_sha256'], pooling_method=POOL[task], inference='bf16 autocast, float16 window embeddings')


def run_paderborn(model):
    U = pd.read_csv(DATA / 'paderborn/units.csv'); tj = json.load(open(DATA / 'paderborn/task.json'))
    sig = np.load(tj['signal'], mmap_mode='r'); E = np.zeros((len(U), model.encoder.config.d_model)); n = 0
    for i, (o, k) in enumerate(zip(U.off_C, U.win_C)):
        W = np.asarray(sig[o:o + k * L], dtype=np.float32).reshape(k, L)
        E[i] = enc_windows(model, W).astype(np.float64).mean(0); n += k
    return dict(emb=E, unit_id=U.file_idx.to_numpy(), group_id=U.bearing_id.to_numpy().astype(str)), n


def run_cnc_multi(models):
    """Reads each cycle once and encodes it with every model in `models` ({key: model}); same result as one model at a time."""
    U = pd.read_csv(DATA / 'cnc/units.csv'); tj = json.load(open(DATA / 'cnc/task.json')); VIB = Path(tj['vib_dir'])
    E = {k: np.zeros((len(U), 8, m[1])) for k, m in models.items()}; n = 0; t0 = time.time()
    for i, (e, k) in enumerate(zip(U.ExperimentIndex, U.n_win)):
        v = np.load(VIB / f'{e}.npy')[:, :k * L].reshape(-1, L).astype(np.float32)
        for key, (m, d) in models.items():
            E[key][i] = enc_windows(m, v).reshape(8, k, d).astype(np.float64).mean(1)
        n += 8 * k
        if i % 100 == 0: print(f'  cnc {i + 1}/{len(U)} {n * len(models) / (time.time() - t0):.0f} win/s (all models)', flush=True)
    return {k: (dict(emb=E[k], unit_id=U.ExperimentIndex.to_numpy().astype(str), group_id=U.ToolIndex.to_numpy()), n) for k in models}


def run_mcmaster(model):
    model_d = model.encoder.config.d_model
    W = pd.read_csv(DATA / 'mcmaster/units.csv'); tj = json.load(open(DATA / 'mcmaster/task.json')); out = {}; n = 0
    for ch, path in (('v', tj['Xv']), ('i', tj['Xi'])):
        X = np.load(path)
        for c in ['m1000', 'm448-N', 'm80']:
            fit = (W[f'part_fold_{c}'] == 'fit').to_numpy(); mu, sd = float(X[fit].mean()), float(X[fit].std())
            out[f'{ch}_{c}'] = enc_windows(model, ((X - mu) / sd).astype(np.float32)); out[f'scaler_{ch}_{c}'] = np.array([mu, sd]); n += len(X)
    return dict(**out, unit_id=W.window_id.to_numpy().astype(str), group_id=W.cell_id.to_numpy().astype(str)), n


RUN = {'paderborn': run_paderborn, 'mcmaster': run_mcmaster}


def save(ek, task, key, arrs, nwin, sec, d):
    f = CACHE / task / f'{ek}.npz'; atomic_save(f, **arrs)
    atomic_json(f.with_suffix('.json'), dict(key=key, embedding_dimension=d, n_windows_encoded=nwin, seconds=sec, gpu=torch.cuda.get_device_name(0),
                                             shapes={k: list(v.shape) for k, v in arrs.items()},
                                             finite=bool(all(np.isfinite(v).all() for k, v in arrs.items() if v.dtype.kind == 'f'))))
    print(ek, task, f'{nwin} windows {sec:.0f}s', flush=True)


def hit(ek, task, key):
    f = CACHE / task / f'{ek}.npz'; j = f.with_suffix('.json'); f.parent.mkdir(parents=True, exist_ok=True)
    return f.exists() and j.exists() and json.load(open(j))['key'] == key


TJ = {t: json.load(open(DATA / t / 'task.json')) for t in TASKS}
loaded = {}
for ek in args.encoders:
    enc = REG[ek]; model, th = load_verified(enc); model_d = enc['d_model']
    loaded[ek] = (model, model_d, th, tensor_sha(model))
    for task in [t for t in TASKS if t != 'cnc']:
        key = key_of(enc, task, TJ[task], th)
        if hit(ek, task, key): print(ek, task, 'cache hit', flush=True); continue
        torch.cuda.synchronize(); t0 = time.time(); arrs, nwin = RUN[task](model); torch.cuda.synchronize()
        save(ek, task, key, arrs, nwin, time.time() - t0, model_d)
if 'cnc' in TASKS:
    todo = {ek: (v[0], v[1]) for ek, v in loaded.items() if not hit(ek, 'cnc', key_of(REG[ek], 'cnc', TJ['cnc'], v[2]))}
    for ek in set(loaded) - set(todo): print(ek, 'cnc cache hit', flush=True)
    if todo:
        torch.cuda.synchronize(); t0 = time.time(); res = run_cnc_multi(todo); torch.cuda.synchronize(); sec = time.time() - t0
        for ek, (arrs, nwin) in res.items(): save(ek, 'cnc', key_of(REG[ek], 'cnc', TJ['cnc'], loaded[ek][2]), arrs, nwin, sec / len(res), loaded[ek][1])
for ek, (m, d, th, h0) in loaded.items():
    assert tensor_sha(m) == h0 and not m.training, f'{ek}: encoder changed during extraction'
print('done', list(loaded), flush=True)
