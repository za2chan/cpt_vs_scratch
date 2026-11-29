"""Usage: python 02_embed.py KEY [KEY ...]  -> emb_cache/<KEY>.npz (emb [N_chunks, d] float64 = mean of 8 window embeddings) + .json"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
TC = Path(__file__).resolve().parents[1]
sys.path.insert(0, '/mnt/workspace/jaechan_lee/project/final_encoder_evaluation/scripts')
from fe_common import encoder_registry, load_verified, enc_windows, tensor_sha, atomic_save, atomic_json  # noqa

REG = encoder_registry(); tj = json.load(open(TC / 'data/task.json'))
W = np.load(TC / 'data/windows.npy'); N, K, L = W.shape; flat = W.reshape(-1, L)
for ek in sys.argv[1:]:
    f = TC / 'emb_cache' / f'{ek}.npz'; j = f.with_suffix('.json'); enc = REG[ek]
    if f.exists() and j.exists() and json.load(open(j))['windows_sha256'] == tj['windows_sha256'] \
            and json.load(open(j))['checkpoint_sha256'] == enc['checkpoint_sha256']:
        print(ek, 'cache hit', flush=True); continue
    model, th = load_verified(enc); torch.cuda.synchronize(); t0 = time.time()
    E = enc_windows(model, flat).astype(np.float64).reshape(N, K, -1).mean(1); torch.cuda.synchronize(); sec = time.time() - t0
    assert tensor_sha(model) == th and not model.training and np.isfinite(E).all()
    atomic_save(f, emb=E)
    atomic_json(j, dict(encoder_key=ek, checkpoint=enc['checkpoint'], checkpoint_sha256=enc['checkpoint_sha256'], tensor_sha256=th,
                        windows_sha256=tj['windows_sha256'], shape=list(E.shape), seconds=sec, gpu=torch.cuda.get_device_name(0)))
    print(ek, E.shape, f'{sec:.1f}s', flush=True)
    del model; torch.cuda.empty_cache()
