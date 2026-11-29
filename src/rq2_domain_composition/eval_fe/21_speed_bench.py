"""Throughput benchmark on real CNC windows (first cycles of units.csv), alternating encoders, same GPU conditions."""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
keys = sys.argv[1].split(','); nwin = int(sys.argv[2]); reps = int(sys.argv[3]); bss = [int(b) for b in sys.argv[4].split(',')]
U = pd.read_csv(DATA / 'cnc/units.csv'); VIB = Path('/mnt/workspace/jaechan_lee/data/cnc_milling_2025/vib'); Ws = []
for e, k in zip(U.ExperimentIndex, U.n_win):
    Ws.append(np.load(VIB / f'{e}.npy')[:, :k * L].reshape(-1, L).astype(np.float32))
    if sum(len(w) for w in Ws) >= nwin: break
W = np.concatenate(Ws)[:nwin]; REG = encoder_registry(); models = {k: load_verified(REG[k])[0] for k in keys}
for k in keys: enc_windows(models[k], W[:8192])   # warmup
res = {}
for r in range(reps):
    for k in keys:
        for bs in bss:
            torch.cuda.synchronize(); t = time.time(); enc_windows(models[k], W, bs); torch.cuda.synchronize()
            res.setdefault(f'{k}|bs{bs}', []).append(nwin / (time.time() - t))
for k, v in res.items(): print(k, 'win/s median', round(float(np.median(v))), [round(x) for x in v])
print('peak mem GB', torch.cuda.max_memory_allocated() / 1e9)
