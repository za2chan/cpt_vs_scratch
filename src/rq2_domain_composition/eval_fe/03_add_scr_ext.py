"""Build config/encoder_manifest_scr_ext.csv: the 14 Scratch-extension checkpoints (7 corpora x N=32k/64k, 2026-11-14,
manufacturing_adaptation_strategy/train/run_scr_ext.sh). Same columns and the same verification as 02_verify_blocked.py
(embedded meta: step, seed 0, arm A2, hf repo, cache corpus, d_model 512; file sha256; tensor sha256 over non-head tensors).
The 72-row encoder_manifest_resolved_candidate.csv is NOT modified; fe_common.encoder_registry() reads both files."""
import socket, sys, torch, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
MS = PRJ / 'manufacturing_adaptation_strategy/runs'
COLS = pd.read_csv(FE / 'config/encoder_manifest_resolved_candidate.csv', nrows=1).columns
rows = []
for c in ['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB']:
    run = MS / ('pilot4k/SCR_s0_lr1e-3' if c == 'RMB' else f'main/{c}_SCR_s0_lr1e-3')
    for n in (32000, 64000):
        p = run / 'models' / f'model_N{n:06d}.pth'
        ck = torch.load(p, map_location='cpu', weights_only=False); meta = ck['meta']; sd = ck['model_state_dict']
        th = hashlib.sha256(b''.join(v.detach().float().cpu().numpy().tobytes() for k, v in sorted(sd.items()) if not k.startswith('head.'))).hexdigest()
        ok = (meta['step'] == n and meta['budget'] == n and meta['seed'] == 0 and meta['arm'] == 'A2' and meta['hf_repo'] == 'AutonLab/MOMENT-1-small'
              and Path(meta['cache']['root']).name.split('_')[0].upper() == c and sd['patch_embedding.value_embedding.weight'].shape[0] == 512)
        print(p, meta['step'], meta['arm'], Path(meta['cache']['root']).name, 'ok' if ok else 'META MISMATCH', flush=True)
        assert ok, p
        rows.append(dict(encoder_family=f'{c}_Scratch', architecture='MOMENT-1-small', training_regime='Scratch', training_domains=c,
                         initialization='RANDOM', checkpoint_path=str(p), checkpoint_sha256=file_sha(p), tensor_sha256=th, seed=0,
                         training_steps=n, verification_status='VERIFIED',
                         note=f'SCR extension (2x/4x of CPT max 16k); verified on {socket.gethostname()}'))
m = pd.DataFrame(rows)[COLS]
m.to_csv(FE / 'config/encoder_manifest_scr_ext.csv', index=False)
print(len(m), 'rows ->', FE / 'config/encoder_manifest_scr_ext.csv')
