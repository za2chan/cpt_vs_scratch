"""Build config/encoder_manifest_q2_gapfill.csv: 2026-11-18~21 Q2 gap-fill checkpoints (M, B, MB;
manufacturing_adaptation_strategy/train/launch_q2_gapfill.sh). Same columns and verification as 03_add_scr_ext.py plus
seed/peak_lr checks.
  - seed 0 CPT extension N=32k/64k  -> families M_CPT, B_CPT, MB_CPT (the existing seed-0 family names; new N only)
  - seeds 1/2 CPT + Scratch N=1k..64k -> families {M,B,MB}_{CPT,Scratch}_s{1,2}
N0 is excluded (CPT N0 == public small = ZERO_BASE; Scratch N0 = random init).
The other manifests are NOT modified; fe_common.encoder_registry() reads this file too."""
import socket, sys, torch, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
MS = PRJ / 'manufacturing_adaptation_strategy/runs/main'
COLS = pd.read_csv(FE / 'config/encoder_manifest_resolved_candidate.csv', nrows=1).columns
NS = (1000, 2000, 4000, 8000, 16000, 32000, 64000)
SPEC = []  # (family, run_dir, arm, regime, init, corpus, seed, budgets)
for c in ('M', 'B', 'MB'):
    SPEC.append((f'{c}_CPT', MS / f'{c}_CPT_s0_lr1e-3', 'A1', 'CPT', 'PUBLIC_PRETRAINED', c, 0, (32000, 64000)))
    for s in (1, 2):
        SPEC.append((f'{c}_CPT_s{s}', MS / f'{c}_CPT_s{s}_lr1e-3', 'A1', 'CPT', 'PUBLIC_PRETRAINED', c, s, NS))
        SPEC.append((f'{c}_Scratch_s{s}', MS / f'{c}_SCR_s{s}_lr1e-3', 'A2', 'Scratch', 'RANDOM', c, s, NS))
rows = []
for fam, run, arm, regime, init, c, seed, budgets in SPEC:
    for n in budgets:
        p = run / 'models' / f'model_N{n:06d}.pth'
        ck = torch.load(p, map_location='cpu', weights_only=False); meta = ck['meta']; sd = ck['model_state_dict']
        th = hashlib.sha256(b''.join(v.detach().float().cpu().numpy().tobytes() for k, v in sorted(sd.items()) if not k.startswith('head.'))).hexdigest()
        ok = (meta['step'] == n and meta['budget'] == n and meta['seed'] == seed and meta['arm'] == arm and abs(meta['peak_lr'] - 1e-3) < 1e-12
              and meta['hf_repo'] == 'AutonLab/MOMENT-1-small' and Path(meta['cache']['root']).name == f'{c}_v2_seq512'
              and sd['patch_embedding.value_embedding.weight'].shape[0] == 512)
        print(p, meta['step'], meta['seed'], meta['arm'], Path(meta['cache']['root']).name, 'ok' if ok else 'META MISMATCH', flush=True)
        assert ok, p
        rows.append(dict(encoder_family=fam, architecture='MOMENT-1-small', training_regime=regime, training_domains=c,
                         initialization=init, checkpoint_path=str(p), checkpoint_sha256=file_sha(p), tensor_sha256=th, seed=seed,
                         training_steps=n, verification_status='VERIFIED',
                         note=f'Q2 gap-fill 2026-11-21 seed {seed}; verified on {socket.gethostname()}'))
m = pd.DataFrame(rows)[COLS]
assert len(m) == 90, len(m)
m.to_csv(FE / 'config/encoder_manifest_q2_gapfill.csv', index=False)
print(len(m), 'rows ->', FE / 'config/encoder_manifest_q2_gapfill.csv')
print(' '.join(f'{r.encoder_family}@N{int(r.training_steps):06d}' for r in m.itertuples()))
