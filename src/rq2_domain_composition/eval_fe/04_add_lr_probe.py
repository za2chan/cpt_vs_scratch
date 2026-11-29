"""Build config/encoder_manifest_lr_probe.csv: 2026-11-17 LR-probe checkpoints on the R+M+B corpus
(manufacturing_adaptation_strategy/train/run_lr_probe.sh): CPT/Scratch peak 3e-4 at N=1k/2k/4k (pilot4k runs) and
CPT peak 1e-4 at N=1k/2k/4k (runs/lr_probe). Same columns and verification as 03_add_scr_ext.py plus a peak_lr check.
Families: RMB_CPT_lr3e-4, RMB_Scratch_lr3e-4, RMB_CPT_lr1e-4 (the main 1e-3 families keep their names).
The other manifests are NOT modified; fe_common.encoder_registry() reads this file too."""
import socket, sys, torch, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
MS = PRJ / 'manufacturing_adaptation_strategy/runs'
COLS = pd.read_csv(FE / 'config/encoder_manifest_resolved_candidate.csv', nrows=1).columns
SPEC = [('RMB_CPT_lr3e-4', MS / 'pilot4k/CPT_s0_lr3e-4', 'A1', 3e-4, 'CPT', 'PUBLIC_PRETRAINED'),
        ('RMB_Scratch_lr3e-4', MS / 'pilot4k/SCR_s0_lr3e-4', 'A2', 3e-4, 'Scratch', 'RANDOM'),
        ('RMB_CPT_lr1e-4', MS / 'lr_probe/CPT_s0_lr1e-4', 'A1', 1e-4, 'CPT', 'PUBLIC_PRETRAINED')]
init_col = pd.read_csv(FE / 'config/encoder_manifest_resolved_candidate.csv')
print('existing initialization values:', sorted(init_col.initialization.unique()))
rows = []
for fam, run, arm, lr, regime, init in SPEC:
    for n in (1000, 2000, 4000):
        p = run / 'models' / f'model_N{n:06d}.pth'
        ck = torch.load(p, map_location='cpu', weights_only=False); meta = ck['meta']; sd = ck['model_state_dict']
        th = hashlib.sha256(b''.join(v.detach().float().cpu().numpy().tobytes() for k, v in sorted(sd.items()) if not k.startswith('head.'))).hexdigest()
        ok = (meta['step'] == n and meta['budget'] == n and meta['seed'] == 0 and meta['arm'] == arm and abs(meta['peak_lr'] - lr) < 1e-12
              and meta['hf_repo'] == 'AutonLab/MOMENT-1-small' and Path(meta['cache']['root']).name == 'rmb_v2_seq512'
              and sd['patch_embedding.value_embedding.weight'].shape[0] == 512)
        print(p, meta['step'], meta['arm'], meta['peak_lr'], Path(meta['cache']['root']).name, 'ok' if ok else 'META MISMATCH', flush=True)
        assert ok, p
        rows.append(dict(encoder_family=fam, architecture='MOMENT-1-small', training_regime=regime, training_domains='RMB',
                         initialization=init, checkpoint_path=str(p), checkpoint_sha256=file_sha(p), tensor_sha256=th, seed=0,
                         training_steps=n, verification_status='VERIFIED',
                         note=f'LR probe 2026-11-17 peak_lr {lr:g}; verified on {socket.gethostname()}'))
m = pd.DataFrame(rows)[COLS]
m.to_csv(FE / 'config/encoder_manifest_lr_probe.csv', index=False)
print(len(m), 'rows ->', FE / 'config/encoder_manifest_lr_probe.csv')
