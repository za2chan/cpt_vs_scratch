"""Re-verify checkpoints marked BLOCKED_* in config/encoder_manifest_resolved_candidate.csv on THIS host
(full read + file sha256 + tensor sha256 + embedded meta). Marks VERIFIED (with host) only if everything resolves."""
import socket, sys, torch, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
f = FE / 'config/encoder_manifest_resolved_candidate.csv'; m = pd.read_csv(f)
for i, r in m[m.verification_status.str.startswith('BLOCKED')].iterrows():
    ck = torch.load(r.checkpoint_path, map_location='cpu', weights_only=False); meta = ck['meta']; sd = ck['model_state_dict']
    th = hashlib.sha256(b''.join(v.detach().float().cpu().numpy().tobytes() for k, v in sorted(sd.items()) if not k.startswith('head.'))).hexdigest()
    ok = (meta['step'] == r.training_steps and meta['seed'] == 0 and meta['hf_repo'] == 'AutonLab/MOMENT-1-small'
          and meta['arm'] == ('A1' if r.training_regime == 'CPT' else 'A2') and Path(meta['cache']['root']).name.split('_')[0].upper() == r.training_domains
          and sd['patch_embedding.value_embedding.weight'].shape[0] == 512)
    print(r.checkpoint_path, meta['step'], meta['arm'], meta['cache']['root'], 'ok' if ok else 'META MISMATCH')
    if ok:
        m.loc[i, ['checkpoint_sha256', 'tensor_sha256', 'seed', 'verification_status', 'note']] = [file_sha(r.checkpoint_path), th, 0, 'VERIFIED', f'verified on {socket.gethostname()}']
m.to_csv(f, index=False); print(m.verification_status.value_counts().to_dict())
