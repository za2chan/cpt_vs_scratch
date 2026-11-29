"""Step 1-3 (read-only): enumerate every completed checkpoint, hash it, read embedded meta, compare N000000 inits."""
import hashlib, json, sys, torch, pandas as pd
from pathlib import Path
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
ROOT = Path('/mnt/workspace/jaechan_lee/project/manufacturing_adaptation_strategy/runs/main')
OUT = Path(__file__).resolve().parents[1] / 'results/final_encoder_evaluation'
CORPORA = ['R', 'M', 'B', 'RM', 'RB', 'MB', 'RMB']
def fsha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''): h.update(b)
    return h.hexdigest()
def tsha(sd):  # content hash of non-head tensors (same definition as pilots' sh())
    return hashlib.sha256(b''.join(v.detach().float().cpu().numpy().tobytes() for k, v in sorted(sd.items()) if not k.startswith('head.'))).hexdigest()
rows = []
import os, subprocess
# files whose read blocks on this host (NFS); detected by `timeout 15 dd` probe before loading
SKIP = set()
for c in CORPORA:
    for init in ['CPT','SCR']:
        for p in sorted((ROOT / f'{c}_{init}_s0_lr1e-3' / 'models').glob('model_N*.pth')):
            if subprocess.run(['timeout','60','dd',f'if={p}','of=/dev/null','bs=16M'],capture_output=True).returncode != 0: SKIP.add(str(p.resolve()))
print('READ_HANG files:', sorted(SKIP), flush=True)
for c in CORPORA:
    for init, fam in [('CPT', f'{c}_CPT'), ('SCR', f'{c}_Scratch')]:
        d = ROOT / f'{c}_{init}_s0_lr1e-3'
        for p in sorted((d / 'models').glob('model_N*.pth')):
            if str(p.resolve()) in SKIP:
                rows.append(dict(encoder_family=fam, corpus=c, init=init, file=p.name, checkpoint_path=str(p.resolve()), checkpoint_sha256='READ_HANG', tensor_sha256='READ_HANG')); print('SKIP', p, flush=True); continue
            ck = torch.load(p, map_location='cpu', weights_only=False); m = ck.get('meta', {}); sd = ck['model_state_dict']
            rows.append(dict(encoder_family=fam, corpus=c, init=init, file=p.name, checkpoint_path=str(p.resolve()),
                             checkpoint_sha256=fsha(p), tensor_sha256=tsha(sd), n_tensors=len(sd),
                             d_model=int(sd['patch_embedding.value_embedding.weight'].shape[0]),
                             arm=m.get('arm'), seed=m.get('seed'), step=m.get('step'), budget=m.get('budget'),
                             branch_step=m.get('branch_step'), hf_repo=m.get('hf_repo'), hf_revision=m.get('hf_revision'),
                             cache_root=(m.get('cache') or {}).get('root'), val_loss=m.get('val_loss')))
            print(rows[-1]['encoder_family'], p.name, rows[-1]['arm'], rows[-1]['step'], rows[-1]['tensor_sha256'][:12], flush=True)
inv = pd.DataFrame(rows)
# public MOMENT-1-small weights for comparison with CPT N000000
snap = Path(snapshot_download('AutonLab/MOMENT-1-small', revision='411e288267f82cce86296dbe4d6c8bc533cc162f', local_files_only=True))
files = list(snap.glob('*.safetensors'))
pub = {}
for f in files: pub.update(load_file(f))
if not files:
    pub = torch.load(next(snap.glob('*.bin')), map_location='cpu')
print('public keys', len(pub), list(pub)[:5])
inv.to_csv(OUT / 'checkpoint_inventory_raw.csv', index=False)
json.dump({'public_snapshot': str(snap), 'public_files': [f.name for f in snap.iterdir()], 'public_keys_sample': list(pub)[:10]}, open(OUT / 'public_snapshot.json', 'w'), indent=1)
torch.save(pub, '/tmp/claude-1005/-mnt-workspace-jaechan-lee/086d924e-2ae2-4598-8a57-374990149724/scratchpad/pub_small.pt')
