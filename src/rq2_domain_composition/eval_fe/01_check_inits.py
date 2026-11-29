"""Compare N000000 checkpoints: CPT N0 vs public MOMENT-1-small; SCR N0 identical across corpora?"""
import torch, pandas as pd, sys
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / 'results/final_encoder_evaluation'
inv = pd.read_csv(OUT / 'checkpoint_inventory_raw.csv')
pub = torch.load(sys.argv[1], map_location='cpu')
print('rows', len(inv), 'families', inv.encoder_family.nunique(), 'files/family', inv.groupby('encoder_family').size().unique())
print('arms', inv.groupby('init').arm.unique().to_dict(), 'seeds', inv.seed.unique(), 'repos', inv.hf_repo.unique(), 'revs', inv.hf_revision.unique(), 'd_model', inv.d_model.unique())
print('step==file', (inv.step.fillna(0).astype(int) == inv.file.str.extract(r'N(\d+)')[0].astype(int)).all())
print('dup file sha across rows (excluding N0):', inv[inv.file != 'model_N000000.pth'].checkpoint_sha256.duplicated().sum())
n0 = inv[inv.file == 'model_N000000.pth']
print(n0.groupby('init').tensor_sha256.nunique().to_dict(), n0.groupby('init').checkpoint_sha256.nunique().to_dict())
for init in ['CPT', 'SCR']:
    r = n0[n0.init == init].iloc[0]
    sd = torch.load(r.checkpoint_path, map_location='cpu', weights_only=False)['model_state_dict']
    common = [k for k in sd if not k.startswith('head.') and k in pub]
    miss = [k for k in sd if not k.startswith('head.') and k not in pub]
    md = max((sd[k].float() - pub[k].float()).abs().max().item() for k in common if sd[k].shape == pub[k].shape)
    print(init, 'N0 vs public: common', len(common), 'missing_in_pub', miss[:5], 'max|diff|', md)
