"""Step 4: frozen MOMENT-1-base encoders + linear forecasting head (Table 7 protocol of cpt_vs_scratch/eval_tuned).
Per fold: global z-scaling fit on the fold's fit-split input voltages only (training cells) -> MOMENT RevIN (stats of the
512 past points only) -> frozen encoder (bf16 autocast, as in the protocol) -> features = 64 patch embeddings in time
order, flattened [64*768] -> Dropout(0.1) + Linear(49152, H) -> RevIN de-norm -> loss MSE in scaled units.
Tuning: LR {1e-5..1e-1} x batch {128,256}, AdamW wd .01, clip .5, OneCycle (pct .3) 20 epochs, patience 3, best val-MSE
epoch restored, tune seed 42; selected config re-trained with head seeds 43, 44. Test only for the selected config.
Deviation from the protocol: head forward in fp32 with TF32 off (bf16 output rounding ~0.4% of |y-mean| is mV-level here).
Predictions are mapped back to volts (x*sd+mu) before saving. Usage: python 04_moment.py LABEL [LABEL ...]"""
import hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import Dataset
HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/eval_tuned'); import run_eval_tuned as R
P = json.loads(Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/eval_tuned/protocol.json').read_text())
T, K = P['tuning'], P['tuning']['forecasting']; L = 512
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
ENC = json.loads((HERE/'encoders.json').read_text())

class Win(Dataset):
    def __init__(self, X): self.X = X
    def __len__(self): return len(self.X)
    def __getitem__(self, i):
        w = torch.from_numpy(self.X[i].astype(np.float32))
        return w[None, :L], w[None, L:], torch.ones(L, dtype=torch.long)

def sd_hash(m): return hashlib.sha256(b''.join(v.detach().float().cpu().numpy().tobytes() for k, v in sorted(m.state_dict().items()) if not k.startswith('head.'))).hexdigest()

def features(label, Xs, cache):
    if not (cache/'complete').exists():
        cache.mkdir(parents=True, exist_ok=True)
        p = {'size': 'base', 'hf_revision': ENC[label]['hf_revision']}
        model = R.load_encoder(p, ENC[label]['checkpoint'])
        h0 = sd_hash(model); ntrain = sum(x.numel() for x in model.parameters() if x.requires_grad)
        R.extract(model, Win(Xs), 'forecasting', cache, 256)
        h1 = sd_hash(model)
        json.dump({'encoder_sha_before': h0, 'encoder_sha_after': h1, 'unchanged': h0 == h1,
                   'trainable_encoder_params': ntrain, 'training_mode': model.training}, open(cache/'frozen_check.json', 'w'))
        assert h0 == h1 and ntrain == 0 and not model.training
        (cache/'complete').touch(); del model; torch.cuda.empty_cache()
    return {k: torch.from_numpy(np.load(cache/f'{k}.npy')).cuda() for k in ('x', 'y', 'mean', 'std')}, json.load(open(cache/'frozen_check.json'))

def fwd(head, F, j, H):
    pred = head(F['x'][j].float())*F['std'][j] + F['mean'][j]
    return pred, F['y'][j, :, :H]

@torch.no_grad()
def predict(head, F, idx, H):
    head.eval(); out = [fwd(head, F, idx[i:i+256], H)[0] for i in range(0, len(idx), 256)]; return torch.cat(out)

def fit(F, tr, va, lr, bs, seed, H):
    head, sha = R.build_head(P, F['x'].shape[-1], H, seed)
    n = len(tr); nb = math.ceil(n/bs); E = K['epochs']
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=P['weight_decay'])
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=E*nb, pct_start=K['pct_start'])
    g = torch.Generator(device='cpu'); g.manual_seed(seed); yv = F['y'][va, :, :H]
    best, state, be, bad, hist = -np.inf, None, 0, 0, []
    for ep in range(E):
        head.train(); perm = tr[torch.randperm(n, generator=g).to(tr.device)]; tot = 0.
        for i in range(0, n, bs):
            j = perm[i:i+bs]; opt.zero_grad(set_to_none=True); p, y = fwd(head, F, j, H)
            loss = nn.functional.mse_loss(p, y)
            if not torch.isfinite(loss): raise FloatingPointError('non-finite loss')
            loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), T['grad_clip']); opt.step(); sch.step(); tot += loss.item()*len(j)
        vm = float(((predict(head, F, va, H)-yv)**2).mean()); hist.append({'epoch': ep+1, 'train_mse': tot/n, 'val_mse': vm})
        if -vm > best: best, be, bad, state = -vm, ep+1, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= K['patience']: break
    head.load_state_dict(state)
    return head, {'lr': lr, 'batch_size': bs, 'seed': seed, 'best_epoch': be, 'epochs_run': len(hist), 'val_mse_scaled': -best, 'initial_head_sha256': sha}, hist

def run(label):
    X = np.load(HERE/'data'/'X.npy'); folds = json.load(open(HERE/'data'/'folds.json'))
    out = HERE/'results'/'preds'/label; out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    for c, f in folds.items():
        if (out/f'{c}_done.json').exists(): print('skip', label, c); continue
        fi = np.array(f['fit_idx']); mu, sd = float(X[fi, :L].mean()), float(X[fi, :L].std())
        Fe, fz = features(label, ((X-mu)/sd).astype(np.float32), HERE/'cache'/label/c)
        tr, va, te = (torch.tensor(f[k], device='cuda') for k in ('fit_idx', 'val_idx', 'test_idx'))
        rec = {'test_cell': c, 'global_scaler': {'mean_V': mu, 'std_V': sd, 'fit_on': 'fold fit-split input voltages'}, 'frozen_check': fz,
               'feature_dim': int(Fe['x'].shape[-1]), 'encoder': ENC[label]}
        for H in (30, 96):
            trials, best = [], None
            for lr in T['lrs']:
                for bs in K['batch_sizes']:
                    try: head, info, hist = fit(Fe, tr, va, lr, bs, T['tune_seed'], H)
                    except FloatingPointError as e: head, info, hist = None, {'lr': lr, 'batch_size': bs, 'val_mse_scaled': float('inf'), 'failed': str(e)}, []
                    trials.append({**info, 'history': hist})
                    if head is not None and (best is None or info['val_mse_scaled'] < best[1]['val_mse_scaled']): best = (head, info)
            lr, bs = best[1]['lr'], best[1]['batch_size']; seeds = {}
            for s in P['head_seeds']:
                head, info = best if s == T['tune_seed'] else fit(Fe, tr, va, lr, bs, s, H)[:2]
                ntr = sum(p.numel() for p in head.parameters())
                pv = predict(head, Fe, te, H).squeeze(1).double().cpu().numpy()*sd + mu
                np.save(out/f'{c}_H{H}_seed{s}.npy', pv); seeds[s] = {**info, 'head_params': ntr}
                yt = X[f['test_idx'], L:L+H]
                print(f'{label} {c} H{H} lr={lr:g} bs={bs} seed{s} ep{info["best_epoch"]} test MAE {np.abs(pv-yt).mean()*1e3:.3f} mV', flush=True)
            rec[f'H{H}'] = {'selected_lr': lr, 'selected_batch_size': bs, 'selected_lr_at_grid_edge': lr in (min(T['lrs']), max(T['lrs'])),
                            'seeds': seeds, 'trials': trials}
        np.save(out/f'{c}_idx.npy', np.array(f['test_idx']))
        json.dump(rec, open(out/f'{c}_done.json', 'w'), indent=1)
        del Fe; torch.cuda.empty_cache()
        import shutil; shutil.rmtree(HERE/'cache'/label/c)
    print(label, 'done', round(time.time()-t0), 's')

if __name__ == '__main__':
    for lab in sys.argv[1:]: run(lab)
