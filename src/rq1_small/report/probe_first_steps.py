#!/usr/bin/env python3
"""What changes in the public MOMENT-small during the first CPT steps (A1, seed 0)?

Uses the probe re-runs train/runs/probe/A1_s0_lr{1e-3,1e-4} (same seed and code as the main runs,
states kept at steps 25-1000). For each parameter group: relative change ||w_t - w_0|| / ||w_0||.
Swap test: start from the public weights (step 0) and copy in one group from step t, then measure
the fixed-subset validation loss (32,768 windows, eval mode); and the reverse (step t with one group
reset to step 0). Also splits the step-0 loss into masked vs visible patches. Writes probe_first_steps.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

TRAIN = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/train')
sys.path.insert(0, str(TRAIN))
import train as T                                              # noqa: E402
from data import PATCH_LEN, ValStream, WindowCache            # noqa: E402
from torch.utils.data import DataLoader                        # noqa: E402

STEPS = [25, 50, 100, 200, 500, 1000]


def group(k):
    if k.startswith('head.'): return 'head'
    if k == 'patch_embedding.mask_embedding': return 'mask_embedding'
    if k.startswith('patch_embedding.value_embedding'): return 'patch_value_embedding'
    if 'layer_norm' in k: return 'layer_norms'
    if 'relative_attention_bias' in k: return 'rel_attn_bias'
    if 'SelfAttention' in k: return 'attention'
    if 'DenseReluDense' in k: return 'ffn'
    return None                                                 # pe buffer, unused embed_tokens


@torch.no_grad()
def split_loss(model, cache, device, subset=32768, bs=2048):
    """Masked-patch MSE (training target) and visible-patch MSE, eval mode."""
    model.eval(); acc = np.zeros(5)
    for batch in DataLoader(ValStream(cache, bs, subset), batch_size=None, num_workers=0, generator=T.loader_generator()):
        x = batch['x'].to(device).unsqueeze(1); im = batch['input_mask'].to(device).long(); pm = batch['patch_mask'].to(device).float()
        w = im.unsqueeze(1).float(); n = w.sum(-1, keepdim=True).clamp(min=1.0)
        mean = (x*w).sum(-1, keepdim=True)/n; std = (((x-mean)**2*w).sum(-1, keepdim=True)/n).sqrt().clamp(min=1e-8)
        xn = (x-mean)/std*w; seq_mask = pm.repeat_interleave(PATCH_LEN, dim=1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x_enc=xn, input_mask=im, mask=seq_mask)
        sq = (out.reconstruction.float()-xn)**2
        tm = ((1-seq_mask)*im).unsqueeze(1); tv = (seq_mask*im).unsqueeze(1)
        acc += [float((sq*tm).sum()), float(tm.sum()), float((sq*tv).sum()), float(tv.sum()), float((xn**2*tm).sum())]
    return {'masked': acc[0]/acc[1], 'visible': acc[2]/acc[3], 'zero_predictor_masked': acc[4]/acc[1]}


def main():
    dev = torch.device('cuda'); cache = WindowCache()
    model = T.build_model('A1', 0).to(dev)
    w0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    keys = [k for k in w0 if group(k)]
    groups = sorted({group(k) for k in keys})
    out = {'groups': groups, 'n_params': {g: int(sum(w0[k].numel() for k in keys if group(k) == g)) for g in groups}}

    def load(sd):
        model.load_state_dict(sd)

    def vloss(sd):
        load(sd); return T.evaluate(model, cache, dev, 2048, 32768)

    # zero-predictor reference on masked points (normalized windows)
    out['step0_split'] = split_loss(model, cache, dev)
    for lr in ('1e-3', '1e-4'):
        run = TRAIN/f'runs/probe/A1_s0_lr{lr}'
        main_loss = [json.loads(l)['loss'] for l, _ in zip(open(TRAIN/f'runs/main/A1_s0_lr{lr}/logs/steps_stable.jsonl'), range(1000))]
        probe_loss = [json.loads(l)['loss'] for l in open(run/'logs/steps_stable.jsonl')][:1000]
        R = {'reproduces_main_run_max_abs_loss_diff': float(np.max(np.abs(np.array(main_loss) - np.array(probe_loss)))),
             'val_subset': {0: vloss(w0)}, 'rel_change': {}, 'swap_in': {}, 'reset_one': {}, 'split': {}}
        for t in STEPS:
            wt = torch.load(run/f'states/step_{t:06d}.pt', map_location='cpu', weights_only=False)['model']
            wt = {k: v.to(dev) for k, v in wt.items()}
            R['rel_change'][t] = {g: float(torch.sqrt(sum(((wt[k]-w0[k]).float()**2).sum() for k in keys if group(k) == g)) /
                                           torch.sqrt(sum((w0[k].float()**2).sum() for k in keys if group(k) == g))) for g in groups}
            R['val_subset'][t] = vloss(wt)
            load(wt); R['split'][t] = split_loss(model, cache, dev)
            if t in (200, 1000):
                R['swap_in'][t] = {}; R['reset_one'][t] = {}
                for g in groups + ['head+mask_embedding', 'head+mask+patch_embedding+layer_norms']:
                    gs = set(g.replace('mask+', 'mask_embedding+').replace('patch_embedding+', 'patch_value_embedding+').split('+')) if '+' in g else {g}
                    sd = {k: (wt[k] if group(k) in gs else w0[k]) for k in w0}
                    R['swap_in'][t][g] = vloss(sd)
                    sd = {k: (w0[k] if group(k) in gs else wt[k]) for k in w0}
                    R['reset_one'][t][g] = vloss(sd)
            print(lr, t, 'val', round(R['val_subset'][t], 4), {g: round(v, 4) for g, v in R['rel_change'][t].items()}, flush=True)
        out[lr] = R
        for t in (200, 1000):
            print(lr, t, 'swap-in', {g: round(v, 4) for g, v in R['swap_in'][t].items()})
            print(lr, t, 'reset  ', {g: round(v, 4) for g, v in R['reset_one'][t].items()})
        load(w0)
    print('step0 split', out['step0_split'])
    Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/report/probe_first_steps.json').write_text(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
