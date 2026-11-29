#!/usr/bin/env python3
"""Block-bootstrap CI of (model MSE - persistence MSE) for forecasting tasks, per condition and budget.
Uses the same blocks, draws and model averaging as bootstrap_ci.py; appliances_energy from the
extended-grid re-evaluation. Writes naive_vs_models_fc_ci.json (negative = model better)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as BC                                     # noqa: E402

EXT = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/eval_tuned_ext/results/458db89212175ec7')


def main():
    p = json.loads((BC.MAIN.parent.parent/'protocol.json').read_text())
    labels = {k: v for k, v in BC.labels().items() if k not in ('v3_small', 'R')}
    rng = np.random.default_rng(BC.SEED)
    out = {}
    for task in BC.FC:
        root = EXT if task in BC.EXT_TASKS else BC.MAIN
        zones = []
        for subtask, ds, meta, kind in BC.E.prepare_task(task, p):
            test = ds['test']; h = test.horizon; st = np.asarray(test.starts)
            blk = (st - st.min()) // h; nb = blk.max() + 1
            y = np.stack([test.values[t:t+h] for t in st]).astype(np.float64)
            last = np.array([test.values[t-1] for t in st], float)
            sq = ((y - last[:, None])**2).sum(1)
            naive = np.stack([np.bincount(blk, weights=sq, minlength=nb), np.bincount(blk, weights=np.full(len(y), h, float), minlength=nb)], 1)
            zones.append((subtask, blk, nb, naive))
        W = rng.multinomial(zones[0][2], np.full(zones[0][2], 1/zones[0][2]), size=BC.N_BOOT).astype(float)
        nb_boot = np.mean([BC.score('fc', 0, W @ z[3]) for z in zones], 0)
        res = {'naive': float(np.mean([z[3][:, 0].sum()/z[3][:, 1].sum() for z in zones])), 'source': root.name}
        for c, labs in labels.items():
            b = np.mean([np.mean([BC.score('fc', 0, W @ BC.per_block('forecasting', blk, 0, root, l, hs, sub)[0])
                                  for l in labs for hs in (42, 43, 44)], 0) for sub, blk, nb, _ in zones], 0)
            d = b - nb_boot
            res[str(c)] = [float(np.mean(b)), *map(float, np.percentile(d, [2.5, 97.5]))]
        out[task] = res
        keys = [k for k in res if k not in ('naive', 'source')]
        print(f"{task}: naive {res['naive']:.4f}; sig better {sum(res[k][2] < 0 for k in keys)}/{len(keys)}, sig worse {sum(res[k][1] > 0 for k in keys)}/{len(keys)}")
    (Path(__file__).resolve().parent/'naive_vs_models_fc_ci.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
