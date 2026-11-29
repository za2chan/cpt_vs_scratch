#!/usr/bin/env python3
"""Seed-0 extension (A1 1e-3, A2 1e-3, A1 1e-4 at N = 64k, 76.7k, 96k, 128k): test scores and paired block-bootstrap
95% intervals vs A0 and between arms, with the blocks/draw procedure of bootstrap_ci.py
(3 head seeds averaged per model; appliances_energy from the extended-grid evaluation).
Writes ext_seed0_ci.json (sign: + = first model better)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as BC                                     # noqa: E402

EXT = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/eval_tuned_ext/results/458db89212175ec7')
TASKS = ['tep', 'sk_chemical', 'hydraulic_system', 'appliances_energy', 'tetouan_power', 'coal_fired_boiler']
NS = [64000, 76700, 96000, 128000]
LABELS = ['A0'] + [f'{a}_s0_N{n}' for a in ('A1_lr1e-3', 'A2_lr1e-3', 'A1_lr1e-4') for n in NS]
COMPS = [(f'A2_lr1e-3_s0_N{n}', 'A0') for n in NS] + [(f'A1_lr1e-3_s0_N{n}', 'A0') for n in NS] + \
        [(f'A1_lr1e-3_s0_N{n}', f'A2_lr1e-3_s0_N{n}') for n in NS] + \
        [(f'A1_lr1e-4_s0_N{n}', 'A0') for n in NS] + [(f'A1_lr1e-4_s0_N{n}', f'A2_lr1e-3_s0_N{n}') for n in NS]


def main():
    p = json.loads((BC.MAIN.parent.parent/'protocol.json').read_text())
    rng = np.random.default_rng(BC.SEED)
    out = {'point': {}, 'ci': {}}
    for task in TASKS:
        root = EXT if task == 'appliances_energy' else BC.MAIN
        subs = []
        for subtask, ds, meta, kind in BC.E.prepare_task(task, p):
            test = ds['test']
            if kind == 'classification':
                _, blk = np.unique(np.array([g for g, _ in test._index]), return_inverse=True); k = meta['num_classes']
            else:
                st = np.asarray(test.starts); blk = (st - st.min()) // test.horizon; k = test.horizon
            subs.append((subtask, kind, blk, k))
        nb = subs[0][2].max() + 1
        W = rng.multinomial(nb, np.full(nb, 1/nb), size=BC.N_BOOT).astype(float)
        sgn = 1 if subs[0][1] == 'classification' else -1
        pt, bt = {}, {}
        for lab in LABELS:
            ps, bs = [], []
            for subtask, kind, blk, k in subs:
                pp, bb = [], []
                for hs in (42, 43, 44):
                    pb, _ = BC.per_block(kind, blk, k, root, lab, hs, subtask)
                    pp.append(BC.score(kind, k, pb.sum(0))); bb.append(BC.score(kind, k, W @ pb))
                ps.append(np.mean(pp)); bs.append(np.mean(bb, 0))
            pt[lab] = float(np.mean(ps)); bt[lab] = np.mean(bs, 0)
        out['point'][task] = pt
        out['ci'][task] = {f'{a}|{b}': [sgn*(pt[a]-pt[b]), *map(float, np.percentile(sgn*(bt[a]-bt[b]), [2.5, 97.5]))] for a, b in COMPS}
        print(task, {k: round(v, 4) for k, v in pt.items()}, flush=True)
        print('   ', {k: [round(x, 4) for x in v] for k, v in out['ci'][task].items()}, flush=True)
    (Path(__file__).resolve().parent/'ext_seed0_ci.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
