#!/usr/bin/env python3
"""Cross-budget comparison: CPT at budget N1 against scratch at budget N2, for every (N1, N2).

For each main-analysis task and each pair of budgets, A1(N1) - A2(N2) (seed means; + = A1 better) with
the paired block-bootstrap 95% interval of bootstrap_ci.py. The draws are regenerated in the same order
with the same seed, so the diagonal reproduces bootstrap_main.json exactly (checked). Training-seed
spread is reported separately: of the 3 x 3 (A1 seed, A2 seed) combinations, how many point the same way
as the seed-mean difference.
Summary per A1 budget: the first A2 budget whose seed mean reaches A1(N1) (point), and the first A2
budget that is no longer significantly worse than A1(N1) (interval: lower bound <= 0). Seed-0 A2 at
76.7k, 96k and 128k is added as a single-seed reference for A1 budgets A2 does not reach within 64k.
Pooled view per task kind (classification: TEP, SK Chemical, Hydraulic System; forecasting: Appliances,
Tetouan, Coal): each task's difference is divided by that task's training-seed SD of a single model score
(pooled over the three conditions and six budgets), then the three tasks are averaged. Raw metrics are not
averaged because their scales differ (SK Chemical would carry 85% of the classification average). The
95% interval of the average combines the tasks' bootstrap replicates draw by draw (draws are independent
across tasks). Each pooled cell also counts the tasks whose own interval favours A1 / A2.
Rows: A1 1e-3 (main) and A1 1e-4 (sensitivity). Writes cross_budget.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap_ci as BC                                     # noqa: E402

EXT = BC.S/'eval_tuned_ext/results/458db89212175ec7'
TASKS = ['tep', 'sk_chemical', 'hydraulic_system', 'appliances_energy', 'tetouan_power', 'coal_fired_boiler']
B = BC.B
BX = [76700, 96000, 128000]
ROWS = {'A1 1e-3': 'A1_lr1e-3', 'A1 1e-4': 'A1_lr1e-4'}


def labels_needed():
    out = {'A0': ['A0']}
    for c, pre in {**ROWS, 'A2 1e-3': 'A2_lr1e-3'}.items():
        for n in B:
            out[(c, n)] = [f'{pre}_s{s}_N{n}' for s in range(3)]
    for n in BX:
        out[('A2 1e-3', n)] = [f'A2_lr1e-3_s0_N{n}']
    return out


def main():
    p = json.loads((BC.MAIN.parent.parent/'protocol.json').read_text())
    blocks = BC.block_ids(p)                                   # same subtask order as bootstrap_ci.py
    L = labels_needed()
    rng = np.random.default_rng(BC.SEED)
    draws = {}
    point, boot, seedpt = {}, {}, {}                           # (task, cond) -> zone lists
    for subtask, (kind, blk, k) in blocks.items():
        task = 'tetouan_power' if subtask.startswith('tetouan') else subtask
        nb = blk.max() + 1
        if (task, nb) not in draws:                            # draw for every block structure, as in bootstrap_ci.py
            draws[(task, nb)] = rng.multinomial(nb, np.full(nb, 1/nb), size=BC.N_BOOT).astype(np.float64)
        if task not in TASKS:
            continue
        W = draws[(task, nb)]
        root = EXT if task == 'appliances_energy' else BC.MAIN
        for cond, labs in L.items():
            pts, bts = [], []
            for lab in labs:
                sp, sb = [], []
                for hs in (42, 43, 44):
                    pb, _ = BC.per_block(kind, blk, k, root, lab, hs, subtask)
                    sp.append(float(BC.score(kind, k, pb.sum(0)))); sb.append(BC.score(kind, k, W @ pb))
                pts.append(np.mean(sp)); bts.append(np.mean(sb, 0))
            point.setdefault((task, cond), []).append(np.mean(pts))
            boot.setdefault((task, cond), []).append(np.mean(bts, 0))
            seedpt.setdefault((task, cond), []).append(pts)
        print(f'done {subtask}', flush=True)
    point = {k: float(np.mean(v)) for k, v in point.items()}
    boot = {k: np.mean(v, 0) for k, v in boot.items()}
    seedpt = {k: np.mean(v, 0) for k, v in seedpt.items()}     # per training seed, Tetouan zones averaged

    ref = json.loads((Path(__file__).resolve().parent/'bootstrap_main.json').read_text())['comparisons']
    out = {'budgets': B, 'ext_budgets': BX, 'n_boot': BC.N_BOOT, 'matrix': {}, 'summary': {}, 'scores': {}, 'seed_sd': {}, 'pooled': {}}
    zb = {}                                                    # (row, task, i, j) -> normalized bootstrap replicates
    for t in TASKS:
        sgn = 1 if t in BC.CLS else -1
        out['scores'][t] = {f'{c[0]}|{c[1]}' if isinstance(c, tuple) else c: point[(t, c)] for c in L}
        seed_sd = float(np.sqrt(np.mean([np.var(seedpt[(t, (c, n))], ddof=1) for c in (*ROWS, 'A2 1e-3') for n in B])))
        out['seed_sd'][t] = seed_sd
        for row in ROWS:
            M = []
            for n1 in B:
                r = []
                for n2 in B + BX:
                    d = sgn * (boot[(t, (row, n1))] - boot[(t, ('A2 1e-3', n2))])
                    d0 = sgn * (point[(t, (row, n1))] - point[(t, ('A2 1e-3', n2))])
                    lo, hi = map(float, np.percentile(d, [2.5, 97.5]))
                    zb[(row, t, len(M), len(r))] = d / seed_sd
                    sd = sgn * (seedpt[(t, (row, n1))][:, None] - seedpt[(t, ('A2 1e-3', n2))][None, :])
                    r.append({'d': d0, 'lo': lo, 'hi': hi, 'agree': int((np.sign(sd) == np.sign(d0)).sum()), 'n_pairs': int(sd.size)})
                    if n1 == n2:                               # diagonal must reproduce bootstrap_main.json
                        e = next(x for x in ref[f'{row} vs A2 1e-3'][t] if x['N'] == n1)
                        assert max(abs(e['delta'] - d0), abs(e['lo'] - lo), abs(e['hi'] - hi)) < 1e-9, (t, row, n1)
                M.append(r)
            out['matrix'].setdefault(row, {})[t] = M
            summ = []
            for i, n1 in enumerate(B):
                cells = M[i][:len(B)]
                pt_ = next((B[j] for j, c in enumerate(cells) if c['d'] <= 0), None)
                ci_ = next((B[j] for j, c in enumerate(cells) if c['lo'] <= 0), None)
                ext = [n2 for j, n2 in enumerate(BX) if M[i][len(B)+j]['d'] <= 0]
                summ.append({'N1': n1, 'point': pt_, 'ci': ci_, 'ext_point': ext[0] if ext else None})
            out['summary'].setdefault(row, {})[t] = summ
    for kind, ts in [('classification', TASKS[:3]), ('forecasting', TASKS[3:])]:
        for row in ROWS:
            M = []
            for i in range(len(B)):
                r = []
                for j in range(len(B) + len(BX)):
                    z = np.mean([zb[(row, t, i, j)] for t in ts], 0)
                    z0 = float(np.mean([out['matrix'][row][t][i][j]['d'] / out['seed_sd'][t] for t in ts]))
                    lo, hi = map(float, np.percentile(z, [2.5, 97.5]))
                    cells = [out['matrix'][row][t][i][j] for t in ts]
                    r.append({'z': z0, 'lo': lo, 'hi': hi, 'n_a1': sum(c['lo'] > 0 for c in cells), 'n_a2': sum(c['hi'] < 0 for c in cells)})
                M.append(r)
            out['pooled'].setdefault(row, {})[kind] = M
    (Path(__file__).resolve().parent/'cross_budget.json').write_text(json.dumps(out, indent=1))
    print('diagonal reproduces bootstrap_main.json')
    print('training-seed SD per task:', {t: round(v, 5) for t, v in out['seed_sd'].items()})
    for kind in ('classification', 'forecasting'):
        print(f'\npooled {kind}, A1 1e-3 rows x A2 cols (z = mean of difference / seed SD; * interval excludes 0; n_a1/n_a2)')
        for i, n1 in enumerate(B):
            print(f'  A1 {n1//1000:>2}k ' + ' '.join(f"{c['z']:+5.1f}{'*' if c['lo'] > 0 or c['hi'] < 0 else ' '}{c['n_a1']}/{c['n_a2']}"
                                              for c in out['pooled']['A1 1e-3'][kind][i]))
    for row in ROWS:
        print(f'\n{row}: first A2 budget reaching A1(N1)  point / not significantly worse  [seed-0 76.7k/96k/128k if unreached]')
        for t in TASKS:
            f = lambda v: '—' if v is None else f'{v//1000}k'
            print(f'  {t:18s}' + '  '.join(f"{s['N1']//1000}k:{f(s['point'])}/{f(s['ci'])}" + (f"[{f(s['ext_point'])}]" if s['point'] is None else '')
                                         for s in out['summary'][row][t]))


if __name__ == '__main__':
    main()
