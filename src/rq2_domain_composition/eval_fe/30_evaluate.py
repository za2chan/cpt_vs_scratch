"""evaluate_paderborn / evaluate_cnc_milling / evaluate_mcmaster_tesla for one or more encoder checkpoints (CPU only).
Usage: python 30_evaluate.py ENCODER_KEY [...] [--tasks paderborn,cnc,mcmaster]
Reads embedding_cache/<task>/<key>.npz, writes results/final_encoder_evaluation/per_encoder/<key>/<task>/
  predictions.parquet, per_fold_metrics.csv, per_group_metrics.csv, summary.csv, tuning.json
Primary feature sets (fixed by the protocol, identical for every encoder):
  paderborn  'moment'          = file-mean embedding (d)
  cnc        'moment'          = concat of 8 channel means (8d);  'elapsed_cycle_plus_moment' = [cycle] + w*[moment], w by inner CV
  mcmaster   'moment'          = [v_last, v_mean, V-emb, I-emb]   (AVIcat)"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
import fe_heads as H

ap = argparse.ArgumentParser(); ap.add_argument('encoders', nargs='+'); ap.add_argument('--tasks', default='paderborn,cnc,mcmaster')
args = ap.parse_args()
for ek in args.encoders:
    for task in args.tasks.split(','):
        cj = json.load(open(CACHE / task / f'{ek}.json')); Z = np.load(CACHE / task / f'{ek}.npz')
        out = RES / 'per_encoder' / ek / task; out.mkdir(parents=True, exist_ok=True)
        if task == 'paderborn':
            U = pd.read_csv(DATA / 'paderborn/units.csv'); assert (Z['unit_id'] == U.file_idx.to_numpy()).all()
            P, PF, PG, S, T = H.paderborn({'moment': Z['emb']}, U)
        elif task == 'cnc':
            U = pd.read_csv(DATA / 'cnc/units.csv'); assert (Z['unit_id'] == U.ExperimentIndex.to_numpy().astype(str)).all()
            mm = Z['emb'].reshape(len(U), -1); cyc = U[['cycle_index']].to_numpy(float)
            specs = {'moment': [((mm,), (1.0,))],
                     'elapsed_cycle_plus_moment': [((cyc, mm), (1.0, w)) for w in H.CNC_WS]}
            (P, PG, S), T = H.cnc(specs, U)
            T = [{'model': n, 'fold': f, **v} for (n, f), v in T.items()]
            PF = P.groupby(['model', 'fold']).apply(lambda d: pd.Series({'tool_id': d.tool_id.iloc[0], 'mae': np.abs(d.pred - d.y).mean(),
                                                                          'bias': (d.pred - d.y).mean()}), include_groups=False).reset_index()
        else:
            W = pd.read_csv(DATA / 'mcmaster/units.csv'); assert (Z['unit_id'] == W.window_id.to_numpy().astype(str)).all()
            A = W[['v_last', 'v_mean']].to_numpy()
            P, PG, S, T = H.mcmaster(lambda n, c: np.hstack([A, Z[f'v_{c}'].astype(np.float64), Z[f'i_{c}'].astype(np.float64)]), W, ['moment'])
            PF = PG.copy()   # LOCO: fold == cell
        for d in (P, PF, PG, S): d.insert(0, 'encoder_key', ek)
        P.to_parquet(out / 'predictions.parquet', index=False); PF.to_csv(out / 'per_fold_metrics.csv', index=False)
        PG.to_csv(out / 'per_group_metrics.csv', index=False); S.to_csv(out / 'summary.csv', index=False)
        atomic_json(out / 'tuning.json', {'cache_key': cj['key'], 'tuning': T})
        print(ek, task, S.drop(columns=[c for c in S.columns if c in ('confusion',)]).round(4).to_dict('records'), flush=True)
