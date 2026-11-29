"""validate_existing_pilot_reproduction (criteria fixed before running).
New code (20_embed.py + fe_heads.py) with the pilots' encoder (public MOMENT-1-base, PILOT_BASE_PUBLIC) must reproduce the pilots.
Level 1  embeddings: new cache vs pilot cache, same units. PASS if max|diff| <= 1e-3 and min cosine >= 0.99999.
Level 2  heads on the PILOT embeddings (isolates head code): headline metric |diff| <= 1e-9 vs pilot result files.
Level 3  end to end (new embeddings -> new heads): PASS if |diff| <= 0.005 BA (Paderborn), <= 0.001 r-MAE (CNC), <= 0.02 pp (McMaster).
Pilot references: Paderborn moment_C pooled BA (paderborn/results/summary.csv); CNC r moment_mean / cycle_index tool-macro MAE
(followup_rul/results/summary.csv) and cycle+moment_w two-block (cycle_plus_moment_summary.csv, level 2 only: the final protocol
uses the mean block only); McMaster AVIcat_moment_base_public and A_voltage cell-mean MAE (soc4_pilot/results/regression)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent)); from fe_common import *  # noqa
import fe_heads as H
PIL = PRJ / 'downstream_pilots'; SOC = PRJ / 'battery_mcmaster/soc4_pilot'
EK = 'PILOT_BASE_PUBLIC'; rep = {'level1': {}, 'level2': {}, 'level3': {}}


def cmp(a, b):
    a, b = np.asarray(a, np.float64).reshape(len(a), -1), np.asarray(b, np.float64).reshape(len(b), -1)
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    r = {'max_abs_diff': float(np.abs(a - b).max()), 'mean_abs_diff': float(np.abs(a - b).mean()), 'min_cosine': float(cos.min()), 'mean_abs': float(np.abs(b).mean())}
    r['pass'] = r['max_abs_diff'] <= 1e-3 and r['min_cosine'] >= 0.99999; return r


def chk(level, name, new, ref, tol):
    rep[level][name] = {'new': float(new), 'pilot': float(ref), 'abs_diff': float(abs(new - ref)), 'tol': tol, 'pass': bool(abs(new - ref) <= tol)}
    print(level, name, rep[level][name], flush=True)


tasks = [t for t in ['paderborn', 'mcmaster', 'cnc'] if (CACHE / t / f'{EK}.npz').exists()]
print('available', tasks)
# ---------------- Paderborn ----------------
if 'paderborn' in tasks:
    U = pd.read_csv(DATA / 'paderborn/units.csv'); E = np.load(CACHE / f'paderborn/{EK}.npz')['emb']; Epil = np.load(PIL / 'paderborn/data/emb_C.npy')
    rep['level1']['paderborn'] = cmp(E, Epil); print('L1 paderborn', rep['level1']['paderborn'])
    ref = pd.read_csv(PIL / 'paderborn/results/summary.csv').set_index('model').loc['moment_C', 'bal_acc']
    for lvl, X in (('level2', Epil), ('level3', E)):
        P, PF, PG, S, T = H.paderborn({'moment': X}, U)
        chk(lvl, 'paderborn_moment_C_BA', S.balanced_accuracy.iloc[0], ref, 1e-9 if lvl == 'level2' else 0.005)
        pp = pd.read_csv(PIL / 'paderborn/results/predictions.csv')
        rep[lvl]['paderborn_pred_agreement'] = float(np.mean(P.pred.to_numpy() == pp.pred_moment_C.to_numpy()))
# ---------------- McMaster ----------------
if 'mcmaster' in tasks:
    W = pd.read_csv(DATA / 'mcmaster/units.csv'); Z = np.load(CACHE / f'mcmaster/{EK}.npz')
    rep['level1']['mcmaster'] = {f'{ch}_{c}': cmp(Z[f'{ch}_{c}'], np.load(SOC / f'data/emb_moment_base_public_{ch}_{c}.npy')) for ch in 'vi' for c in H.MC_CELLS}
    print('L1 mcmaster', {k: (v['max_abs_diff'], v['pass']) for k, v in rep['level1']['mcmaster'].items()})
    ref = pd.read_csv(SOC / 'results/regression/summary_mae_pp.csv').set_index('model')['mean_3cells']
    A = W[['v_last', 'v_mean']].to_numpy()
    for lvl, src in (('level2', lambda ch, c: np.load(SOC / f'data/emb_moment_base_public_{ch}_{c}.npy')), ('level3', lambda ch, c: Z[f'{ch}_{c}'])):
        def ff(n, c, src=src):
            return A if n == 'A_voltage' else np.hstack([A, src('v', c).astype(np.float64), src('i', c).astype(np.float64)])
        PP, PG, S, T = H.mcmaster(ff, W, ['A_voltage', 'AVIcat'])
        S = S.set_index('model')
        chk(lvl, 'mcmaster_A_voltage_MAE', S.cell_macro_mae['A_voltage'], ref['A_voltage'], 1e-9 if lvl == 'level2' else 0.02)
        chk(lvl, 'mcmaster_AVIcat_MAE', S.cell_macro_mae['AVIcat'], ref['AVIcat_moment_base_public'], 1e-9 if lvl == 'level2' else 0.02)
# ---------------- CNC ----------------
U = pd.read_csv(DATA / 'cnc/units.csv'); y = U.CycleToFailureNormalized.to_numpy(float)
M = pd.read_csv('/mnt/workspace/jaechan_lee/data/cnc_milling_2025/metadata_from_xlsx.csv'); keep = (M.ToolIndex != 11).to_numpy()
V = np.load(PIL / 'cnc_milling/followup/data/emb_var_A25.npy')[keep].astype(np.float64)
mm, ms = V[:, :, 0].reshape(len(V), -1), V.reshape(len(V), -1); cyc = U[['cycle_index']].to_numpy(float)
r1 = pd.read_csv(PIL / 'cnc_milling/followup_rul/results/summary.csv'); r1 = r1[r1.target == 'r'].set_index('model').tool_macro_MAE
r2 = pd.read_csv(PIL / 'cnc_milling/followup_rul/results/cycle_plus_moment_summary.csv'); r2 = r2[r2.target == 'r'].set_index('model').tool_macro_MAE
two_block = [((cyc, None), (1.0, 0.0))] + [((cyc, b), (1.0, w)) for w in H.CNC_WS[1:] for b in (mm, ms)]
_, _, S = H.cnc({'moment_mean': [((mm,), (1.0,))], 'cycle_index': [((cyc,), (1.0,))], 'cycle+moment_w_twoblock': two_block}, U)[0]
S = S.set_index('model')
chk('level2', 'cnc_moment_mean_rMAE', S.tool_macro_mae['moment_mean'], r1['moment_mean'], 1e-9)
chk('level2', 'cnc_cycle_index_rMAE', S.tool_macro_mae['cycle_index'], r1['cycle_index'], 1e-9)
chk('level2', 'cnc_cycle+moment_w_rMAE(two-block pilot setting)', S.tool_macro_mae['cycle+moment_w_twoblock'], r2['cycle+moment_w'], 1e-9)
if 'cnc' in tasks:
    E = np.load(CACHE / f'cnc/{EK}.npz')['emb']; ref = np.load(PIL / 'cnc_milling/data/emb_cycles.npy')[keep]
    rep['level1']['cnc'] = cmp(E, ref); print('L1 cnc', rep['level1']['cnc'])
    _, _, S3 = H.cnc({'moment_mean': [((E.reshape(len(E), -1),), (1.0,))]}, U)[0]
    chk('level3', 'cnc_moment_mean_rMAE', S3.tool_macro_mae.iloc[0], r1['moment_mean'], 0.001)
rep['all_pass'] = bool(all(v['pass'] for lv in rep.values() if isinstance(lv, dict) for v in lv.values() if isinstance(v, dict) and 'pass' in v)
                       and all(x['pass'] for x in rep['level1'].get('mcmaster', {}).values()))
rep['tasks_with_new_embeddings'] = tasks
RES.mkdir(parents=True, exist_ok=True); atomic_json(RES / 'pilot_reproduction.json', rep); print('ALL PASS' if rep['all_pass'] else 'NOT ALL PASS', tasks)
