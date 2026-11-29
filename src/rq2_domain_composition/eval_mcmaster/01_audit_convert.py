"""Step 1: audit + convert McMaster Tesla Model 3 2170 open drive-cycle .mat files.
Uses ONLY '<cell>/<temp>/Drive Cycles/*.mat' drive-cycle records; excludes Characterization Tests and the
CC_CV_charge files that sit in the Drive Cycles folders (charging between drive cycles, not drive cycles).
Outputs: audit/records_audit.csv, audit/files_excluded.csv, audit/duplicates.json, data/records/<record_id>.npz
Run: cu128_env/bin/python -I 01_audit_convert.py <raw_dir>"""
import hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.io as sio
HERE = Path(__file__).resolve().parent
RAW = Path(sys.argv[1]).resolve()
OUT = HERE/'data'/'records'; OUT.mkdir(parents=True, exist_ok=True)
CH = {'m80': 1, 'm448': 2, 'm448-N': 3, 'm1000': 4}
FN = re.compile(r'^(\d+)_(.+?)_(\d\d-\d\d-\d\d)_(\d\d)\.(\d\d) Tesla_(n?-?\d+C)_DriveCycles_Ch(\d)\.mat$')

def tempc(s): return int(s.replace('C', '').replace('n', '-'))

rows, excl = [], []
for f in sorted(RAW.rglob('*')):
    if not f.is_file(): continue
    rel = f.relative_to(RAW)
    if len(rel.parts) != 4 or rel.parts[2] != 'Drive Cycles' or f.suffix != '.mat':
        excl.append({'path': str(rel), 'reason': 'not a Drive Cycles .mat (characterization / docs)'}); continue
    m = FN.match(f.name)
    if not m: raise ValueError(f'unparsed name {f.name}')
    order, prof, date, hh, mm, ftemp, ch = m.groups()
    if prof == 'CC_CV_charge':
        excl.append({'path': str(rel), 'reason': 'CC_CV_charge (charging, not a drive cycle)'}); continue
    cell, dtemp = rel.parts[0], tempc(rel.parts[1])
    s = sio.loadmat(f, squeeze_me=True, struct_as_record=False)['meas']
    fields = list(s._fieldnames)
    t = np.asarray(s.Time, dtype=np.float64); v = np.asarray(s.Voltage, dtype=np.float64)
    i = np.asarray(s.Current, dtype=np.float64); bt = np.asarray(s.Battery_Temp_degC, dtype=np.float64)
    soc = np.asarray(s.SOC, dtype=np.float64); amb = np.asarray(s.Ambient_Temp_degC)
    lab = np.asarray(s.Cycle_Label).astype(str); tc = np.asarray(s.Test_Cell).astype(str)
    n = len(t); lens = {k: int(np.asarray(getattr(s, k)).size) for k in fields if k != 'TimeStamp'}
    d = np.diff(t)
    rid = f'{cell}_{dtemp:+d}C_{prof}'
    np.savez(OUT/f'{rid}.npz', time=t, voltage=v, current=i, batt_temp=bt, soc=soc)
    rows.append({
        'record_id': rid, 'cell_id': cell, 'temp_C': dtemp, 'profile': prof, 'file_order': int(order),
        'file_start_local': f'20{date[6:8]}-{date[0:2]}-{date[3:5]} {hh}:{mm}', 'path': str(rel),
        'fields': '|'.join(fields), 'n': n, 'len_mismatch_fields': ';'.join(f'{k}={l}' for k, l in lens.items() if l != n),
        'cell_field': '|'.join(np.unique(tc)), 'cell_ok': set(np.unique(tc)) == {cell} and int(ch) == CH[cell],
        'channel': int(ch), 'temp_filename_C': tempc(ftemp), 'ambient_field_unique': '|'.join(map(str, np.unique(amb))),
        'temp_ok': tempc(ftemp) == dtemp and set(np.unique(amb).tolist()) == {dtemp},
        'label_field': '|'.join(np.unique(lab)), 'label_ok': set(np.unique(lab)) == {prof},
        'time_start_s': t[0], 'time_end_s': t[-1], 'duration_s': t[-1]-t[0],
        'dt_min': d.min(), 'dt_median': np.median(d), 'dt_max': d.max(),
        'n_dt_le0_dup_or_reset': int((d <= 0).sum()), 'n_dt_gap_gt1.5': int((d > 1.5).sum()),
        'n_dt_lt0.5': int((d < 0.5).sum()), 'n_dt_offgrid_gt0.1': int((np.abs(d-1) > .1).sum()),
        'nan_time': int((~np.isfinite(t)).sum()), 'nan_voltage': int((~np.isfinite(v)).sum()),
        'nan_current': int((~np.isfinite(i)).sum()), 'v_min': np.nanmin(v), 'v_max': np.nanmax(v),
        'i_min': np.nanmin(i), 'i_max': np.nanmax(i), 'batt_temp_mean': np.nanmean(bt),
        'voltage_sha256': hashlib.sha256(v.tobytes()).hexdigest()[:16],
    })
    print(rid, n, flush=True)
A = pd.DataFrame(rows).sort_values(['cell_id', 'temp_C', 'file_order']).reset_index(drop=True)
A.to_csv(HERE/'audit'/'records_audit.csv', index=False)
pd.DataFrame(excl).to_csv(HERE/'audit'/'files_excluded.csv', index=False)

# Duplicate / overlap checks
dup = {'exact_voltage_hash_dups': A[A.voltage_sha256.duplicated(keep=False)][['record_id', 'voltage_sha256']].to_dict('records')}
ov = []  # raw Time-axis overlap within the same cell (Arbin test-time counter)
for c, g in A.groupby('cell_id'):
    g = g.sort_values('time_start_s').reset_index(drop=True)
    for a in range(len(g)):
        for b in range(a+1, len(g)):
            lo, hi = max(g.time_start_s[a], g.time_start_s[b]), min(g.time_end_s[a], g.time_end_s[b])
            if hi > lo: ov.append({'a': g.record_id[a], 'b': g.record_id[b], 'overlap_s': hi-lo})
dup['time_axis_overlaps_same_cell'] = ov
# content-level: 600-sample blocks of (V,I) with nonzero current activity hashed across all records
B = 600; seen = {}; coll = []
for r in A.record_id:
    z = np.load(OUT/f'{r}.npz'); v, i = z['voltage'], z['current']
    for k in range(0, len(v)-B+1, B):
        if np.std(i[k:k+B]) < 0.05: continue
        h = hashlib.sha1(np.round(v[k:k+B], 4).tobytes()+np.round(i[k:k+B], 3).tobytes()).hexdigest()
        if h in seen and seen[h][0] != r: coll.append({'a': seen[h], 'b': (r, k)})
        seen.setdefault(h, (r, k))
dup['content_block_collisions_across_records'] = [{'a': f'{x["a"][0]}@{x["a"][1]}', 'b': f'{x["b"][0]}@{x["b"][1]}'} for x in coll]
dup['n_blocks_hashed'] = len(seen)
# Same profile, different cells: are the current profiles identical (expected: no — different vehicle configs)?
(HERE/'audit'/'duplicates.json').write_text(json.dumps(dup, indent=1, default=str))
print('records', len(A), 'excluded', len(excl), '| exact dups', len(dup['exact_voltage_hash_dups']),
      '| time overlaps', len(ov), '| block collisions', len(coll))
print(A.groupby('cell_id').agg(n_rec=('record_id', 'size'), n=('n', 'sum')).to_string())
for col in ['cell_ok', 'temp_ok', 'label_ok']: print(col, A[col].all(), A.loc[~A[col], 'record_id'].tolist()[:10])
for col in ['n_dt_le0_dup_or_reset', 'n_dt_gap_gt1.5', 'n_dt_lt0.5', 'n_dt_offgrid_gt0.1', 'nan_time', 'nan_voltage']:
    print(col, int(A[col].sum()), A.loc[A[col] > 0, 'record_id'].tolist()[:8])
print('len mismatches', A.loc[A.len_mismatch_fields != '', ['record_id', 'n', 'len_mismatch_fields']].to_string())
print('dt range', A.dt_min.min(), A.dt_max.max(), 'V', A.v_min.min(), A.v_max.max())
