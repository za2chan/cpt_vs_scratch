"""Refresh the Small 0.125 unified CSVs in the LOCAL git clone, merging mount results (1k-32k) with the local
64k extension (FAST training). Uses the repo's collect_rq1_small_data_scaling_125() unchanged: only its PRJ is
pointed at a merged symlink view of data_scaling_125/. FAST-verify checkpoints (verify_fast/) are NOT included."""
import importlib.util, json, shutil
from pathlib import Path

CLONE = Path('/workspace/jaechan_lee_local/git/cpt_vs_scratch')
MNT = Path('/mnt/workspace/jaechan_lee/project/cpt_vs_scratch/data_scaling_125')
LOC = Path('/workspace/jaechan_lee_local/data_scaling_125')
VIEW_PRJ = Path('/workspace/jaechan_lee_local/git_view_small')
VIEW = VIEW_PRJ / 'cpt_vs_scratch/data_scaling_125'
if VIEW_PRJ.exists():
    shutil.rmtree(VIEW_PRJ)
for sub in ('results/eval_main', 'results/eval_ext', 'results/mcm_res', 'results/turning_chatter_q2/oof', 'runs'):
    (VIEW / sub).mkdir(parents=True, exist_ok=True)

def link_dir_entries(src, dst, pred=lambda p: True):
    if not src.exists():
        return
    for p in src.iterdir():
        if pred(p) and not (dst / p.name).exists():
            (dst / p.name).symlink_to(p)

for root in (MNT / 'results', LOC / 'results'):          # mount first: mount wins on duplicated labels
    link_dir_entries(root / 'eval_main', VIEW / 'results/eval_main', lambda p: p.is_dir())
    link_dir_entries(root / 'eval_ext', VIEW / 'results/eval_ext', lambda p: p.is_dir())
    link_dir_entries(root / 'mcm_res', VIEW / 'results/mcm_res', lambda p: p.suffix == '.json')
link_dir_entries(MNT / 'results/turning_chatter_q2/oof', VIEW / 'results/turning_chatter_q2/oof', lambda p: p.suffix == '.json')
for d in sorted((LOC / 'results/turning_chatter_q2').glob('f0.125_*/oof')):   # local per-run Q2 dirs
    link_dir_entries(d, VIEW / 'results/turning_chatter_q2/oof', lambda p: p.suffix == '.json')
for fn in ('summary_0125_per_task.csv', 'summary_0125_pooled_z.csv', 'val_loss_0125.csv', 'bsf_0125_vs_100.json'):
    if (MNT / 'results' / fn).exists():
        (VIEW / 'results' / fn).symlink_to(MNT / 'results' / fn)
if (MNT / 'REPORT.md').exists():
    (VIEW / 'REPORT.md').symlink_to(MNT / 'REPORT.md')

for run in sorted(set(p.name for p in (MNT / 'runs').iterdir()) | set(p.name for p in (LOC / 'runs').iterdir())):
    recs = {}
    for root in (MNT, LOC):
        vf = root / 'runs' / run / 'logs/val_full.jsonl'
        if vf.exists():
            for line in vf.read_text().splitlines():
                if line.strip():
                    r = json.loads(line); recs.setdefault((r['phase'], r['step']), r)
    if recs:
        (VIEW / 'runs' / run / 'logs').mkdir(parents=True, exist_ok=True)
        (VIEW / 'runs' / run / 'logs/val_full.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs.values()))

spec = importlib.util.spec_from_file_location('cur', CLONE / 'src/tools/collect_unified_results.py')
cur = importlib.util.module_from_spec(spec); spec.loader.exec_module(cur)
assert Path(cur.REPO).resolve() == CLONE.resolve(), cur.REPO
cur.PRJ = VIEW_PRJ
df = cur.collect_rq1_small_data_scaling_125()
print(df.groupby(['arm', 'train_seed'])['steps'].apply(lambda s: sorted(set(s))).to_string())
print(df[df.steps == 64000].groupby(['arm', 'task'])['mean'].agg(['mean', 'count']).to_string())
