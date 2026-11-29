"""Fixed assignment of the 70 trained checkpoints to 3 servers (ZERO_* already done on server01).
Whole corpora per server (CPT and Scratch of a corpus on the same server); RMB split by budget. RM_CPT@N016000 -> server02 (written there)."""
import sys
B = ['N001000', 'N002000', 'N004000', 'N008000', 'N016000']
def fam(c): return [f'{c}_{i}@{b}' for i in ('CPT', 'Scratch') for b in B]
SH = {1: fam('R') + fam('M') + [f'RMB_CPT@{b}' for b in B[:3]],
      2: fam('B') + fam('RM') + [f'RMB_CPT@{b}' for b in B[3:]] + [f'RMB_Scratch@{B[0]}'],
      3: fam('RB') + fam('MB') + [f'RMB_Scratch@{b}' for b in B[1:]]}
SH[2] = [k for k in SH[2] if k != 'RM_CPT@N016000'] + ['RM_CPT@N016000']   # last: if it fails, nothing else is lost
assert sorted(sum(SH.values(), [])) == sorted(set(sum(SH.values(), []))) and len(sum(SH.values(), [])) == 70
# 2026-11-14 Scratch extension (config/encoder_manifest_scr_ext.csv), 2 servers x 7 checkpoints
EXT = {4: [f'{c}_Scratch@{b}' for c in ('R', 'M', 'RM') for b in ('N032000', 'N064000')] + ['RMB_Scratch@N032000'],
       5: [f'{c}_Scratch@{b}' for c in ('B', 'RB', 'MB') for b in ('N032000', 'N064000')] + ['RMB_Scratch@N064000']}
assert len(set(EXT[4] + EXT[5])) == 14
# 2026-11-17 RMB LR probe (config/encoder_manifest_lr_probe.csv), one server x 9 checkpoints
EXT[6] = [f'RMB_{f}@{b}' for f in ('CPT_lr3e-4', 'Scratch_lr3e-4', 'CPT_lr1e-4') for b in B[:3]]
if __name__ == '__main__':
    s, n = int(sys.argv[1]), int(sys.argv[2])   # shard, chunk size
    keys = SH[s] if s in SH else EXT[s]
    for i in range(0, len(keys), n): print(' '.join(keys[i:i + n]))
