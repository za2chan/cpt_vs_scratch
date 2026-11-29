#!/usr/bin/env python3
"""Pre-pilot checks for the training code (proposal §6.8). Each subcommand prints PASS/FAIL lines.

  init         A1 equals the public weights; A2 has the same keys/shapes/buffers, different weights
  loss-equiv   masked_loss equals final_retrain_v3's MaskedMSELoss path on the same batch and mask
  compare-logs per-step window-ID and mask hashes of two runs (same seed: equal; other seed: different)
  resume       k continuous steps vs k/2 + save/resume + k/2: same data, masks, LR; parameter difference
  wsd          stable LR path is identical for 64k and 128k plans; branch points
  eval-compat  a saved model_N*.pth passes the evaluation code's checkpoint check
  leakage      no val window is byte-identical to a train window (64-bit row fingerprints)
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import train as T                                       # noqa: E402
from data import TrainStream, WindowCache               # noqa: E402
from schedule import branch_step, stable_lr             # noqa: E402

V3 = Path('/mnt/workspace/jaechan_lee/project/final_retrain_v3')
EVAL = ROOT.parent/'eval'
BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000]


def report(name, ok, detail=''):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    return ok


def cmd_init(a):
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline
    snap = snapshot_download(T.HF_REPO, revision=T.HF_REVISION, local_files_only=True)
    ref = MOMENTPipeline.from_pretrained(snap, model_kwargs={'task_name': 'reconstruction'}).state_dict()
    a1, a2 = T.build_model('A1', a.seed).state_dict(), T.build_model('A2', a.seed).state_dict()
    a2b = T.build_model('A2', a.seed).state_dict()
    a2other = T.build_model('A2', a.seed + 1).state_dict()
    ok = report('A1 == public weights', all(torch.equal(a1[k], ref[k]) for k in ref) and set(a1) == set(ref))
    ok &= report('A2 keys/shapes == A1', set(a2) == set(a1) and all(a2[k].shape == a1[k].shape for k in a1))
    m1, m2 = T.build_model('A1', a.seed), T.build_model('A2', a.seed)
    n1, n2 = sum(p.numel() for p in m1.parameters()), sum(p.numel() for p in m2.parameters())
    ok &= report('parameter count equal', n1 == n2, f'{n1:,}')
    ok &= report('all parameters trainable, gradient checkpointing off',
                 all(p.requires_grad for p in m2.parameters()) and not m2.encoder.gradient_checkpointing)
    bufs = [k for k, _ in m1.named_buffers()]
    ok &= report('A2 buffers == public buffers', all(torch.equal(a2[k], a1[k]) for k in bufs), str(bufs))
    params = [k for k, _ in m1.named_parameters()]
    same = [k for k in params if torch.equal(a1[k], a2[k])]
    ok &= report('A2 weights differ from A1 (except zero-initialized tensors)',
                 all(float(a1[k].abs().max()) == 0 for k in same), f'identical: {same}')
    ok &= report('A2 init deterministic per seed', all(torch.equal(a2[k], a2b[k]) for k in a2))
    ok &= report('A2 init differs across seeds', not all(torch.equal(a2[k], a2other[k]) for k in params))
    return ok


def cmd_loss_equiv(a):
    sys.path.insert(0, str(V3))
    from mfm.utils.masking import MaskedMSELoss, PatchMasking
    from data import input_mask, patch_mask, read_rows, short_hash
    cache = WindowCache()
    # half padded (n_observed = 500), half full windows
    padded = np.flatnonzero(cache.observed['train'] < 512)[:a.batch_size // 2]
    full = np.flatnonzero(cache.observed['train'] == 512)[:a.batch_size - len(padded)]
    idx = np.concatenate([padded, full])
    obs = cache.observed['train'][idx]
    pm_np = patch_mask(obs, np.random.default_rng(a.seed))
    batch = {'x': torch.from_numpy(read_rows(cache.windows('train'), idx)),
             'input_mask': torch.from_numpy(input_mask(obs)), 'patch_mask': torch.from_numpy(pm_np)}
    print(f'      batch: {len(padded)} padded + {len(full)} full windows, mask {short_hash(pm_np)}')
    model = T.build_model('A1', a.seed).eval()
    device = torch.device('cpu')
    ours = T.masked_loss(model, batch, device)[0].item()
    # v3 path (mfm joint_pretrain _train_step), with our patch mask substituted for its random one
    x, im, pm = batch['x'].unsqueeze(1).float(), batch['input_mask'].long(), batch['patch_mask'].float()
    w = im.unsqueeze(1).float(); n = w.sum(-1, keepdim=True).clamp(min=1.0)
    mean = (x * w).sum(-1, keepdim=True) / n
    std = (((x - mean).pow(2) * w).sum(-1, keepdim=True) / n).sqrt().clamp(min=1e-8)
    xn = (x - mean) / std
    if (im == 0).any():
        xn = xn * im.unsqueeze(1)
    sm = PatchMasking(8, 0.3).expand_mask_to_seq(pm, 512)
    lm = 1 - (1 - sm) * im
    with torch.no_grad():
        out = model(x_enc=xn, input_mask=im, mask=sm)
    v3 = MaskedMSELoss()(out.reconstruction.float(), xn.float(), lm.unsqueeze(1)).item()
    ok = report('masked_loss == v3 MaskedMSELoss path', abs(ours - v3) <= 1e-6 * max(1, abs(v3)), f'{ours:.8f} vs {v3:.8f}')
    # v3's restrict_to_observed draws masks among fully observed patches only; ours must agree on counts
    obs_patches = torch.from_numpy(input_mask(obs)).reshape(len(idx), -1, 8).min(-1).values
    ok &= report('masked patches all fully observed; 18 per padded, 19 per full window',
                 bool(((pm_np == 0) <= obs_patches.numpy().astype(bool)).all())
                 and set((pm_np[:len(padded)] == 0).sum(1)) == {18} and set((pm_np[len(padded):] == 0).sum(1)) == {19})
    return ok


def load_log(run_dir, tag):
    return [json.loads(l) for l in (Path(run_dir)/'logs'/f'steps_{tag}.jsonl').read_text().splitlines() if l]


def cmd_compare_logs(a):
    x, y = load_log(a.run_a, a.tag), load_log(a.run_b, a.tag)
    xs, ys = {r['step']: r for r in x}, {r['step']: r for r in y}
    common = sorted(set(xs) & set(ys))
    same = sum(xs[s]['idx'] == ys[s]['idx'] and xs[s]['mask'] == ys[s]['mask'] for s in common)
    if a.expect == 'equal':
        return report('identical window IDs and masks', common and same == len(common), f'{same}/{len(common)} steps')
    return report('different window IDs', common and same == 0, f'{same}/{len(common)} steps equal')


def cmd_resume(a):
    tmp = Path(tempfile.mkdtemp(prefix='resume_check_', dir=a.tmp_root))
    k = a.steps
    common = ['--arm', a.arm, '--seed', str(a.seed), '--peak-lr', str(a.peak_lr), '--batch-size', str(a.batch_size),
              '--num-workers', str(a.num_workers), '--device', a.device, '--val-every', '0', '--no-full-val', '--save-every', '0']
    try:
        T.main(['--run-dir', str(tmp/'cont'), *common, 'stable', '--until', str(k)])
        T.main(['--run-dir', str(tmp/'split'), *common, 'stable', '--until', str(k // 2)])
        T.main(['--run-dir', str(tmp/'split'), *common, 'stable', '--until', str(k)])
        c, s = load_log(tmp/'cont', 'stable'), load_log(tmp/'split', 'stable')
        ok = report('same number of logged steps', len(c) == len(s) == k, f'{len(c)} / {len(s)}')
        ok &= report('same window IDs, masks, LR per step',
                     all((p['step'], p['idx'], p['mask'], p['lr']) == (q['step'], q['idx'], q['mask'], q['lr']) for p, q in zip(c, s)))
        sc = torch.load(tmp/'cont'/'states'/f'step_{k:06d}.pt', map_location='cpu', weights_only=False)['model']
        ss = torch.load(tmp/'split'/'states'/f'step_{k:06d}.pt', map_location='cpu', weights_only=False)['model']
        diff = max(float((sc[n].float() - ss[n].float()).abs().max()) for n in sc)
        tol = 0.0 if a.device == 'cpu' else 1e-2
        ok &= report('parameters after resume', diff <= tol, f'max |diff| = {diff:.3e} (tolerance {tol:g}; GPU kernels are not bitwise deterministic)')
        diffs = [abs(p['loss'] - q['loss']) for p, q in zip(c, s)]
        first = next((p['step'] for p, d in zip(c, diffs) if d > 0), None)
        print(f'      max |loss diff| over steps = {max(diffs):.3e}; first differing step = {first}')
        return ok
    finally:
        if a.keep_dirs:
            print(f'      kept {tmp}')
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def cmd_wsd(a):
    plan64, plan128 = 64000, 128000
    path64 = [stable_lr(s, 1e-4) for s in range(branch_step(plan64))]
    path128 = [stable_lr(s, 1e-4) for s in range(branch_step(plan128))][:len(path64)]
    ok = report('stable LR path independent of max budget', path64 == path128, f'{len(path64)} steps compared')
    ok &= report('branch points', [branch_step(n) for n in BUDGETS] == [1800, 3600, 7200, 14400, 28800, 57600],
                 str([branch_step(n) for n in BUDGETS]))
    return ok


def cmd_eval_compat(a):
    sys.path.insert(0, str(EVAL))
    import run_eval
    from huggingface_hub import snapshot_download
    from momentfm import MOMENTPipeline
    snap = snapshot_download(T.HF_REPO, revision=T.HF_REVISION, local_files_only=True)
    current = MOMENTPipeline.from_pretrained(snap, model_kwargs={'task_name': 'reconstruction'}).state_dict()
    ok = True
    for path in a.models:
        state = torch.load(path, map_location='cpu', weights_only=False)['model_state_dict']
        try:
            wanted = run_eval.check_encoder_state(set(current), {k: v.shape for k, v in current.items()}, state)
            ok &= report(f'eval checkpoint check: {path}', True, f'{len(wanted)} tensors')
        except ValueError as e:
            ok &= report(f'eval checkpoint check: {path}', False, str(e))
    return ok


def fingerprints(mm, chunk=200_000):
    w = np.random.default_rng(12345).integers(1, 2**63, size=mm.shape[1], dtype=np.uint64) | np.uint64(1)
    out = np.empty(mm.shape[0], dtype=np.uint64)
    for i in range(0, mm.shape[0], chunk):
        rows = np.ascontiguousarray(mm[i:i+chunk]).view(np.uint32).astype(np.uint64)
        out[i:i+chunk] = (rows * w).sum(axis=1)          # wraps mod 2^64
    return out


def cmd_leakage(a):
    cache = WindowCache()
    tf, vf = fingerprints(cache.windows('train')), fingerprints(cache.windows('val'))
    hits = np.isin(vf, tf)
    n = int(hits.sum())
    ok = report('no val window identical to a train window', n == 0, f'{n} of {len(vf):,} val windows match')
    if n:
        vm = cache.windows('val')
        distinct = np.array([len(np.unique(vm[i])) for i in np.flatnonzero(hits)])
        print(f'      distinct values per matching window: 1 (constant) {int((distinct == 1).sum())}, '
              f'2-5 {int(((distinct > 1) & (distinct <= 5)).sum())}, 6-20 {int(((distinct > 5) & (distinct <= 20)).sum())}, '
              f'>20 {int((distinct > 20).sum())}')
        print(f'      duplicate windows inside train itself: {len(tf) - len(np.unique(tf)):,}')
    return ok


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('init'); s.add_argument('--seed', type=int, default=0)
    s = sub.add_parser('loss-equiv'); s.add_argument('--seed', type=int, default=0); s.add_argument('--batch-size', type=int, default=64)
    s = sub.add_parser('compare-logs'); s.add_argument('run_a'); s.add_argument('run_b')
    s.add_argument('--tag', default='stable'); s.add_argument('--expect', choices=['equal', 'different'], default='equal')
    s = sub.add_parser('resume')
    for k, v in [('--arm', 'A2'), ('--device', 'cuda'), ('--tmp-root', str(ROOT/'runs'))]:
        s.add_argument(k, default=v)
    for k, v in [('--seed', 0), ('--steps', 40), ('--batch-size', 256), ('--num-workers', 2)]:
        s.add_argument(k, type=int, default=v)
    s.add_argument('--peak-lr', type=float, default=1e-4)
    s.add_argument('--keep-dirs', action='store_true')
    sub.add_parser('wsd')
    s = sub.add_parser('eval-compat'); s.add_argument('models', nargs='+')
    sub.add_parser('leakage')
    args = a.parse_args()
    Path(ROOT/'runs').mkdir(exist_ok=True)
    ok = {'init': cmd_init, 'loss-equiv': cmd_loss_equiv, 'compare-logs': cmd_compare_logs, 'resume': cmd_resume,
          'wsd': cmd_wsd, 'eval-compat': cmd_eval_compat, 'leakage': cmd_leakage}[args.cmd](args)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
