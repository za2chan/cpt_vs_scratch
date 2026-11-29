"""GPU-resident Table-7 linear probe that reuses run_eval_tuned.fit_head / evaluate / build_head unchanged.

Only data loading is replaced: run_eval_tuned.DataLoader is swapped for GPULoader, which yields the same
batch dicts from GPU tensors. Shuffling reproduces torch RandomSampler exactly (one int64 drawn from the
global torch RNG per epoch -> CPU Generator -> randperm), so the batch order matches the original
DataLoader(shuffle=True) given the same global RNG state; every iteration also consumes the
_BaseDataLoaderIter base-seed draw first, as torch 2.11 does."""
import math

import numpy as np
import torch

import run_eval_tuned as R


class GPUDataset:
    def __init__(self, arrays):
        self.a = {k: (v if torch.is_tensor(v) else torch.from_numpy(np.ascontiguousarray(v))).cuda() for k, v in arrays.items()}

    def __len__(self):
        return len(self.a["y"])


class GPULoader:
    def __init__(self, ds, batch_size=1, shuffle=False, drop_last=False, num_workers=0, **_):
        assert not drop_last
        self.ds, self.bs, self.shuffle = ds, batch_size, shuffle

    def __len__(self):
        return math.ceil(len(self.ds) / self.bs)

    def __iter__(self):
        n = len(self.ds)
        torch.empty((), dtype=torch.int64).random_()   # _BaseDataLoaderIter._base_seed draw (every iteration)
        if self.shuffle:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            g = torch.Generator(); g.manual_seed(seed)
            idx = torch.randperm(n, generator=g).cuda()
        else:
            idx = torch.arange(n, device="cuda")
        for i in range(0, n, self.bs):
            j = idx[i:i + self.bs]
            yield {k: v[j] for k, v in self.ds.a.items()}


import contextlib


@contextlib.contextmanager
def gpu_loader():
    """Swap run_eval_tuned.DataLoader only while heads are trained (feature extraction keeps the original)."""
    orig = R.DataLoader
    R.DataLoader = GPULoader
    try:
        yield
    finally:
        R.DataLoader = orig


def tune_and_fit(datasets, p, kind, nout, seeds, log=print):
    with gpu_loader():
        return _tune_and_fit(datasets, p, kind, nout, seeds, log)


def _tune_and_fit(datasets, p, kind, nout, seeds, log=print):
    """Same selection logic as run_eval_tuned.tune_and_evaluate; returns (tuning dict, {seed: (head, info, hist)})."""
    t = p["tuning"]
    grid = [(lr, bs) for lr in t["lrs"] for bs in t[kind]["batch_sizes"]]
    trials, best = [], None
    for lr, bs in grid:
        head, info, hist = R.run_trial(datasets, p, kind, nout, t["tune_seed"], lr, bs, False)
        trials.append({**info, "history": hist})
        log(f"  tune lr={lr:g} bs={bs}: " + (f"best val {info['val_score']:.6f} at epoch {info['best_epoch']}/{info['epochs_run']}"
                                             if head is not None else f"FAILED ({info['failed']})"))
        if head is not None and (best is None or info["val_score"] > best[1]["val_score"]):
            best = (head, info, hist)
    if best is None:
        raise RuntimeError("every tuning trial failed")
    lrs = t["lrs"]; sel = best[1]
    tuning = {"kind": kind, "grid": grid, "selected_lr": sel["lr"], "selected_batch_size": sel["batch_size"],
              "selected_lr_at_grid_edge": sel["lr"] in (min(lrs), max(lrs)), "trials": trials}
    heads = {}
    for seed in seeds:
        if seed == t["tune_seed"]:
            heads[seed] = best
        else:
            heads[seed] = R.fit_head(datasets, p, kind, nout, seed, sel["lr"], sel["batch_size"], False)
        log(f"  seed {seed}: best epoch {heads[seed][1]['best_epoch']} val {heads[seed][1]['val_score']:.6f}")
    return tuning, heads


@torch.no_grad()
def predict(head, x, mean, std):
    """Same math as run_eval_tuned.forward (eval mode) for forecasting."""
    head.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = head(x.float())
    return pred.float() * std + mean
