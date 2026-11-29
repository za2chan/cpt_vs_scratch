#!/usr/bin/env python3
"""Check that the GPU-resident probe (probe_lib) reproduces the stored final_retrain_v3_eval Table-7 results.
Re-extracts <task> features for vanilla_large with run_eval_tuned.ensure_cache (own cache dir), runs the
tuning + 5 head seeds with probe_lib, and compares the selected config and per-seed test MSE / macro-F1."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RES, V3E, ENCODERS, HEAD_SEEDS, atomic_json, load_protocol  # noqa: E402
import run_eval_tuned as R  # noqa: E402
import probe_lib as PL  # noqa: E402

task = sys.argv[1] if len(sys.argv) > 1 else "samyang"
label = sys.argv[2] if len(sys.argv) > 2 else "vanilla_large"
p = load_protocol()
(subtask, ds, meta, kind), = R.prepare_task(task, p)
prov = R.model_provenance(p, ENCODERS[label])
cache_root = DATA / "repro_cache"
cache, info = R.ensure_cache(subtask, ds, meta, kind, p, label, prov, cache_root)
D = {s: PL.GPUDataset({f.stem: np.load(f) for f in (cache / s).glob("*.npy")}) for s in R.SPLITS}
nout = meta["num_classes"] if kind == "classification" else D["train"].a["y"].shape[-1]
tuning, heads = PL.tune_and_fit(D, p, kind, nout, HEAD_SEEDS)
ref_t = json.loads((V3E / f"results/eval_tuned/{label}/tuning/{subtask}/tuning.json").read_text())
out = {"task": subtask, "label": label, "selected": [tuning["selected_lr"], tuning["selected_batch_size"]],
       "ref_selected": [ref_t["selected_lr"], ref_t["selected_batch_size"]], "seeds": {}}
tl = PL.GPULoader(D["test"], batch_size=256, shuffle=False)
key = "macro_f1" if kind == "classification" else "mse"
for s, (head, info_, _) in heads.items():
    m, _, pred, y = R.evaluate(head, tl, kind, nout)
    ref = json.loads((V3E / f"results/eval_tuned/{label}/seed_{s}/{subtask}/results.json").read_text())
    out["seeds"][s] = {"this": m[key], "stored": ref[key], "this_best_epoch": info_["best_epoch"], "stored_best_epoch": ref["head_best_epoch"]}
    print(s, out["seeds"][s], flush=True)
vals = np.array([[v["this"], v["stored"]] for v in out["seeds"].values()])
out["mean_this"], out["mean_stored"] = float(vals[:, 0].mean()), float(vals[:, 1].mean())
out["max_abs_diff"] = float(np.abs(vals[:, 0] - vals[:, 1]).max())
atomic_json(RES / f"probe_repro_check_{subtask}_{label}.json", out)
print(json.dumps({k: v for k, v in out.items() if k != "seeds"}))
shutil.rmtree(cache)
