#!/usr/bin/env python3
"""Ultra-fast GPU-resident evaluator for Small 1/8 checkpoints (reuses eval_large_ckpt_fast.py).

Mathematically identical to eval_125.py (5 Table-7 tasks with 3 head seeds 42..44 + McMaster LOCO Ridge),
but ~10x faster (~1-2 min/ckpt vs ~23 min/ckpt) by:
  1) Loading MOMENT-1-small ONCE + FastT5 patch + in-place state_dict swap
  2) Extracting Table-7 embeddings directly into GPU float16 memory
  3) Running vectorized GPU-resident linear head tuning (fused AdamW, zero DataLoader overhead)
"""
import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pandas as pd
import torch

PRJ = Path("/mnt/workspace/jaechan_lee/project")
S = PRJ / "cpt_vs_scratch"
HERE = Path(__file__).resolve().parent
ET = S / "eval_tuned"
FE = PRJ / "final_encoder_evaluation"
LARGE_DIR = S / "large_cpt_64k"

sys.path.insert(0, str(LARGE_DIR))
sys.path.insert(0, str(ET))
sys.path.insert(0, str(FE / "scripts"))
sys.path.insert(0, str(HERE))

import eval_large_ckpt_fast as FAST  # noqa: E402
import eval_125 as E125              # noqa: E402
import fe_common as FC               # noqa: E402
import run_eval_tuned as RT          # noqa: E402
from fast_t5 import patch_t5_fast    # noqa: E402

MAIN_TASKS = ["tep", "sk_chemical", "hydraulic_system", "samyang", "coal_fired_boiler"]
MC_CELLS = ["m1000", "m448-N", "m80"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", required=True,
                    help="List of <label_prefix>:<budget> pairs, e.g. f0.125_A1_s1:1000")
    args = ap.parse_args()

    out_dir = HERE / "results"
    main_res = out_dir / "eval_main"
    mcm_emb_dir = out_dir / "mcm_emb"
    mcm_res_dir = out_dir / "mcm_res"
    for d in (main_res, mcm_emb_dir, mcm_res_dir):
        d.mkdir(parents=True, exist_ok=True)

    p_main = json.loads((ET / "protocol.json").read_text())
    p_main["size"] = "small"
    p_main["hf_revision"] = FC.REV["small"]
    seeds = p_main["head_seeds"]  # [42, 43, 44]

    # Prepare datasets ONCE
    t_prep = time.time()
    prepared = {}
    for task in MAIN_TASKS:
        prepared[task] = RT.prepare_task(task, p_main)
    W_mcm = pd.read_csv(FE / "task_data/mcmaster/units.csv")
    tj_mcm = json.load(open(FE / "task_data/mcmaster/task.json"))
    Xv_mcm, Xi_mcm = np.load(tj_mcm["Xv"]), np.load(tj_mcm["Xi"])
    A_mcm = W_mcm[["v_last", "v_mean"]].to_numpy(dtype=np.float64)
    s_mcm = W_mcm.soc_pct.to_numpy(dtype=np.float64)
    print(f"[prep] Loaded all 5 Table-7 datasets + McMaster in {time.time() - t_prep:.1f}s", flush=True)

    # Load MOMENT-1-small skeleton ONCE + FastT5
    model = RT.load_encoder({"size": "small", "hf_revision": FC.REV["small"]}, "vanilla")
    counts = patch_t5_fast(model.encoder)
    base_keys = set(model.state_dict().keys())
    base_shapes = {k: v.shape for k, v in model.state_dict().items()}
    print(f"[model] MOMENT-1-small FastT5 ready ({counts})", flush=True)

    for idx, spec in enumerate(args.specs, 1):
        prefix, b_str = spec.split(":")
        budget = int(b_str)
        label = f"{prefix}_N{budget}"
        ckpt = str(HERE / "runs" / prefix / "models" / f"model_N{budget:06d}.pth")
        assert Path(ckpt).exists(), f"Missing ckpt: {ckpt}"

        t_ckpt = time.time()
        print(f"\n=== [{idx}/{len(args.specs)}] Fast Eval: {label} ===", flush=True)
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        wanted = RT.check_encoder_state(base_keys, base_shapes, state)
        model.load_state_dict(wanted, strict=False)
        model.eval().requires_grad_(False)

        prov_main = RT.model_provenance(p_main, ckpt)
        mroot = main_res / label
        mroot.mkdir(parents=True, exist_ok=True)
        if not (mroot / "model.json").exists():
            RT.atomic_json(mroot / "model.json", {
                "label": label, "provenance": prov_main, "hostname": socket.gethostname(),
                "gpu": torch.cuda.get_device_name(0),
            })

        # A. 5 Table-7 tasks (GPU-resident)
        for task in MAIN_TASKS:
            for subtask, ds, meta, kind in prepared[task]:
                if all((mroot / f"seed_{s}" / subtask / "results.json").exists() for s in seeds):
                    print(f"  SKIP complete: {label}/{subtask}", flush=True)
                    continue
                t0 = time.time()
                gpu_splits, ext_secs, cache_bytes, bs = FAST.extract_table7_to_gpu(
                    model, ds, kind, target_bc=4096, num_workers=2
                )
                nout = meta["num_classes"] if kind == "classification" else p_main["horizons"][task]
                for hs, out, metrics in FAST.tune_and_evaluate_gpu(
                    gpu_splits, p_main, kind, subtask, nout, seeds, mroot
                ):
                    RT.atomic_json(out / "results.json", {
                        **metrics, "task": subtask, "kind": kind, "label": label,
                        "head_seed": hs, "namespace": "ds125_main", "provenance": prov_main,
                        "extract_seconds": ext_secs, "cache_bytes": cache_bytes,
                    })
                del gpu_splits
                torch.cuda.empty_cache()
                print(f"  DONE {label}/{subtask} in {time.time() - t0:.1f}s (bs={bs})", flush=True)

        # B. McMaster LOCO Ridge
        mcm_res_f = mcm_res_dir / f"{label}.json"
        mcm_emb_f = mcm_emb_dir / f"{label}.npz"
        if mcm_res_f.exists() and mcm_emb_f.exists():
            print(f"  SKIP complete: {label}/mcmaster", flush=True)
        else:
            t0 = time.time()
            emb = {}
            for ch, X in (("v", Xv_mcm), ("i", Xi_mcm)):
                for c in MC_CELLS:
                    fit = (W_mcm[f"part_fold_{c}"] == "fit").to_numpy()
                    mu, sd = float(X[fit].mean()), float(X[fit].std())
                    emb[f"{ch}_{c}"] = FC.enc_windows(model, ((X - mu) / sd).astype(np.float32))
                    emb[f"scaler_{ch}_{c}"] = np.array([mu, sd])
            FC.atomic_save(mcm_emb_f, **emb,
                           unit_id=W_mcm.window_id.to_numpy().astype(str),
                           group_id=W_mcm.cell_id.to_numpy().astype(str))
            res = E125.eval_mcmaster_ridge_exact(emb, W_mcm, A_mcm, s_mcm)
            res["label"] = label
            res["ckpt"] = ckpt
            RT.atomic_json(mcm_res_f, res)
            print(f"  DONE {label}/mcmaster MAE={res['cell_macro_mae']:.4f} in {time.time() - t0:.1f}s", flush=True)

        print(f">>> FINISHED {label} in {time.time() - t_ckpt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
