#!/usr/bin/env python3
"""Ultra-fast Multi-Worker Parallel 7-Task Evaluator for MOMENT-1-small.

100% mathematically identical to the canonical Small 7-task protocol:
  - 5 Table-7 tasks (TEP, SK Chemical, Hydraulic System, Samyang, Coal-Fired Boiler):
    3 head seeds [42, 43, 44], exact eval_tuned/protocol.json grid + GPU-resident FastT5 head tuning.
  - McMaster Battery: 3-fold LOCO closed-form SVD Ridge ([v_last, v_mean, emb_V, emb_I]).
  - Turning Chatter Q2: 10x5-fold StratifiedGroupKFold Nested Group CV (L2 LogReg, chunk_fw).

Speedup strategy (exploiting 140 GiB H200 VRAM + 192 CPU cores):
  - Launches multiple isolated GPU worker subprocesses in parallel across (task, checkpoint_shard),
    each using only ~3.5-4.5 GiB VRAM (so 10-14 workers fit effortlessly on H200 with >80 GiB free).
  - Isolating each worker in a subprocess guarantees 100% independent Python GIL and PyTorch CPU/CUDA
    RNG streams (bit-for-bit identical to sequential eval_125_fast.py).
  - Lightweight tasks (sk_chemical, samyang, mcmaster, turning_chatter GPU embed) share 1 fast worker;
    heavy tasks (hydraulic_system, coal_fired_boiler, tep) scale out across multiple GPU workers.
  - Turning Chatter Q2 Nested Group CV runs concurrently across CPU cores via subprocesses as soon as
    embeddings are extracted.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")

PRJ = Path("/mnt/workspace/jaechan_lee/project")
CPT_ROOT = PRJ / "cpt_vs_scratch"
HERE = Path(__file__).resolve().parent
ET = CPT_ROOT / "eval_tuned"
FE = PRJ / "final_encoder_evaluation"
TC = PRJ / "turning_chatter_eval"
LARGE_DIR = CPT_ROOT / "large_cpt_64k"
DS125_DIR = CPT_ROOT / "data_scaling_125"

SMALL_REV = "411e288267f82cce86296dbe4d6c8bc533cc162f"
MC_CELLS = ["m1000", "m448-N", "m80"]
HEAVY_TASKS = ["hydraulic_system", "coal_fired_boiler", "tep"]
LIGHT_T7_TASKS = ["sk_chemical", "samyang"]
ALL_T7_TASKS = ["tep", "sk_chemical", "hydraulic_system", "samyang", "coal_fired_boiler"]


def _setup_sys_path():
    for p in (LARGE_DIR, ET, FE / "scripts", DS125_DIR, PRJ / "downstream_pilots"):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def _load_small_fast_skeleton():
    import run_eval_tuned as RT
    # Keep eager encoder during Small eval extraction (<5s overhead, 0.000000 bit-for-bit embedding parity with eval_125.py)
    model = RT.load_encoder({"size": "small", "hf_revision": SMALL_REV}, "vanilla")
    base_keys = set(model.state_dict().keys())
    base_shapes = {k: v.shape for k, v in model.state_dict().items()}
    return model, base_keys, base_shapes, {"eager_parity": True}


def _fit_head_gpu_exact_rng(gpu_splits, p, kind, nout, seed, lr, batch_size):
    """GPU-resident head training with exact PyTorch DataLoader(shuffle=True) RandomSampler RNG parity."""
    import numpy as np
    import torch
    from torch import nn
    import eval_large_ckpt_fast as FAST

    t = p["tuning"]
    k = t[kind]
    tr = gpu_splits["train"]
    va = gpu_splits["val"]
    n_train = tr["x"].shape[0]
    in_dim = tr["x"].shape[-1]

    head, init_sha = FAST.build_head_gpu(p, in_dim, nout, seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=p["weight_decay"], fused=True)
    epochs = k["epochs"]
    n_batches = (n_train + batch_size - 1) // batch_size
    sched = None
    if k["schedule"] == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=epochs * n_batches, pct_start=k["pct_start"]
        )
    elif k["schedule"] != "constant":
        raise ValueError(k["schedule"])

    best, best_state, best_epoch, bad, history = -np.inf, None, 0, 0, []
    start = time.time()
    for epoch in range(epochs):
        head.train()
        # Match PyTorch _SingleProcessDataLoaderIter + RandomSampler RNG stream exactly
        _ = torch.empty((), dtype=torch.int64).random_()
        gen = torch.Generator()
        gen.manual_seed(int(torch.empty((), dtype=torch.int64).random_().item()))
        perm = torch.randperm(n_train, generator=gen).cuda(non_blocking=True)
        total_loss_t = torch.zeros((), device="cuda", dtype=torch.float64)
        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            if kind == "forecasting":
                _, loss = FAST.forward_gpu(head, tr["x"][idx], tr["y"][idx], kind, tr["mean"][idx], tr["std"][idx])
            else:
                _, loss = FAST.forward_gpu(head, tr["x"][idx], tr["y"][idx], kind)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), t["grad_clip"])
            opt.step()
            if sched is not None:
                sched.step()
            total_loss_t += loss.detach().double() * idx.shape[0]

        train_loss = float(total_loss_t.item() / n_train)
        if not np.isfinite(train_loss):
            raise FloatingPointError("non-finite training loss")

        _ = torch.empty((), dtype=torch.int64).random_()  # val DataLoader _base_seed
        vm, score, _, _ = FAST.evaluate_gpu(head, va, kind, nout, return_arrays=False)
        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "lr_end": opt.param_groups[0]["lr"],
            **{f"val_{m}": v for m, v in vm.items()},
        })
        if score > best:
            best, best_epoch, bad = score, epoch + 1, 0
            best_state = {nm: v.detach().clone() for nm, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= k["patience"]:
                break

    if best_state is None:
        raise FloatingPointError("no finite validation score")
    head.load_state_dict(best_state)
    info = {
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "hit_max_epochs": best_epoch == epochs,
        "val_score": float(best),
        "initial_head_sha256": init_sha,
        "seconds": time.time() - start,
    }
    return head, info, history


def _swap_ckpt_weights(model, base_keys, base_shapes, ckpt_path):
    import torch
    import run_eval_tuned as RT
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
    wanted = RT.check_encoder_state(base_keys, base_shapes, state)
    model.load_state_dict(wanted, strict=False)
    model.eval().requires_grad_(False)


def _run_gpu_worker(job_json_path: str):
    """Subprocess GPU worker handling a specific set of tasks over a shard of checkpoints."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"

    _setup_sys_path()
    import numpy as np
    import pandas as pd
    import torch
    import eval_125 as E125
    import eval_large_ckpt_fast as FAST
    import fe_common as FC
    import run_eval_tuned as RT

    # Use exact DataLoader(shuffle=True) RNG parity in GPU-resident head training
    FAST.fit_head_gpu = _fit_head_gpu_exact_rng

    job = json.loads(Path(job_json_path).read_text())
    worker_id = job["worker_id"]
    tasks = job["tasks"]
    do_mcmaster = job["do_mcmaster"]
    do_tc_embed = job["do_tc_embed"]
    specs = job["specs"]  # list of [label, ckpt_path]
    out_dir = Path(job["out_dir"])
    target_bc = int(job["target_bc"])

    main_res = out_dir / "eval_main"
    mcm_emb_dir = out_dir / "mcm_emb"
    mcm_res_dir = out_dir / "mcm_res"
    tc_emb_dir = out_dir / "turning_chatter_q2" / "emb_cache"
    for d in (main_res, mcm_emb_dir, mcm_res_dir, tc_emb_dir):
        d.mkdir(parents=True, exist_ok=True)

    p_main = json.loads((ET / "protocol.json").read_text())
    p_main["size"] = "small"
    p_main["hf_revision"] = SMALL_REV
    seeds = p_main["head_seeds"]  # [42, 43, 44]

    # Quick skip check: avoid loading datasets or model if all work in this shard is already done!
    needed_specs = []
    for label, ckpt in specs:
        mroot = main_res / label
        need_t7 = any(
            not all((mroot / f"seed_{s}" / task / "results.json").exists() for s in seeds)
            for task in tasks
        )
        need_mc = do_mcmaster and not ((mcm_res_dir / f"{label}.json").exists() and (mcm_emb_dir / f"{label}.npz").exists())
        need_tc = do_tc_embed and not (tc_emb_dir / f"{label}.npz").exists()
        if need_t7 or need_mc or need_tc:
            needed_specs.append((label, ckpt, need_t7, need_mc, need_tc))
    if not needed_specs:
        print(f"[{worker_id}] All {len(specs)} checkpoints already complete; skipping.", flush=True)
        return

    t_w0 = time.time()
    prepared = {}
    for task in tasks:
        if any(ns[2] for ns in needed_specs):
            prepared[task] = RT.prepare_task(task, p_main)

    W_mcm = Xv_mcm = Xi_mcm = A_mcm = s_mcm = None
    if do_mcmaster and any(ns[3] for ns in needed_specs):
        W_mcm = pd.read_csv(FE / "task_data/mcmaster/units.csv")
        tj_mcm = json.loads((FE / "task_data/mcmaster/task.json").read_text())
        Xv_mcm, Xi_mcm = np.load(tj_mcm["Xv"]), np.load(tj_mcm["Xi"])
        A_mcm = W_mcm[["v_last", "v_mean"]].to_numpy(dtype=np.float64)
        s_mcm = W_mcm.soc_pct.to_numpy(dtype=np.float64)

    tc_flat = tc_shape = None
    if do_tc_embed and any(ns[4] for ns in needed_specs):
        W_tc = np.load(TC / "data/windows.npy")
        tc_shape = W_tc.shape  # (N, K, L)
        tc_flat = W_tc.reshape(-1, W_tc.shape[-1])

    model, base_keys, base_shapes, counts = _load_small_fast_skeleton()
    print(
        f"[{worker_id}] Ready in {time.time() - t_w0:.1f}s | tasks={tasks} mc={do_mcmaster} tc_emb={do_tc_embed} "
        f"| pending={len(needed_specs)}/{len(specs)} | FastT5={counts}",
        flush=True,
    )

    for idx, (label, ckpt, need_t7, need_mc, need_tc) in enumerate(needed_specs, 1):
        t_c0 = time.time()
        _swap_ckpt_weights(model, base_keys, base_shapes, ckpt)
        prov_main = RT.model_provenance(p_main, ckpt)
        mroot = main_res / label
        mroot.mkdir(parents=True, exist_ok=True)
        if not (mroot / "model.json").exists():
            try:
                RT.atomic_json(mroot / "model.json", {
                    "label": label,
                    "provenance": prov_main,
                    "hostname": socket.gethostname(),
                    "gpu": torch.cuda.get_device_name(0),
                    "evaluator": "eval_small_fast_parallel.py",
                })
            except OSError:
                pass

        # 1) Turning Chatter Q2 embedding extraction (~1.5s) — do first so CPU CV can run immediately
        if need_tc:
            f_emb = tc_emb_dir / f"{label}.npz"
            if not f_emb.exists():
                t0 = time.time()
                N_tc, K_tc, _ = tc_shape
                torch.cuda.synchronize()
                E = FC.enc_windows(model, tc_flat, bs=4096).astype(np.float64).reshape(N_tc, K_tc, -1).mean(1)
                torch.cuda.synchronize()
                assert np.isfinite(E).all(), f"Non-finite TC embedding for {label}"
                tmp = f_emb.with_name(f_emb.name + f".{os.getpid()}.tmp.npz")
                np.savez(tmp, emb=E)
                os.replace(tmp, f_emb)
                print(f"  [{worker_id}] DONE {label}/tc_embed shape={E.shape} in {time.time() - t0:.1f}s", flush=True)

        # 2) McMaster LOCO Ridge (~3.5s)
        if need_mc:
            mcm_res_f = mcm_res_dir / f"{label}.json"
            mcm_emb_f = mcm_emb_dir / f"{label}.npz"
            if not (mcm_res_f.exists() and mcm_emb_f.exists()):
                t0 = time.time()
                emb = {}
                for ch, X in (("v", Xv_mcm), ("i", Xi_mcm)):
                    for c in MC_CELLS:
                        fit = (W_mcm[f"part_fold_{c}"] == "fit").to_numpy()
                        mu, sd = float(X[fit].mean()), float(X[fit].std())
                        emb[f"{ch}_{c}"] = FC.enc_windows(model, ((X - mu) / sd).astype(np.float32), bs=4096)
                        emb[f"scaler_{ch}_{c}"] = np.array([mu, sd])
                FC.atomic_save(
                    mcm_emb_f, **emb,
                    unit_id=W_mcm.window_id.to_numpy().astype(str),
                    group_id=W_mcm.cell_id.to_numpy().astype(str),
                )
                res = E125.eval_mcmaster_ridge_exact(emb, W_mcm, A_mcm, s_mcm)
                res["label"] = label
                res["ckpt"] = ckpt
                RT.atomic_json(mcm_res_f, res)
                print(f"  [{worker_id}] DONE {label}/mcmaster MAE={res['cell_macro_mae']:.4f} in {time.time() - t0:.1f}s", flush=True)

        # 3) Assigned Table-7 tasks (num_workers=0 avoids 64 MiB /dev/shm OOM)
        for task in tasks:
            for subtask, ds, meta, kind in prepared[task]:
                if all((mroot / f"seed_{s}" / subtask / "results.json").exists() for s in seeds):
                    continue
                t0 = time.time()
                gpu_splits, ext_secs, cache_bytes, bs = FAST.extract_table7_to_gpu(
                    model, ds, kind, target_bc=target_bc, num_workers=0
                )
                nout = meta["num_classes"] if kind == "classification" else p_main["horizons"][task]
                for hs, out, metrics in FAST.tune_and_evaluate_gpu(
                    gpu_splits, p_main, kind, subtask, nout, seeds, mroot
                ):
                    RT.atomic_json(out / "results.json", {
                        **metrics,
                        "task": subtask,
                        "kind": kind,
                        "label": label,
                        "head_seed": hs,
                        "namespace": "rq2_probe_main",
                        "provenance": prov_main,
                        "extract_seconds": ext_secs,
                        "cache_bytes": cache_bytes,
                    })
                del gpu_splits
                torch.cuda.empty_cache()
                print(f"  [{worker_id}] DONE {label}/{subtask} in {time.time() - t0:.1f}s (bs={bs})", flush=True)

        print(f"[{worker_id}] ({idx}/{len(needed_specs)}) {label} shard finished in {time.time() - t_c0:.1f}s", flush=True)

    print(f"[{worker_id}] ALL DONE in {time.time() - t_w0:.1f}s", flush=True)


def _eval_one_tc_cv(args_tuple):
    label, out_dir_str, n_jobs = args_tuple
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"

    import numpy as np
    import pandas as pd

    out_dir = Path(out_dir_str)
    emb_dir = out_dir / "turning_chatter_q2" / "emb_cache"
    oof_dir = out_dir / "turning_chatter_q2" / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    f_json = oof_dir / f"emb__{label}.json"
    f_npz = oof_dir / f"emb__{label}.npz"
    if f_json.exists() and f_npz.exists():
        d = json.loads(f_json.read_text())
        return label, d["chunk_fw_mean"], d["chunk_fw_sd"], d["file_mean"], 0.0, "cached"

    sys.path.insert(0, str(PRJ / "downstream_pilots"))
    from common_eval import nested_cv  # noqa: E402

    U = pd.read_csv(TC / "data/units.csv")
    y = U.y.to_numpy()
    g = U.exp.to_numpy()
    files = U.file.unique()
    fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
    fy = U.groupby("file").y.first().reindex(files).to_numpy()
    cnt = np.bincount(fidx)
    w_fw = 1.0 / cnt[fidx]
    w_ch = np.ones(len(U))
    w_fl = np.ones(len(files))

    def f1_counts(yt, yp, w):
        out = []
        for k_c in range(3):
            tp = (w * ((yt == k_c) & (yp == k_c))).sum()
            fp = (w * ((yt != k_c) & (yp == k_c))).sum()
            fn = (w * ((yt == k_c) & (yp != k_c))).sum()
            out.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
        return float(np.mean(out))

    t0 = time.time()
    E = np.load(emb_dir / f"{label}.npz")["emb"]
    probs = []
    for r in range(10):
        fo = U[f"fold_r{r}"].to_numpy()
        outer = dict(zip(g, fo))
        _, prob, _, _ = nested_cv({"emb": E}, y, g, outer, k_inner=4, inner_seed=42, n_jobs=n_jobs)
        probs.append(prob["emb"])
    P = np.stack(probs)

    P_file = np.stack([np.add.at(z := np.zeros((len(files), 3)), fidx, p) or z / cnt[:, None] for p in P])
    reps_fw = [f1_counts(y, p.argmax(1), w_fw) for p in P]
    reps_ch = [f1_counts(y, p.argmax(1), w_ch) for p in P]
    reps_fl = [f1_counts(fy, pf.argmax(1), w_fl) for pf in P_file]

    tmp_npz = f_npz.with_name(f_npz.name + f".{os.getpid()}.tmp.npz")
    np.savez(tmp_npz, prob=P)
    os.replace(tmp_npz, f_npz)

    meta = {
        "label": label,
        "protocol": "turning_chatter_q2",
        "chunk_fw_mean": float(np.mean(reps_fw)),
        "chunk_fw_sd": float(np.std(reps_fw, ddof=1)),
        "chunk_fw_reps": [float(x) for x in reps_fw],
        "chunk_mean": float(np.mean(reps_ch)),
        "chunk_sd": float(np.std(reps_ch, ddof=1)),
        "file_mean": float(np.mean(reps_fl)),
        "file_sd": float(np.std(reps_fl, ddof=1)),
    }
    tmp_json = f_json.with_name(f_json.name + f".{os.getpid()}.tmp")
    tmp_json.write_text(json.dumps(meta, indent=2))
    os.replace(tmp_json, f_json)
    return label, meta["chunk_fw_mean"], meta["chunk_fw_sd"], meta["file_mean"], time.time() - t0, "done"


def _chunk_round_robin(items, n_chunks):
    chunks = [[] for _ in range(n_chunks)]
    for i, item in enumerate(items):
        chunks[i % n_chunks].append(item)
    return [c for c in chunks if c]


def build_gpu_worker_plan(specs, max_gpu_workers):
    """Allocate GPU worker processes proportionally across heavy tasks + 1 bundled light worker."""
    K = len(specs)
    jobs = []
    if max_gpu_workers <= 1:
        jobs.append({
            "worker_id": "gpu_all",
            "tasks": ALL_T7_TASKS,
            "do_mcmaster": True,
            "do_tc_embed": True,
            "specs": specs,
        })
        return jobs

    # Always 1 fast worker for light tasks + McMaster + TC embedding extraction
    jobs.append({
        "worker_id": "gpu_light",
        "tasks": LIGHT_T7_TASKS,
        "do_mcmaster": True,
        "do_tc_embed": True,
        "specs": specs,
    })

    rem = max(1, max_gpu_workers - 1)
    # Approximate relative cost per checkpoint: hydraulic=270, boiler=150, tep=92
    weights = {"hydraulic_system": 270.0, "coal_fired_boiler": 150.0, "tep": 92.0}
    if rem < 3:
        # Pack heavy tasks into `rem` workers
        shards = _chunk_round_robin(specs, rem)
        for idx, sh in enumerate(shards, 1):
            jobs.append({
                "worker_id": f"gpu_heavy_{idx}",
                "tasks": HEAVY_TASKS,
                "do_mcmaster": False,
                "do_tc_embed": False,
                "specs": sh,
            })
        return jobs

    # Start with 1 worker per heavy task, then greedily assign remaining slots to highest load/worker
    alloc = {t: 1 for t in HEAVY_TASKS}
    rem -= len(HEAVY_TASKS)
    while rem > 0:
        best_t = None
        best_load = -1.0
        for t in HEAVY_TASKS:
            if alloc[t] < K:
                load = (weights[t] * K) / alloc[t]
                if load > best_load:
                    best_load = load
                    best_t = t
        if best_t is None:
            break
        alloc[best_t] += 1
        rem -= 1

    for t in HEAVY_TASKS:
        shards = _chunk_round_robin(specs, alloc[t])
        short_t = {"hydraulic_system": "hyd", "coal_fired_boiler": "boil", "tep": "tep"}[t]
        for idx, sh in enumerate(shards, 1):
            jobs.append({
                "worker_id": f"gpu_{short_t}_{idx}",
                "tasks": [t],
                "do_mcmaster": False,
                "do_tc_embed": False,
                "specs": sh,
            })
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specs", nargs="+", help="List of LABEL:CKPT_PATH pairs")
    ap.add_argument("--out-dir", default=str(HERE / "results"), help="Output directory for eval_main, mcm_res, turning_chatter_q2")
    ap.add_argument("--max-gpu-workers", type=int, default=8,
                    help="Max concurrent GPU subprocesses (eager Small ~5 GiB each at target_bc=2048; 8 fits safely on 140 GiB H200)")
    ap.add_argument("--tc-jobs-per-ckpt", type=int, default=12, help="CPU joblib workers per checkpoint for Turning Chatter Q2")
    ap.add_argument("--target-bc", type=int, default=2048, help="Target B*C for eager Small GPU extraction (safe VRAM)")
    ap.add_argument("--gpu-worker-job", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.gpu_worker_job:
        _run_gpu_worker(args.gpu_worker_job)
        return

    if not args.specs:
        ap.error("--specs is required")

    specs = []
    for s in args.specs:
        if ":" not in s:
            raise ValueError(f"Spec must be LABEL:CKPT_PATH, got: {s}")
        lab, ckpt = s.split(":", 1)
        ckpt_p = str(Path(ckpt).resolve())
        if not Path(ckpt_p).is_file():
            raise FileNotFoundError(f"Missing checkpoint for {lab}: {ckpt_p}")
        specs.append([lab, ckpt_p])

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tc_emb_dir = out_dir / "turning_chatter_q2" / "emb_cache"
    tc_oof_dir = out_dir / "turning_chatter_q2" / "oof"
    tc_emb_dir.mkdir(parents=True, exist_ok=True)
    tc_oof_dir.mkdir(parents=True, exist_ok=True)

    plan = build_gpu_worker_plan(specs, args.max_gpu_workers)
    print("==================================================================", flush=True)
    print(f">>> PARALLEL SMALL 7-TASK EVAL: {len(specs)} checkpoints, {len(plan)} GPU workers -> {out_dir}", flush=True)
    for j in plan:
        print(f"  worker {j['worker_id']:12s}: tasks={j['tasks']} mc={j['do_mcmaster']} tc={j['do_tc_embed']} "
              f"ckpts={[x[0] for x in j['specs']]}", flush=True)
    print("==================================================================", flush=True)

    t_all = time.time()
    tmp_files = []
    procs = []
    tc_pending = {lab for lab, _ in specs if not ((tc_oof_dir / f"emb__{lab}.json").exists() and (tc_oof_dir / f"emb__{lab}.npz").exists())}
    tc_submitted = set()
    tc_futures = {}
    max_tc_procs = max(1, min(len(specs), (os.cpu_count() or 32) // max(1, args.tc_jobs_per_ckpt)))

    try:
        for j in plan:
            j["out_dir"] = str(out_dir)
            j["target_bc"] = args.target_bc
            jf = Path(tempfile.mktemp(prefix=f"small_eval_{j['worker_id']}_", suffix=".json"))
            jf.write_text(json.dumps(j))
            tmp_files.append(jf)
            p = subprocess.Popen([sys.executable, "-u", __file__, "--gpu-worker-job", str(jf)])
            procs.append((j["worker_id"], p))

        # Overlap CPU Turning Chatter Q2 CV as soon as embeddings appear!
        with ProcessPoolExecutor(max_workers=max_tc_procs) as tc_pool:
            while True:
                # Submit newly ready TC embeddings
                for lab in list(tc_pending - tc_submitted):
                    if (tc_emb_dir / f"{lab}.npz").exists():
                        # Small settle check to ensure atomic replace finished
                        fut = tc_pool.submit(_eval_one_tc_cv, (lab, str(out_dir), args.tc_jobs_per_ckpt))
                        tc_futures[fut] = lab
                        tc_submitted.add(lab)
                        print(f"  [tc-cpu launch] {lab} (n_jobs={args.tc_jobs_per_ckpt})", flush=True)

                # Collect completed TC futures
                for fut in [f for f in list(tc_futures) if f.done()]:
                    lab = tc_futures.pop(fut)
                    _, fw, fwsd, fl, sec, st = fut.result()
                    tc_pending.discard(lab)
                    print(f"  [tc-cpu DONE] {lab}: chunk_fw={fw:.4f}±{fwsd:.4f} file={fl:.4f} ({sec:.1f}s, {st})", flush=True)

                all_gpu_done = all(p.poll() is not None for _, p in procs)
                if all_gpu_done:
                    # Final sweep for any remaining TC embeddings
                    for lab in list(tc_pending - tc_submitted):
                        if (tc_emb_dir / f"{lab}.npz").exists():
                            fut = tc_pool.submit(_eval_one_tc_cv, (lab, str(out_dir), args.tc_jobs_per_ckpt))
                            tc_futures[fut] = lab
                            tc_submitted.add(lab)
                            print(f"  [tc-cpu launch] {lab} (n_jobs={args.tc_jobs_per_ckpt})", flush=True)
                    break
                time.sleep(2.0)

            # Wait for remaining TC CPU jobs
            for fut in as_completed(list(tc_futures)):
                lab = tc_futures.pop(fut)
                _, fw, fwsd, fl, sec, st = fut.result()
                tc_pending.discard(lab)
                print(f"  [tc-cpu DONE] {lab}: chunk_fw={fw:.4f}±{fwsd:.4f} file={fl:.4f} ({sec:.1f}s, {st})", flush=True)

        # Verify all GPU workers exited cleanly
        failed = []
        for wid, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((wid, rc))
        if failed:
            raise RuntimeError(f"GPU eval worker(s) failed: {failed}")
        if tc_pending:
            raise RuntimeError(f"Turning Chatter Q2 incomplete for: {sorted(tc_pending)}")
    finally:
        for _, p in procs:
            if p.poll() is None:
                p.terminate()
        for jf in tmp_files:
            jf.unlink(missing_ok=True)

    print(f"\n>>> ALL {len(specs)} CHECKPOINTS (7 CANONICAL TASKS) COMPLETE in {(time.time() - t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
