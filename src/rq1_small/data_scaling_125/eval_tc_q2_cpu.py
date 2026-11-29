#!/usr/bin/env python3
"""Q2 Turning Chatter evaluation (10x5-fold StratifiedGroupKFold, Nested CV L2 LR, chunk_fw)
for ALL 36 Small 1/8 checkpoints (f0.125_A{1,2}_s{0,1,2}_N{1000..32000}).

Modes:
  --embed-gpu : Fast GPU embedding extraction (uses exact fe_common.enc_windows + run_eval_tuned.load_encoder)
  --cv-cpu    : 100% CPU-only parallel Q2 Nested Group CV across all 36 extracted embeddings (36 workers)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

PRJ = Path("/mnt/workspace/jaechan_lee/project")
DS = PRJ / "cpt_vs_scratch/data_scaling_125"
TC = PRJ / "turning_chatter_eval"
OUT = DS / "results/turning_chatter_q2"
EMB_DIR = OUT / "emb_cache"
OOF_DIR = OUT / "oof"
EMB_DIR.mkdir(parents=True, exist_ok=True)
OOF_DIR.mkdir(parents=True, exist_ok=True)

SMALL_REV = "411e288267f82cce86296dbe4d6c8bc533cc162f"
BUDGETS = [1000, 2000, 4000, 8000, 16000, 32000]
SEEDS = [0, 1, 2]
ARMS = ["A1", "A2"]


def list_jobs():
    jobs = []
    for arm in ARMS:
        for seed in SEEDS:
            for n in BUDGETS:
                lab = f"f0.125_{arm}_s{seed}_N{n}"
                ckpt = DS / f"runs/f0.125_{arm}_s{seed}/models/model_N{n:06d}.pth"
                assert ckpt.exists(), f"Missing checkpoint: {ckpt}"
                jobs.append((lab, str(ckpt)))
    return jobs


def run_embed_gpu():
    os.environ["HF_HOME"] = "/mnt/workspace/jaechan_lee/.cache/huggingface"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    sys.path.insert(0, str(PRJ / "cpt_vs_scratch/eval_tuned"))
    sys.path.insert(0, str(PRJ / "final_encoder_evaluation/scripts"))
    import run_eval_tuned as R  # noqa: E402
    import fe_common as FC      # noqa: E402

    jobs = list_jobs()
    W = np.load(TC / "data/windows.npy")
    N, K, L = W.shape
    flat = W.reshape(-1, L)

    # Build MOMENT-1-small skeleton ONCE on GPU and swap weights in-place (super fast!)
    t0 = time.time()
    model = R.load_encoder({"size": "small", "hf_revision": SMALL_REV}, "vanilla")
    base_keys = set(model.state_dict().keys())
    base_shapes = {k: v.shape for k, v in model.state_dict().items()}

    done = 0
    for idx, (lab, ckpt_path) in enumerate(jobs, 1):
        f_emb = EMB_DIR / f"{lab}.npz"
        if f_emb.exists():
            done += 1
            continue
        ts = time.time()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        wanted = R.check_encoder_state(base_keys, base_shapes, state)
        model.load_state_dict(wanted, strict=False)
        model.eval().requires_grad_(False)
        torch.cuda.synchronize()
        E = FC.enc_windows(model, flat, bs=4096).astype(np.float64).reshape(N, K, -1).mean(1)
        torch.cuda.synchronize()
        assert np.isfinite(E).all()
        tmp = f_emb.with_name(f_emb.name + f".{os.getpid()}.tmp.npz")
        np.savez(tmp, emb=E)
        os.replace(tmp, f_emb)
        done += 1
        if idx % 6 == 0 or idx == len(jobs):
            print(f"  [gpu-emb {idx:2d}/{len(jobs)}] {lab:22s} shape={E.shape} ({time.time() - ts:.2f}s)", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"[gpu-emb DONE] {done}/{len(jobs)} embeddings ready in {time.time() - t0:.1f}s", flush=True)


def _eval_one_cv(label: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    f_json = OOF_DIR / f"emb__{label}.json"
    f_npz = OOF_DIR / f"emb__{label}.npz"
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
    E = np.load(EMB_DIR / f"{label}.npz")["emb"]
    probs = []
    for r in range(10):
        fo = U[f"fold_r{r}"].to_numpy()
        outer = dict(zip(g, fo))
        _, prob, _, _ = nested_cv({"emb": E}, y, g, outer, k_inner=4, inner_seed=42, n_jobs=1)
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


def run_cv_cpu(workers: int = 36):
    jobs = list_jobs()
    t0 = time.time()
    print(f"[cv-cpu] Running Q2 Nested Group CV for {len(jobs)} checkpoints ({workers} CPU workers)...", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_eval_one_cv, lab) for lab, _ in jobs]
        done = 0
        for fut in as_completed(futs):
            lab, fw, fwsd, fl, sec, st = fut.result()
            done += 1
            parts = lab.split("_")
            rows.append({
                "label": lab,
                "arm": parts[1],
                "seed": int(parts[2][1:]),
                "N": int(parts[3][1:]),
                "chunk_fw_mean": fw,
                "chunk_fw_sd": fwsd,
                "file_mean": fl,
            })
            print(f"  [cv {done:2d}/{len(jobs)}] {lab:22s} chunk_fw={fw:.4f}±{fwsd:.4f} file={fl:.4f} ({sec:.1f}s, {st})", flush=True)

    df = pd.DataFrame(rows).sort_values(["arm", "N", "seed"]).reset_index(drop=True)
    df.to_csv(OUT / "small_0125_tc_q2_per_seed.csv", index=False)
    agg = df.groupby(["arm", "N"]).agg(
        n_seeds=("seed", "count"),
        chunk_fw_mean=("chunk_fw_mean", "mean"),
        chunk_fw_tseed_sd=("chunk_fw_mean", "std"),
        file_mean=("file_mean", "mean"),
    ).reset_index()
    agg.to_csv(OUT / "small_0125_tc_q2_grouped.csv", index=False)
    print(f"\n[cv-cpu DONE] {len(jobs)} checkpoints in {time.time() - t0:.1f}s", flush=True)
    print(agg.round(4).to_string(index=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed-gpu", action="store_true")
    ap.add_argument("--cv-cpu", action="store_true")
    ap.add_argument("--workers", type=int, default=36)
    args = ap.parse_args()
    if args.embed_gpu:
        run_embed_gpu()
    if args.cv_cpu:
        run_cv_cpu(args.workers)


if __name__ == "__main__":
    main()
