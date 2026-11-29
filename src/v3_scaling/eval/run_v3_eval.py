#!/usr/bin/env python3
"""Evaluate final_retrain_v3 (small, base, large) vs public MOMENT-1-{small,base,large}
on the 7 downstream tasks:
  - 6 eval_tuned tasks (Table 7 Linear Head protocol, 5 head seeds 42..46):
      tep, sk_chemical, hydraulic_system, samyang, coal_fired_boiler, tetouan_power (3 zones)
  - 1 turning_chatter task (Q2 nested_cv L2 LogisticRegression protocol, 10 CV repeats)

Imports protocol functions directly from cpt_vs_scratch/eval_tuned/run_eval_tuned.py
and downstream_pilots/common_eval.py without modifying existing directories.
"""
import argparse
import json
import os
import shutil
import socket
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")

PRJ = Path("/mnt/workspace/jaechan_lee/project")
EVAL_ROOT = PRJ / "final_retrain_v3_eval"
RES_ROOT = EVAL_ROOT / "results"
CACHE_ROOT = EVAL_ROOT / "cache"

sys.path.insert(0, str(PRJ / "cpt_vs_scratch/eval_tuned"))
sys.path.insert(0, str(PRJ / "downstream_pilots"))
sys.path.insert(0, str(PRJ / "final_encoder_evaluation/scripts"))

import numpy as np
import pandas as pd
import torch

import run_eval_tuned as R  # noqa: E402
from common_eval import nested_cv  # noqa: E402
import fe_heads as H  # noqa: E402

HF_REVISIONS = {
    "large": "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc",
    "base": "5e44b0ea26376a176360f87831124e018f876d96",
    "small": "411e288267f82cce86296dbe4d6c8bc533cc162f",
}

V3_CKPTS = {
    "large": str(PRJ / "final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_large/checkpoint_moment_joint_final.pth"),
    "base": str(PRJ / "final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_base/checkpoint_moment_joint_final.pth"),
    "small": str(PRJ / "final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_small/checkpoint_moment_joint_final.pth"),
}

ENCODERS = [
    ("vanilla_large", "large", "vanilla"),
    ("v3_large", "large", V3_CKPTS["large"]),
    ("vanilla_base", "base", "vanilla"),
    ("v3_base", "base", V3_CKPTS["base"]),
    ("vanilla_small", "small", "vanilla"),
    ("v3_small", "small", V3_CKPTS["small"]),
]

EVAL_TUNED_TASKS = [
    "tep",
    "sk_chemical",
    "hydraulic_system",
    "samyang",
    "coal_fired_boiler",
]

HEAD_SEEDS = [42, 43, 44, 45, 46]


def load_protocol(size: str) -> dict:
    p = json.loads((PRJ / "cpt_vs_scratch/eval_tuned/protocol.json").read_text())
    p["size"] = size
    p["hf_revision"] = HF_REVISIONS[size]
    p["head_seeds"] = list(HEAD_SEEDS)
    return p


@torch.inference_mode()
def enc_windows_tc(model, W: np.ndarray, bs: int = 1024) -> np.ndarray:
    """Identical to fe_common.enc_windows: [N, 512] float32 -> [N, d] float16."""
    out = []
    for i in range(0, len(W), bs):
        x = torch.from_numpy(np.ascontiguousarray(W[i : i + bs], dtype=np.float32)).cuda()[:, None, :]
        mask = torch.ones(len(x), 512, dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e, _, _ = R._run_frozen_encoder(model, x, mask, task="classification")
        f = e.float().mean(dim=2).permute(0, 2, 1).flatten(1).cpu().numpy().astype("float16")
        if not np.isfinite(f).all():
            raise ValueError("Non-finite turning_chatter embedding")
        out.append(f)
    return np.concatenate(out)


def f1_counts(y_true, y_pred, w):
    out = []
    for k in range(3):
        tp = (w * ((y_true == k) & (y_pred == k))).sum()
        fp = (w * ((y_true != k) & (y_pred == k))).sum()
        fn = (w * ((y_true == k) & (y_pred != k))).sum()
        out.append(2 * tp / max(2 * tp + fp + fn, 1e-12) if (2 * tp + fp + fn) > 0 else 0.0)
    return float(np.mean(out))


def eval_turning_chatter_q2(label: str, size: str, checkpoint: str, n_jobs: int = 16):
    tc_dir = PRJ / "turning_chatter_eval"
    out_dir = RES_ROOT / "turning_chatter"
    emb_dir = out_dir / "emb_cache"
    oof_dir = out_dir / "oof"
    emb_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)

    f_oof = oof_dir / f"emb__{label}.npz"
    f_meta = oof_dir / f"emb__{label}.json"
    if f_oof.exists() and f_meta.exists():
        print(f"SKIP complete turning_chatter Q2: {label}", flush=True)
        return

    p = load_protocol(size)
    prov = R.model_provenance(p, checkpoint)
    tj = json.loads((tc_dir / "data/task.json").read_text())

    f_emb = emb_dir / f"{label}.npz"
    f_emb_json = emb_dir / f"{label}.json"
    if f_emb.exists() and f_emb_json.exists():
        emb_info = json.loads(f_emb_json.read_text())
        if emb_info.get("provenance") == prov and emb_info.get("windows_sha256") == tj["windows_sha256"]:
            E = np.load(f_emb)["emb"]
            ext_sec = emb_info["seconds"]
        else:
            raise ValueError(f"turning_chatter embedding cache mismatch for {label}")
    else:
        W = np.load(tc_dir / "data/windows.npy")
        N, K, L = W.shape
        flat = W.reshape(-1, L)
        model = R.load_encoder(p, checkpoint)
        torch.cuda.synchronize()
        t0 = time.time()
        bs = 1024 if size == "large" else 2048
        E = enc_windows_tc(model, flat, bs=bs).astype(np.float64).reshape(N, K, -1).mean(1)
        torch.cuda.synchronize()
        ext_sec = time.time() - t0
        assert np.isfinite(E).all()
        del model
        torch.cuda.empty_cache()
        tmp = f_emb.with_name(f_emb.name + ".tmp.npz")
        np.savez(tmp, emb=E)
        os.replace(tmp, f_emb)
        R.atomic_json(
            f_emb_json,
            {
                "label": label,
                "size": size,
                "provenance": prov,
                "windows_sha256": tj["windows_sha256"],
                "shape": list(E.shape),
                "seconds": ext_sec,
                "gpu": torch.cuda.get_device_name(0),
            },
        )
        print(f"  [turning_chatter] extracted {label}: {E.shape} in {ext_sec:.1f}s", flush=True)

    U = pd.read_csv(tc_dir / "data/units.csv")
    y = U.y.to_numpy()
    g = U.exp.to_numpy()
    files = U.file.unique()
    fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
    fy = U.groupby("file").y.first().reindex(files).to_numpy()
    cnt = np.bincount(fidx)
    w_chunk_fw = 1.0 / cnt[fidx]
    w_chunk = np.ones(len(U))
    w_file = np.ones(len(files))

    t0 = time.time()
    probs = []
    tuning_recs = []
    for r in range(10):
        fo = U[f"fold_r{r}"].to_numpy()
        outer = dict(zip(g, fo))
        assert all(len(set(fo[g == e])) == 1 for e in np.unique(g))
        _, prob, sel, _ = nested_cv({"emb": E}, y, g, outer, k_inner=4, inner_seed=42, n_jobs=n_jobs)
        probs.append(prob["emb"])
        tuning_recs.append(
            {str(f): {k: v for k, v in sel[("emb", f)].items() if k != "inner_curve"} for f in range(5)}
        )
    eval_sec = time.time() - t0

    P = np.stack(probs)
    tmp = f_oof.with_name(f_oof.name + ".tmp.npz")
    np.savez(tmp, prob=P)
    os.replace(tmp, f_oof)

    P_file = np.stack([np.add.at(z := np.zeros((len(files), 3)), fidx, p_r) or z / cnt[:, None] for p_r in P])
    reps_fw = [f1_counts(y, p_r.argmax(1), w_chunk_fw) for p_r in P]
    reps_ch = [f1_counts(y, p_r.argmax(1), w_chunk) for p_r in P]
    reps_fl = [f1_counts(fy, pf.argmax(1), w_file) for pf in P_file]

    R.atomic_json(
        f_meta,
        {
            "label": label,
            "size": size,
            "provenance": prov,
            "extract_seconds": ext_sec,
            "eval_seconds": eval_sec,
            "chunk_fw_reps": reps_fw,
            "chunk_reps": reps_ch,
            "file_reps": reps_fl,
            "chunk_fw_mean": float(np.mean(reps_fw)),
            "chunk_fw_sd": float(np.std(reps_fw, ddof=1)),
            "chunk_mean": float(np.mean(reps_ch)),
            "chunk_sd": float(np.std(reps_ch, ddof=1)),
            "file_mean": float(np.mean(reps_fl)),
            "file_sd": float(np.std(reps_fl, ddof=1)),
            "tuning": tuning_recs,
        },
    )
    print(
        f"  [turning_chatter] {label}: chunk_fw={np.mean(reps_fw):.4f}±{np.std(reps_fw, ddof=1):.4f}, "
        f"file={np.mean(reps_fl):.4f}±{np.std(reps_fl, ddof=1):.4f} ({eval_sec:.1f}s)",
        flush=True,
    )


def eval_mcmaster(label: str, size: str, checkpoint: str):
    """Exact final_encoder_evaluation B_mcmaster_tesla protocol (LOCO Ridge over 3 cells)."""
    mc_data = PRJ / "final_encoder_evaluation/task_data/mcmaster"
    out_dir = RES_ROOT / "mcmaster" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    f_summary = out_dir / "summary.csv"
    f_pg = out_dir / "per_group_metrics.csv"
    if f_summary.exists() and f_pg.exists():
        print(f"SKIP complete mcmaster: {label}", flush=True)
        return

    p = load_protocol(size)
    prov = R.model_provenance(p, checkpoint)
    W = pd.read_csv(mc_data / "units.csv")
    tj = json.loads((mc_data / "task.json").read_text())

    model = R.load_encoder(p, checkpoint)
    torch.cuda.synchronize()
    t0 = time.time()
    bs = 1024 if size == "large" else 2048
    Z = {}
    for ch, path in (("v", tj["Xv"]), ("i", tj["Xi"])):
        X = np.load(path)
        for c in ["m1000", "m448-N", "m80"]:
            fit = (W[f"part_fold_{c}"] == "fit").to_numpy()
            mu, sd = float(X[fit].mean()), float(X[fit].std())
            Z[f"{ch}_{c}"] = enc_windows_tc(model, ((X - mu) / sd).astype(np.float32), bs=bs)
    torch.cuda.synchronize()
    ext_sec = time.time() - t0
    del model
    torch.cuda.empty_cache()

    t1 = time.time()
    A = W[["v_last", "v_mean"]].to_numpy()
    P, PG, S, T = H.mcmaster(
        lambda n, c: np.hstack([A, Z[f"v_{c}"].astype(np.float64), Z[f"i_{c}"].astype(np.float64)]),
        W,
        ["moment"],
    )
    eval_sec = time.time() - t1

    for d in (P, PG, S):
        d.insert(0, "label", label)
        d.insert(1, "size", size)
    PG.to_csv(f_pg, index=False)
    S.to_csv(f_summary, index=False)
    R.atomic_json(
        out_dir / "meta.json",
        {
            "label": label,
            "size": size,
            "provenance": prov,
            "extract_seconds": ext_sec,
            "eval_seconds": eval_sec,
            "summary": S.to_dict("records")[0],
            "per_cell": PG.to_dict("records"),
        },
    )
    row = S.iloc[0]
    print(
        f"  [mcmaster] {label}: cell_macro_mae={row['cell_macro_mae']:.4f} "
        f"(m1000={row['mae_m1000']:.4f}, m448-N={row['mae_m448-N']:.4f}, m80={row['mae_m80']:.4f}) "
        f"[ext {ext_sec:.1f}s, eval {eval_sec:.1f}s]",
        flush=True,
    )


def eval_table7_tasks(label: str, size: str, checkpoint: str, tasks: list, keep_cache: bool = False):
    p = load_protocol(size)
    seeds = p["head_seeds"]
    prov = R.model_provenance(p, checkpoint)
    base = RES_ROOT / "eval_tuned"
    model_root = base / label
    model_root.mkdir(parents=True, exist_ok=True)

    registry = model_root / "model.json"
    if registry.exists():
        known = json.loads(registry.read_text())["provenance"]
        if known != prov:
            raise ValueError(f"label {label} already used for {known}; refuse different checkpoint")
    R.atomic_json(
        registry,
        {
            "label": label,
            "size": size,
            "provenance": prov,
            "protocol": p,
            "hostname": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0),
        },
    )

    for task in tasks:
        for subtask, ds, meta, kind in R.prepare_task(task, p):
            R.atomic_json(base / "data" / subtask / "data.json", meta)
            if all((model_root / f"seed_{s}" / subtask / "results.json").exists() for s in seeds):
                print(f"SKIP complete: {label}/{subtask}", flush=True)
                continue
            print(f"\n>>> [{label}] {subtask} ({kind})", flush=True)
            cache, info = R.ensure_cache(subtask, ds, meta, kind, p, label, prov, CACHE_ROOT)
            for seed, out, metrics in R.tune_and_evaluate(cache, p, kind, subtask, seeds, model_root, smoke=False):
                R.atomic_json(
                    out / "results.json",
                    {
                        **metrics,
                        "task": subtask,
                        "kind": kind,
                        "label": label,
                        "size": size,
                        "head_seed": seed,
                        "provenance": prov,
                        "extract_seconds": info["extract_seconds"],
                        "cache_bytes": info["cache_bytes"],
                    },
                )
            if not keep_cache and cache.exists():
                shutil.rmtree(cache)
                print(f"  cleaned cache: {cache}", flush=True)


def run_summary():
    import subprocess

    subprocess.run([sys.executable, str(EVAL_ROOT / "summarize.py")], check=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--encoders",
        nargs="+",
        default=[e[0] for e in ENCODERS],
        choices=[e[0] for e in ENCODERS],
    )
    ap.add_argument("--tasks", nargs="+", default=EVAL_TUNED_TASKS, choices=EVAL_TUNED_TASKS)
    ap.add_argument("--skip-tc", action="store_true")
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--tc-jobs", type=int, default=16)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    enc_map = {e[0]: e for e in ENCODERS}
    for name in args.encoders:
        label, size, ckpt = enc_map[name]
        print(f"\n============================================================", flush=True)
        print(f" START ENCODER: {label} (size={size})", flush=True)
        print(f"============================================================", flush=True)
        t0 = time.time()
        if not args.skip_tc:
            eval_turning_chatter_q2(label, size, ckpt, n_jobs=args.tc_jobs)
        if not args.skip_mc:
            eval_mcmaster(label, size, ckpt)
        eval_table7_tasks(label, size, ckpt, args.tasks, keep_cache=args.keep_cache)
        print(f"=== FINISHED {label} in {(time.time() - t0)/60:.1f} min ===", flush=True)
        run_summary()


if __name__ == "__main__":
    main()
