#!/usr/bin/env python3
"""Train HuggingFace PatchTSTForClassification on all 4 manufacturing classification tasks:
  1) tep (18 classes, C=52, L=500)
  2) sk_chemical (7 classes, C=50, L=16)  [also tests scaling=None ablation]
  3) hydraulic_system (3 classes, C=7, L=512)
  4) turning_chatter (3 classes, C=8, L=512, exact 10-repeat 5-fold CV chunk_fw F1)

Uses exact same splits, scaling, and ground_truth.npy verification as rq0_domain_gap_eval/scripts/10_mfg_baselines.py.
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import PatchTSTConfig, PatchTSTForClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PRJ, RES, V3E, atomic_json, load_protocol, macro_f1  # noqa: E402
import run_eval_tuned as R  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
OUT_JSON = RES / "patchtst_mfg_cls.json"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gt_check(subtask, y):
    for lab in ("vanilla_large", "v3_large"):
        for s in SEEDS:
            gt = np.load(V3E / f"results/eval_tuned/{lab}/seed_{s}/{subtask}/ground_truth.npy")
            assert np.array_equal(gt, y), (subtask, lab, s)
    return True


def extract_cl(ds_split):
    # Returns X as [N, L, C] float32 (HF PatchTST past_values format) and y as [N] int64
    xs = [ds_split[i][0].numpy() for i in range(len(ds_split))]
    X = np.stack(xs, axis=0).astype(np.float32)  # [N, C, L]
    assert X.ndim == 3, X.shape
    X = np.transpose(X, (0, 2, 1)).copy()        # [N, L, C]
    y = np.array(ds_split._labels, dtype=np.int64)
    return X, y


def build_model(n_channels, seq_len, n_classes, cfg, scaling="std"):
    p_len = 16 if seq_len >= 64 else 4
    p_str = 8 if seq_len >= 64 else 2
    pcfg = PatchTSTConfig(
        num_input_channels=n_channels,
        context_length=seq_len,
        patch_length=p_len,
        patch_stride=p_str,
        num_hidden_layers=cfg["n_layers"],
        d_model=cfg["d_model"],
        num_attention_heads=cfg["n_heads"],
        ffn_dim=cfg["d_ff"],
        num_targets=n_classes,
        pooling_type="mean",
        scaling=scaling,
        attention_dropout=cfg["dropout"],
        ff_dropout=cfg["dropout"],
        positional_dropout=cfg["dropout"],
        head_dropout=cfg["head_dropout"],
        norm_type="batchnorm",
        pre_norm=True,
    )
    return PatchTSTForClassification(pcfg).cuda()


def train_cls(Xtr_g, ytr_g, Xva_g, yva_np, Xte_g, yte_np, n_classes, cfg, lr, seed,
              scaling="std", batch_size=256, max_epochs=30, patience=6):
    seed_everything(seed)
    seq_len, n_channels = Xtr_g.shape[1], Xtr_g.shape[2]
    model = build_model(n_channels, seq_len, n_classes, cfg, scaling=scaling)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=lr * 0.01)

    n_tr = Xtr_g.shape[0]
    best_val_f1 = -1.0
    best_ep = -1
    best_state = None
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=Xtr_g.device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = Xtr_g[idx], ytr_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(past_values=xb, target_values=yb)
                loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.inference_mode():
            v_preds = []
            for i in range(0, Xva_g.shape[0], 512):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(past_values=Xva_g[i:i + 512]).prediction_logits
                v_preds.append(logits.argmax(dim=-1).cpu().numpy())
            vp = np.concatenate(v_preds)
            vf1 = macro_f1(yva_np, vp, n_classes)

        if vf1 > best_val_f1 + 1e-6:
            best_val_f1 = vf1
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict({k: v.cuda() for k, v in best_state.items()})
    model.eval()
    with torch.inference_mode():
        t_logits = []
        for i in range(0, Xte_g.shape[0], 512):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                t_logits.append(model(past_values=Xte_g[i:i + 512]).prediction_logits.float().cpu().numpy())
        logits_np = np.concatenate(t_logits, axis=0)
        tp = logits_np.argmax(axis=-1)
        tf1 = macro_f1(yte_np, tp, n_classes)
        tacc = float(np.mean(tp == yte_np))

    return {
        "val_macro_f1": float(best_val_f1),
        "test_macro_f1": float(tf1),
        "test_acc": tacc,
        "best_epoch": int(best_ep),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }, logits_np


def run_table7_cls(task, p, cfgs, lrs, scaling="std"):
    t0 = time.time()
    subtask, ds, meta, kind = R.prepare_task(task, p)[0]
    assert kind == "classification"
    k = int(meta["num_classes"])
    Xtr, ytr = extract_cl(ds["train"])
    Xva, yva = extract_cl(ds["val"])
    Xte, yte = extract_cl(ds["test"])
    gt_check(subtask, yte)

    # H200 (140 GB VRAM): larger batch sizes dramatically speed up training
    C = Xtr.shape[2]
    bs = 128 if (C >= 32 and Xtr.shape[1] >= 256) else (512 if len(Xtr) >= 10000 else 256)
    Xtr_g, ytr_g = torch.from_numpy(Xtr).cuda(), torch.from_numpy(ytr).cuda()
    Xva_g = torch.from_numpy(Xva).cuda()
    Xte_g = torch.from_numpy(Xte).cuda()

    tag = f"{task}" if scaling == "std" else f"{task}_scaling_{scaling}"
    print(f"\n=== [{tag}] Xtr={tuple(Xtr.shape)}, Xva={tuple(Xva.shape)}, Xte={tuple(Xte.shape)}, K={k}, bs={bs}, scaling={scaling} ===", flush=True)

    trials = []
    best_trial = None
    for cname, lr in [("small", 3e-4), ("small", 1e-3), ("base", 3e-4)]:
        cfg = cfgs[cname]
        r, _ = train_cls(Xtr_g, ytr_g, Xva_g, yva, Xte_g, yte, k, cfg, lr, seed=42, scaling=scaling, batch_size=bs)
        rec = {"cfg_name": cname, "lr": lr, **r}
        trials.append(rec)
        print(f"  [tune s42] {cname:5s} lr={lr:.0e} | val_f1={r['val_macro_f1']:.4f} | test_f1={r['test_macro_f1']:.4f} | ep={r['best_epoch']}", flush=True)
        if best_trial is None or r["val_macro_f1"] > best_trial["val_macro_f1"]:
            best_trial = rec

    sel_cfg = cfgs[best_trial["cfg_name"]]
    sel_lr = best_trial["lr"]
    print(f"  >>> Selected on val: cfg={best_trial['cfg_name']}, lr={sel_lr:.0e} (val_f1={best_trial['val_macro_f1']:.4f})", flush=True)

    seed_runs = []
    for s in SEEDS:
        if s == 42:
            r = {m: best_trial[m] for m in ("val_macro_f1", "test_macro_f1", "test_acc", "best_epoch", "n_params")}
        else:
            r, _ = train_cls(Xtr_g, ytr_g, Xva_g, yva, Xte_g, yte, k, sel_cfg, sel_lr, seed=s, scaling=scaling, batch_size=bs)
        seed_runs.append({"seed": s, **r})
        print(f"    [seed {s}] val_f1={r['val_macro_f1']:.4f} | test_f1={r['test_macro_f1']:.4f} | acc={r['test_acc']:.4f} | ep={r['best_epoch']}", flush=True)

    f1s = [x["test_macro_f1"] for x in seed_runs]
    accs = [x["test_acc"] for x in seed_runs]
    res = {
        "task": task,
        "scaling": scaling,
        "classes": k,
        "seq_len": int(Xtr.shape[1]),
        "num_channels": int(Xtr.shape[2]),
        "n_train": int(len(Xtr)),
        "n_val": int(len(Xva)),
        "n_test": int(len(Xte)),
        "gt_verified": True,
        "selected_cfg": best_trial["cfg_name"],
        "selected_lr": sel_lr,
        "n_params": int(best_trial["n_params"]),
        "test_macro_f1_mean": float(np.mean(f1s)),
        "test_macro_f1_sd": float(np.std(f1s, ddof=1)),
        "test_acc_mean": float(np.mean(accs)),
        "test_acc_sd": float(np.std(accs, ddof=1)),
        "seed_runs": seed_runs,
        "tuning_trials": trials,
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  *** {tag} PatchTST (5 seeds): macro-F1 = {res['test_macro_f1_mean']:.4f} ± {res['test_macro_f1_sd']:.4f} ({res['seconds']}s) ***", flush=True)
    del Xtr_g, ytr_g, Xva_g, Xte_g
    torch.cuda.empty_cache()
    return res


def run_turning_chatter_cls(cfgs, lrs):
    t0 = time.time()
    sys.path.insert(0, str(V3E))
    import run_v3_eval as V

    tc = PRJ / "turning_chatter_eval"
    U = pd.read_csv(tc / "data/units.csv")
    Wn = np.load(tc / "data/windows.npy").astype(np.float32)  # [2124, 8, 512]
    X_all = np.transpose(Wn, (0, 2, 1)).copy()                # [2124, 512, 8]
    y_all = U.y.to_numpy(dtype=np.int64)
    files = U.file.unique()
    fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy()
    cnt = np.bincount(fidx)
    w_fw = 1.0 / cnt[fidx]

    # Verify metric against vanilla_large OOF
    Pst = np.load(V3E / "results/turning_chatter/oof/emb__vanilla_large.npz")["prob"]
    js = json.loads((V3E / "results/turning_chatter/oof/emb__vanilla_large.json").read_text())
    rec = [V.f1_counts(y_all, p.argmax(1), w_fw) for p in Pst]
    assert np.allclose(rec, js["chunk_fw_reps"]), "chunk_fw metric reproduction failed"

    print(f"\n=== [turning_chatter] X={tuple(X_all.shape)}, 10-repeat 5-fold CV (chunk_fw F1) ===", flush=True)
    X_g = torch.from_numpy(X_all).cuda()
    y_g = torch.from_numpy(y_all).cuda()

    # Tune (cfg, lr) once on repeat 0, using fold 1 as inner val and fold 0 excluded (outer test untouched)
    fo0 = U["fold_r0"].to_numpy()
    tr0_idx = np.nonzero((fo0 != 0) & (fo0 != 1))[0]
    va0_idx = np.nonzero(fo0 == 1)[0]
    trials = []
    best_trial = None
    for cname, lr in [("small", 3e-4), ("small", 1e-3), ("base", 3e-4)]:
        cfg = cfgs[cname]
        r, _ = train_cls(
            X_g[tr0_idx], y_g[tr0_idx], X_g[va0_idx], y_all[va0_idx],
            X_g[va0_idx], y_all[va0_idx], 3, cfg, lr, seed=42,
            scaling="std", batch_size=256, max_epochs=25, patience=5
        )
        rec_t = {"cfg_name": cname, "lr": lr, "inner_val_f1": r["val_macro_f1"], "best_epoch": r["best_epoch"], "n_params": r["n_params"]}
        trials.append(rec_t)
        print(f"  [tc tune] {cname:5s} lr={lr:.0e} | inner_val_f1={r['val_macro_f1']:.4f} | ep={r['best_epoch']}", flush=True)
        if best_trial is None or r["val_macro_f1"] > best_trial["inner_val_f1"]:
            best_trial = rec_t

    sel_cfg = cfgs[best_trial["cfg_name"]]
    sel_lr = best_trial["lr"]
    print(f"  >>> TC Selected: cfg={best_trial['cfg_name']}, lr={sel_lr:.0e}", flush=True)

    reps_f1 = []
    for r in range(10):
        fo = U[f"fold_r{r}"].to_numpy()
        oof_pred = np.zeros(len(y_all), dtype=np.int64)
        for f in range(5):
            # Use next outer fold inside train as inner val for early stopping (no leakage from test fold f)
            val_f = (f + 1) % 5
            tr_idx = np.nonzero((fo != f) & (fo != val_f))[0]
            va_idx = np.nonzero(fo == val_f)[0]
            te_idx = np.nonzero(fo == f)[0]
            _, logits_te = train_cls(
                X_g[tr_idx], y_g[tr_idx], X_g[va_idx], y_all[va_idx],
                X_g[te_idx], y_all[te_idx], 3, sel_cfg, sel_lr, seed=42 + r * 5 + f,
                scaling="std", batch_size=256, max_epochs=25, patience=5
            )
            oof_pred[te_idx] = logits_te.argmax(axis=-1)
        fw = float(V.f1_counts(y_all, oof_pred, w_fw))
        reps_f1.append(fw)
        print(f"    [tc rep {r}] chunk_fw F1 = {fw:.4f}", flush=True)

    res = {
        "task": "turning_chatter",
        "scaling": "std",
        "classes": 3,
        "seq_len": 512,
        "num_channels": 8,
        "n_total": int(len(y_all)),
        "gt_verified": True,
        "selected_cfg": best_trial["cfg_name"],
        "selected_lr": sel_lr,
        "n_params": int(best_trial["n_params"]),
        "chunk_fw_mean": float(np.mean(reps_f1)),
        "chunk_fw_sd": float(np.std(reps_f1, ddof=1)),
        "reps": reps_f1,
        "tuning_trials": trials,
        "seconds": round(time.time() - t0, 1),
    }
    print(f"  *** turning_chatter PatchTST (10 reps): chunk_fw F1 = {res['chunk_fw_mean']:.4f} ± {res['chunk_fw_sd']:.4f} ({res['seconds']}s) ***", flush=True)
    return res


def main():
    p = load_protocol()
    cfgs = {
        "small": {"d_model": 64,  "n_heads": 4, "d_ff": 128, "n_layers": 2, "dropout": 0.2, "head_dropout": 0.1},
        "base":  {"d_model": 128, "n_heads": 8, "d_ff": 256, "n_layers": 3, "dropout": 0.2, "head_dropout": 0.1},
    }
    lrs = [1e-4, 3e-4, 1e-3]

    results = {}
    results["tep"] = run_table7_cls("tep", p, cfgs, lrs, scaling="std")
    results["sk_chemical"] = run_table7_cls("sk_chemical", p, cfgs, lrs, scaling="std")
    results["sk_chemical_no_scaling"] = run_table7_cls("sk_chemical", p, cfgs, lrs, scaling=None)
    results["hydraulic_system"] = run_table7_cls("hydraulic_system", p, cfgs, lrs, scaling="std")
    results["turning_chatter"] = run_turning_chatter_cls(cfgs, lrs)

    atomic_json(OUT_JSON, results)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
