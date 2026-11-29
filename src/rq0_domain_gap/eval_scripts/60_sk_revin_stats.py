#!/usr/bin/env python3
"""sk_chemical (L=16) Table-7 linear probe with the RevIN statistics re-injected.

The backbone keeps RevIN (window-wise per-channel normalisation); the per-channel window mean and std that RevIN
removes (model.normalizer.mean / .stdev, exactly what _run_frozen_encoder returns) are concatenated to the
frozen embedding as extra head inputs.

Variants (same Table-7 head, LR grid 9 x bs {64,128}, constant LR, 10 ep, patience 3, tune seed 42, 5 head seeds):
  emb        : patch-mean-pooled embedding, channel-concat (= stored final_retrain_v3_eval protocol; repro check)
  emb_stats  : [emb, z(mean_c), z(log std_c)]            (50 + 50 extra dims)
  stats      : [z(mean_c), z(log std_c)] only            (control: what the re-injected statistics alone give)
z(.) = standardised with train-split mean/sd (features already StandardScaler-scaled per channel by the dataset).

  python 60_sk_revin_stats.py [vanilla_large|v3_large|all]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, V3E, ENCODERS, HEAD_SEEDS, atomic_json, load_protocol, sha  # noqa: E402
import run_eval_tuned as R  # noqa: E402
import probe_lib as PL  # noqa: E402

TASK = "sk_chemical"
OUT = RES / "sk_revin_stats"
VARIANTS = ("emb", "emb_stats", "stats")


@torch.inference_mode()
def extract(model, ds, bs):
    """Same loop/batching as run_eval_tuned.extract (classification branch) + keep the RevIN stats."""
    F, M, S, Y = [], [], [], []
    for x, y, mask in torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, drop_last=False, num_workers=0):
        x, mask = x.cuda().float(), mask.cuda().long()
        assert x.shape[-1] == 16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc, mean, std = R._run_frozen_encoder(model, x, mask, task="classification")
        F.append(enc.float().mean(dim=2).permute(0, 2, 1).flatten(1).half())
        M.append(mean.float().squeeze(-1)); S.append(std.float().squeeze(-1)); Y.append(y)
    return torch.cat(F), torch.cat(M), torch.cat(S), torch.cat(Y).long()


def main(label):
    p = load_protocol()
    (subtask, ds, meta, kind), = R.prepare_task(TASK, p)
    prov = R.model_provenance(p, ENCODERS[label])
    model = R.load_encoder(p, ENCODERS[label])
    raw = {s: extract(model, ds[s], p["extraction_batch_size"]) for s in R.SPLITS}
    del model; torch.cuda.empty_cache()
    gt = np.load(V3E / f"results/eval_tuned/{label}/seed_42/{TASK}/ground_truth.npy") if \
        (V3E / f"results/eval_tuned/{label}/seed_42/{TASK}/ground_truth.npy").exists() else None
    if gt is not None:
        assert np.array_equal(gt, raw["test"][3].cpu().numpy()), "test labels differ from stored ground truth"
    st = {s: torch.cat([raw[s][1], torch.log(raw[s][2])], 1) for s in R.SPLITS}
    mu, sd = st["train"].mean(0), st["train"].std(0).clamp_min(1e-6)
    st = {s: ((v - mu) / sd) for s, v in st.items()}
    diag = {s: {"revin_std_median": float(raw[s][2].median()), "revin_std_frac_lt_1e-3": float((raw[s][2] < 1e-3).float().mean()),
                "emb_feature_rms": float(raw[s][0].float().pow(2).mean().sqrt())} for s in R.SPLITS}
    nout = meta["num_classes"]
    res = {"task": TASK, "label": label, "provenance": prov, "data_meta": meta, "diagnostics": diag, "variants": {}}
    for var in VARIANTS:
        D = {}
        for s in R.SPLITS:
            f, _, _, y = raw[s]
            x = {"emb": f, "emb_stats": torch.cat([f, st[s].half()], 1), "stats": st[s].half()}[var]
            D[s] = PL.GPUDataset({"x": x, "y": y})
        t0 = time.time()
        tuning, heads = PL.tune_and_fit(D, p, kind, nout, HEAD_SEEDS, log=lambda m: None)
        tl = PL.GPULoader(D["test"], batch_size=256, shuffle=False)
        seeds = {}
        for s, (head, info, _) in heads.items():
            m, _, pred, y = R.evaluate(head, tl, kind, nout)
            seeds[s] = {**m, "best_epoch": info["best_epoch"], "val_macro_f1": info["val_score"]}
        f1 = np.array([v["macro_f1"] for v in seeds.values()])
        out = {"in_dim": int(D["train"].a["x"].shape[1]), "selected_lr": tuning["selected_lr"],
               "selected_batch_size": tuning["selected_batch_size"], "selected_lr_at_grid_edge": tuning["selected_lr_at_grid_edge"],
               "seeds": seeds, "macro_f1_mean": float(f1.mean()), "macro_f1_sd": float(f1.std(ddof=1)),
               "trials": [{k: v for k, v in t.items() if k != "history"} for t in tuning["trials"]], "seconds": time.time() - t0}
        if var == "emb":
            stored = [json.loads((V3E / f"results/eval_tuned/{label}/seed_{s}/{TASK}/results.json").read_text())["macro_f1"] for s in HEAD_SEEDS]
            out["stored_macro_f1"] = stored
            out["repro_max_abs_diff"] = float(np.abs(f1 - np.array(stored)).max())
        res["variants"][var] = out
        print(f"{label} {var}: macro-F1 {out['macro_f1_mean']:.4f} ± {out['macro_f1_sd']:.4f} (lr {out['selected_lr']}, bs {out['selected_batch_size']})"
              + (f" repro diff {out['repro_max_abs_diff']:.2e}" if var == "emb" else ""), flush=True)
        del D, heads; torch.cuda.empty_cache()
    atomic_json(OUT / f"{label}.json", res)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    labs = list(ENCODERS) if len(sys.argv) < 2 or sys.argv[1] == "all" else [sys.argv[1]]
    for lab in labs:
        main(lab)
