#!/usr/bin/env python3
"""Experiment 2: general-domain long-horizon forecasting (ETTh1, weather, exchange_rate), seq_len 512, H 96.

Data: Autoformer/TSLib standard chronological split. ETTh1: 12/4/4 months (8640/2880/2880 rows, val/test
borders shifted back by seq_len); weather / exchange_rate: 70/10/20 (num_train=int(.7n), num_test=int(.2n)).
Per-channel StandardScaler fit on the train rows only; all columns except date (features='M'); channel-independent:
every (origin, channel) pair is one univariate sample x[t-512:t] -> y[t:t+96].

  python 30_general_forecast.py baselines      # CPU/GPU-light: naive, seasonal naive, raw linear on the full test set
  python 30_general_forecast.py probe ENC DS   # Table-7 linear probe (probe_lib, 5 head seeds), full test set streamed

Subsampling (documented, fixed before running): train origins strided so that origins x channels <= 64,000
(weather only: stride 12), val <= 24,000 (weather only: stride 5); test = every origin (stride 1).
Raw linear is fitted on the same subsampled train set as the probe (primary) and on the full train set (extra)."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RES, ENCODERS, GEN, HEAD_SEEDS, RIDGE_ALPHAS, RidgePath, atomic_json, load_protocol, sha  # noqa: E402

SRC = Path("/mnt/data/MFM_data/Timeseries-PILE/forecasting/autoformer")
SEQ, H = 512, 96
SEASON = {"ETTh1": 24, "weather": 144, "exchange_rate": 5}
CAP = {"train": 64000, "val": 24000}
OUT = RES / "general_forecast"


def load(ds):
    df = pd.read_csv(SRC / f"{ds}.csv")
    cols = [c for c in df.columns if c != "date"]
    v = df[cols].to_numpy(np.float64)
    n = len(v)
    if ds.startswith("ETTh"):
        b1 = [0, 12 * 30 * 24 - SEQ, 12 * 30 * 24 + 4 * 30 * 24 - SEQ]
        b2 = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    else:
        ntr, nte = int(n * 0.7), int(n * 0.2); nva = n - ntr - nte
        b1 = [0, ntr - SEQ, n - nte - SEQ]; b2 = [ntr, ntr + nva, n]
    mu, sd = v[:b2[0]].mean(0), v[:b2[0]].std(0)   # sklearn StandardScaler (ddof 0)
    assert np.isfinite(v).all() and (sd > 0).all()
    z = ((v - mu) / sd).astype(np.float32)
    origins = {}
    for i, s in enumerate(("train", "val", "test")):
        # TSLib: index j in range(len(split) - seq - pred + 1); x = data[b1+j : b1+j+seq]; target origin t = b1+j+seq
        origins[s] = b1[i] + SEQ + np.arange(b2[i] - b1[i] - SEQ - H + 1)
    stride = {s: (max(1, math.ceil(len(origins[s]) * v.shape[1] / CAP[s])) if s in CAP else 1) for s in origins}
    sub = {s: origins[s][::stride[s]] for s in origins}
    meta = {"dataset": ds, "rows": n, "channels": cols, "borders": [b1, b2], "n_origins": {s: len(o) for s, o in origins.items()},
            "stride": stride, "n_used_origins": {s: len(o) for s, o in sub.items()},
            "n_used_samples": {s: len(o) * v.shape[1] for s, o in sub.items()},
            "scaler_mean": mu.tolist(), "scaler_std": sd.tolist(), "z_sha256": sha(z)}
    return z, origins, sub, meta


def windows(z, org):
    """-> X [N*C, 512], Y [N*C, 96], channel id [N*C]; ordering origin-major, channel-minor."""
    C = z.shape[1]
    ix = org[:, None] + np.arange(-SEQ, 0)[None]; iy = org[:, None] + np.arange(H)[None]
    X = z[ix].transpose(0, 2, 1).reshape(-1, SEQ); Y = z[iy].transpose(0, 2, 1).reshape(-1, H)
    return X, Y, np.tile(np.arange(C), len(org))


def seasonal(X, lag):
    j = np.arange(H); return X[:, SEQ - lag + (j % lag)]


def baselines():
    for ds in GEN:
        z, org, sub, meta = load(ds)
        Xte, Yte, ch = windows(z, org["test"])
        res = {"meta": meta}; perwin = {}
        mse = lambda P: float(np.mean((P - Yte) ** 2)); mae = lambda P: float(np.mean(np.abs(P - Yte)))
        P = np.repeat(Xte[:, -1:], H, 1); res["naive"] = {"mse": mse(P), "mae": mae(P)}; perwin["naive"] = ((P - Yte) ** 2).mean(1)
        P = seasonal(Xte, SEASON[ds]); res["seasonal_naive"] = {"lag": SEASON[ds], "mse": mse(P), "mae": mae(P)}
        perwin["seasonal_naive"] = ((P - Yte) ** 2).mean(1)
        Xva, Yva, _ = windows(z, sub["val"])
        for trset in ("sub", "full"):
            Xtr, Ytr, _ = windows(z, sub["train"] if trset == "sub" else org["train"])
            best, trials = None, []
            for variant in ("plain", "nlinear"):
                off = (lambda X: X[:, -1:]) if variant == "nlinear" else (lambda X: 0.0)
                rp = RidgePath(Xtr - off(Xtr), Ytr - off(Xtr))
                for a in RIDGE_ALPHAS:
                    v = float(np.mean((rp.predict(Xva - off(Xva), a) + off(Xva) - Yva) ** 2)); trials.append({"variant": variant, "alpha": a, "val_mse": v})
                    if best is None or v < best[0] - 1e-12:
                        best = (v, variant, a, rp.predict(Xte - off(Xte), a) + off(Xte))
                del rp; torch.cuda.empty_cache()
            key = "raw_linear" if trset == "sub" else "raw_linear_fulltrain"
            res[key] = {"variant": best[1], "alpha": best[2], "val_mse": best[0], "mse": mse(best[3]), "mae": mae(best[3]),
                        "n_train_samples": len(Xtr), "at_grid_edge": best[2] in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]), "trials": trials}
            perwin[key] = ((best[3] - Yte) ** 2).mean(1)
        res["per_channel_mse"] = {k: [float(v[ch == c].mean()) for c in range(z.shape[1])] for k, v in perwin.items()}
        atomic_json(OUT / f"{ds}__baselines.json", res)
        np.savez(OUT / f"{ds}__baselines_perwin.npz", channel=ch, **perwin)
        print(ds, {k: (round(v["mse"], 4) if isinstance(v, dict) and "mse" in v else None) for k, v in res.items()}, meta["n_used_samples"], flush=True)


@torch.inference_mode()
def encode(model, X, bs=512):
    import run_eval_tuned as R
    xs, ms, ss = [], [], []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).cuda().float()[:, None, :]
        mask = torch.ones(len(x), SEQ, dtype=torch.long, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            enc, mean, std = R._run_frozen_encoder(model, x, mask, task="forecasting")
        f = enc.float().flatten(2).half()
        if not torch.isfinite(f).all():
            raise ValueError("non-finite features")
        xs.append(f); ms.append(mean.float()); ss.append(std.float())
    return torch.cat(xs), torch.cat(ms), torch.cat(ss)


def probe(label, ds):
    import run_eval_tuned as R
    import probe_lib as PL
    f_out = OUT / f"{ds}__{label}.json"
    if f_out.exists():
        print("SKIP", f_out); return
    p = load_protocol(); prov = R.model_provenance(p, ENCODERS[label])
    z, org, sub, meta = load(ds)
    t0 = time.time(); model = R.load_encoder(p, ENCODERS[label])
    D = {}
    for s in ("train", "val"):
        X, Y, _ = windows(z, sub[s]); x, m, sd = encode(model, X)
        D[s] = PL.GPUDataset({"x": x, "y": torch.from_numpy(Y[:, None, :]).cuda(), "mean": m, "std": sd})
        print(f"  {ds}/{label} {s}: {tuple(x.shape)} features", flush=True)
    ext_sec = time.time() - t0
    t1 = time.time()
    tuning, heads = PL.tune_and_fit(D, p, "forecasting", H, HEAD_SEEDS, log=lambda s: print(s, flush=True))
    fit_sec = time.time() - t1
    del D; torch.cuda.empty_cache()
    # stream the full test set through the encoder and all 5 heads
    Xte, Yte, ch = windows(z, org["test"]); se = {s: [] for s in heads}; ae = {s: [] for s in heads}
    for i in range(0, len(Xte), 8192):
        x, m, sd = encode(model, Xte[i:i + 8192]); y = torch.from_numpy(Yte[i:i + 8192][:, None, :]).cuda()
        for s, (head, _, _) in heads.items():
            pr = PL.predict(head, x, m, sd)
            se[s].append(((pr - y) ** 2).mean((1, 2)).double().cpu().numpy()); ae[s].append((pr - y).abs().mean((1, 2)).double().cpu().numpy())
    perwin = {f"seed_{s}": np.concatenate(v) for s, v in se.items()}
    seeds = {s: {"mse": float(perwin[f"seed_{s}"].mean()), "mae": float(np.concatenate(ae[s]).mean()),
                 "best_epoch": heads[s][1]["best_epoch"], "val_mse": -heads[s][1]["val_score"]} for s in heads}
    mses = np.array([v["mse"] for v in seeds.values()])
    tuning["trials"] = [{k: v for k, v in t.items() if k != "history"} | {"history": t["history"]} for t in tuning["trials"]]
    res = {"dataset": ds, "label": label, "provenance": prov, "meta": meta, "seeds": seeds, "mse_mean": float(mses.mean()),
           "mse_sd": float(mses.std(ddof=1)), "mae_mean": float(np.mean([v["mae"] for v in seeds.values()])),
           "selected_lr": tuning["selected_lr"], "selected_batch_size": tuning["selected_batch_size"],
           "selected_lr_at_grid_edge": tuning["selected_lr_at_grid_edge"],
           "per_channel_mse_seedmean": [float(np.mean([perwin[k][ch == c].mean() for k in perwin])) for c in range(z.shape[1])],
           "extract_seconds_trainval": ext_sec, "fit_seconds": fit_sec, "total_seconds": time.time() - t0}
    atomic_json(OUT / f"{ds}__{label}__tuning.json", tuning)
    np.savez(OUT / f"{ds}__{label}__perwin.npz", channel=ch, **perwin)
    atomic_json(f_out, res)
    print(f"DONE {ds}/{label}: test MSE {res['mse_mean']:.4f} ± {res['mse_sd']:.4f} (lr {res['selected_lr']}, bs {res['selected_batch_size']}) "
          f"{res['total_seconds']/60:.1f} min", flush=True)
    del model, heads; torch.cuda.empty_cache()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "baselines":
        baselines()
    elif sys.argv[1] == "probe":
        labels = [sys.argv[2]] if len(sys.argv) > 2 and sys.argv[2] != "all" else list(ENCODERS)
        dss = [sys.argv[3]] if len(sys.argv) > 3 else GEN
        for lab in labels:
            for d in dss:
                probe(lab, d)
