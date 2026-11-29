#!/usr/bin/env python3
"""Experiment 1: simple baselines on the 7 manufacturing tasks, identical splits / scaling to final_retrain_v3_eval.

Table-7 tasks (tep, sk_chemical, hydraulic_system, samyang, coal_fired_boiler): data rebuilt with
run_eval_tuned.prepare_task (same protocol.json, split_seed 42); test labels / targets asserted equal to the
stored ground_truth.npy of vanilla_large AND v3_large (all 5 head seeds).
  forecasting: Naive persistence, Seasonal naive (only if a clear period exists; ACF rule below), Raw Linear
               (ridge on the 512-point lookback; variants plain / last-value-centered (NLinear-style); variant and
               alpha chosen on validation MSE).
  classification: Stratified random (1000 draws) / Majority, Raw Linear = RidgeClassifier on the flattened
               scaled window (C x L), alpha chosen on validation macro-F1.
McMaster SOC (3-cell LOCO, fe_heads.mcmaster, same fit/val/test roles): Mean predictor, Raw Linear = the same
  closed-form ridge with alpha tuned on val, features [v_last, v_mean, raw voltage window, raw current window].
Turning chatter (Q2 nested_cv, 10 repeats, chunk_fw macro-F1): Stratified / Majority from the outer-train
  folds, Raw Linear = nested_cv L2 LogisticRegression on the flattened raw chunk (8 x 512).
"""
import json
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import (PRJ, RES, V3E, MFG_T7, RIDGE_ALPHAS, RidgePath, atomic_json, load_protocol, macro_f1)  # noqa: E402

import run_eval_tuned as R  # noqa: E402

OUT = RES / "mfg_baselines"
PERIOD_RULE = ("seasonal naive applied only if the train-window ACF (512+H windows, mean-removed) has a local maximum "
               ">= 0.3 at a lag <= 512; otherwise N/A")


def stack_fc(ds):
    h = ds.horizon
    X = np.stack([ds.values[t - 512:t] for t in ds.starts]).astype(np.float64)
    Y = np.stack([ds.values[t:t + h] for t in ds.starts]).astype(np.float64)
    return X, Y


def acf_period(ds, n=2000):
    idx = np.random.default_rng(0).choice(len(ds.starts), min(n, len(ds.starts)), replace=False)
    W = np.stack([ds.values[ds.starts[i] - 512:ds.starts[i] + ds.horizon] for i in idx]).astype(np.float64)
    W = W - W.mean(1, keepdims=True); den = (W ** 2).sum(1)
    ac = np.array([np.mean((W[:, :-k] * W[:, k:]).sum(1) / den) for k in range(1, 513)])
    lm = [k + 1 for k in range(1, 511) if ac[k] > ac[k - 1] and ac[k] > ac[k + 1]]
    best = max(lm, key=lambda k: ac[k - 1]) if lm else None
    return best, (float(ac[best - 1]) if best else None), ac


def seasonal(X, h, lag):
    # y_hat[t+j] = x[t+j-lag*ceil((j+1)/lag)] : repeat the last full season
    j = np.arange(h)
    src = 512 - lag + (j % lag)
    return X[:, src]


def gt_check(subtask, kind, y):
    for lab in ("vanilla_large", "v3_large"):
        for s in (42, 43, 44, 45, 46):
            gt = np.load(V3E / f"results/eval_tuned/{lab}/seed_{s}/{subtask}/ground_truth.npy")
            if kind == "classification":
                assert np.array_equal(gt, y), (subtask, lab, s)
            else:
                assert gt.reshape(len(y), -1).shape == y.shape and np.allclose(gt.reshape(len(y), -1), y, atol=1e-5), (subtask, lab, s)
    return True


def run_forecasting(subtask, ds, meta):
    Xtr, Ytr = stack_fc(ds["train"]); Xva, Yva = stack_fc(ds["val"]); Xte, Yte = stack_fc(ds["test"])
    gt_check(subtask, "forecasting", Yte)
    h = Yte.shape[1]
    mse = lambda P, Y: float(np.mean((P - Y) ** 2))
    mae = lambda P, Y: float(np.mean(np.abs(P - Y)))
    out = {"kind": "forecasting", "horizon": h, "n_train": len(Xtr), "n_val": len(Xva), "n_test": len(Xte),
           "gt_verified": True, "space": "train-split standardized target (same as Table-7 MSE)"}
    P = np.repeat(Xte[:, -1:], h, 1)
    out["naive"] = {"mse": mse(P, Yte), "mae": mae(P, Yte)}
    lag, acv, _ = acf_period(ds["train"])
    out["acf_best_lag"], out["acf_best_value"] = lag, acv
    out["period_rule"] = PERIOD_RULE
    if lag is not None and acv >= 0.3:
        P = seasonal(Xte, h, lag); out["seasonal_naive"] = {"lag": lag, "mse": mse(P, Yte), "mae": mae(P, Yte)}
    else:
        out["seasonal_naive"] = {"status": "N/A (no clear period)", "lag": None}
    if subtask == "samyang":   # reference only: calendar day (96 x 15 min), weak ACF
        P = seasonal(Xte, h, 96); out["seasonal_naive_ref_lag96"] = {"lag": 96, "mse": mse(P, Yte), "mae": mae(P, Yte),
                                                                     "note": "reference only; daily ACF is weak"}
    trials, best = [], None
    for variant in ("plain", "nlinear"):
        if variant == "plain":
            ftr, gtr, fva, fte = Xtr, Ytr, Xva, Xte; back_va = back_te = 0.0
        else:
            ftr, gtr = Xtr - Xtr[:, -1:], Ytr - Xtr[:, -1:]; fva, fte = Xva - Xva[:, -1:], Xte - Xte[:, -1:]
            back_va, back_te = Xva[:, -1:], Xte[:, -1:]
        rp = RidgePath(ftr, gtr)
        for a in RIDGE_ALPHAS:
            v = mse(rp.predict(fva, a) + back_va, Yva); trials.append({"variant": variant, "alpha": a, "val_mse": v})
            if best is None or v < best[0] - 1e-12:
                best = (v, variant, a, rp.predict(fte, a) + back_te)
        # per-variant test (alpha tuned on val within variant) for transparency
        vb = min((t for t in trials if t["variant"] == variant), key=lambda t: t["val_mse"])
        Pv = rp.predict(fte, vb["alpha"]) + back_te
        out[f"raw_linear_{variant}"] = {"alpha": vb["alpha"], "val_mse": vb["val_mse"], "mse": mse(Pv, Yte), "mae": mae(Pv, Yte)}
    out["raw_linear"] = {"variant": best[1], "alpha": best[2], "val_mse": best[0], "mse": mse(best[3], Yte), "mae": mae(best[3], Yte),
                         "at_grid_edge": best[2] in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1])}
    out["raw_linear_trials"] = trials
    return out


def run_classification(subtask, ds, meta, rng):
    k = meta["num_classes"]
    flat = lambda d: np.stack([d[i][0].numpy().reshape(-1) for i in range(len(d))]).astype(np.float32)
    ytr, yva, yte = (np.array(ds[s]._labels) for s in ("train", "val", "test"))
    gt_check(subtask, "classification", yte)
    out = {"kind": "classification", "classes": k, "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte), "gt_verified": True}
    q = np.bincount(ytr, minlength=k) / len(ytr)
    sims = [macro_f1(yte, rng.choice(k, size=len(yte), p=q), k) for _ in range(1000)]
    out["stratified"] = {"macro_f1": float(np.mean(sims)), "macro_f1_sd": float(np.std(sims)), "n_draws": 1000}
    maj = int(np.argmax(q)); out["majority"] = {"class": maj, "macro_f1": macro_f1(yte, np.full(len(yte), maj), k)}
    t0 = time.time()
    Xtr, Xva, Xte = flat(ds["train"]), flat(ds["val"]), flat(ds["test"])
    out["raw_dim"] = int(Xtr.shape[1])
    Ytr = np.eye(k)[ytr]
    rp = RidgePath(Xtr, Ytr)
    trials, best = [], None
    for a in RIDGE_ALPHAS:
        W = rp.coef(a); f = macro_f1(yva, rp.predict(Xva, a, W).argmax(1), k); trials.append({"alpha": a, "val_macro_f1": f})
        if best is None or f > best[0] + 1e-12:
            best = (f, a, rp.predict(Xte, a, W).argmax(1))
    acc = float(np.mean(best[2] == yte))
    out["raw_linear"] = {"model": "RidgeClassifier (one-hot ridge, standardized columns)", "alpha": best[1], "val_macro_f1": best[0],
                         "macro_f1": macro_f1(yte, best[2], k), "accuracy": acc,
                         "at_grid_edge": best[1] in (RIDGE_ALPHAS[0], RIDGE_ALPHAS[-1]), "seconds": time.time() - t0}
    out["raw_linear_trials"] = trials
    del rp
    return out


def run_mcmaster():
    import fe_heads as H
    mc = PRJ / "final_encoder_evaluation/task_data/mcmaster"
    W = pd.read_csv(mc / "units.csv"); tj = json.loads((mc / "task.json").read_text())
    Xv, Xi = np.load(tj["Xv"]).astype(np.float64), np.load(tj["Xi"]).astype(np.float64)
    A = W[["v_last", "v_mean"]].to_numpy()
    # reference per-cell n from the stored vanilla_large result
    ref = pd.read_csv(V3E / "results/mcmaster/vanilla_large/per_group_metrics.csv").set_index("cell_id")
    F = np.hstack([A, Xv, Xi])
    P, PG, S, T = H.mcmaster(lambda n, c: F, W, ["raw_linear"])
    for c in H.MC_CELLS:
        assert int(PG[PG.cell_id == c].n.iloc[0]) == int(ref.loc[c, "n"]), c
    s = W.soc_pct.to_numpy(float); mean_rows = []
    for c in H.MC_CELLS:
        part = W[f"part_fold_{c}"].to_numpy(); fi, ti = np.nonzero(part == "fit")[0], np.nonzero(part == "test")[0]
        e = s[fi].mean() - s[ti]; mean_rows.append({"cell_id": c, "mae": float(np.mean(np.abs(e))), "n": len(ti)})
    out = {"kind": "regression", "metric": "cell_macro_mae (SOC %)", "gt_verified": "per-cell test n equal to stored vanilla_large",
           "mean_predictor": {"cell_macro_mae": float(np.mean([r["mae"] for r in mean_rows])), "per_cell": mean_rows},
           "raw_linear": {"cell_macro_mae": float(S.cell_macro_mae.iloc[0]), "per_cell": PG[["cell_id", "mae", "rmse", "r2", "n"]].to_dict("records"),
                          "alphas": {k: v["alpha"] for k, v in T.items()}, "at_grid_edge": {k: v["at_grid_edge"] for k, v in T.items()},
                          "n_features": int(F.shape[1]),
                          "features": "[v_last, v_mean] + raw voltage window (512) + raw current window (512); per-column z-score on fit"}}
    return out


def run_turning_chatter(n_jobs):
    sys.path.insert(0, str(V3E))
    import run_v3_eval as V
    from common_eval import nested_cv
    tc = PRJ / "turning_chatter_eval"
    U = pd.read_csv(tc / "data/units.csv"); Wn = np.load(tc / "data/windows.npy")
    y = U.y.to_numpy(); g = U.exp.to_numpy(); files = U.file.unique()
    fidx = U.file.map({f: i for i, f in enumerate(files)}).to_numpy(); cnt = np.bincount(fidx); w_fw = 1.0 / cnt[fidx]
    # metric check: recompute stored vanilla_large chunk_fw from its OOF probabilities
    Pst = np.load(V3E / "results/turning_chatter/oof/emb__vanilla_large.npz")["prob"]
    js = json.loads((V3E / "results/turning_chatter/oof/emb__vanilla_large.json").read_text())
    rec = [V.f1_counts(y, p.argmax(1), w_fw) for p in Pst]
    assert np.allclose(rec, js["chunk_fw_reps"]), "chunk_fw metric reproduction failed"
    rng = np.random.default_rng(20261122)
    strat, maj, raw, raw_sel = [], [], [], []
    Z = Wn.reshape(len(Wn), -1).astype(np.float64)
    for r in range(10):
        fo = U[f"fold_r{r}"].to_numpy()
        ps, pm = np.zeros(len(y), int), np.zeros(len(y), int)
        sims = np.zeros((200, len(y)), int)
        for f in np.unique(fo):
            tr, te = fo != f, fo == f
            q = np.bincount(y[tr], minlength=3) / tr.sum()
            sims[:, te] = rng.choice(3, size=(200, te.sum()), p=q)
            pm[te] = int(np.argmax(q))
        strat.append(float(np.mean([V.f1_counts(y, s_, w_fw) for s_ in sims])))
        maj.append(V.f1_counts(y, pm, w_fw))
        t0 = time.time()
        _, prob, sel, _ = nested_cv({"raw": Z}, y, g, dict(zip(g, fo)), k_inner=4, inner_seed=42, n_jobs=n_jobs)
        raw.append(V.f1_counts(y, prob["raw"].argmax(1), w_fw))
        raw_sel.append({str(f): {k: v for k, v in sel[("raw", f)].items() if k != "inner_curve"} for f in range(5)})
        print(f"  turning_chatter rep {r}: strat {strat[-1]:.4f} maj {maj[-1]:.4f} raw {raw[-1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
    sd = lambda v: float(np.std(v, ddof=1))
    return {"kind": "classification", "metric": "chunk_fw macro-F1 (Q2 nested_cv, 10 repeats)", "gt_verified": "stored vanilla_large chunk_fw reproduced from OOF",
            "stratified": {"chunk_fw_mean": float(np.mean(strat)), "chunk_fw_sd": sd(strat), "reps": strat, "draws_per_rep": 200},
            "majority": {"chunk_fw_mean": float(np.mean(maj)), "chunk_fw_sd": sd(maj), "reps": maj},
            "raw_linear": {"model": "nested_cv L2 LogisticRegression on flattened raw chunk (8x512=4096), StandardScaler",
                           "chunk_fw_mean": float(np.mean(raw)), "chunk_fw_sd": sd(raw), "reps": raw, "tuning": raw_sel}}


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--jobs", type=int, default=32)
    a = ap.parse_args()
    p = load_protocol(); rng = np.random.default_rng(20261122)
    todo = a.only or MFG_T7 + ["mcmaster", "turning_chatter"]
    for task in todo:
        f = OUT / f"{task}.json"
        if f.exists():
            print("SKIP", task); continue
        t0 = time.time()
        if task == "mcmaster":
            res = run_mcmaster()
        elif task == "turning_chatter":
            res = run_turning_chatter(a.jobs)
        else:
            (subtask, ds, meta, kind), = R.prepare_task(task, p)
            res = run_forecasting(subtask, ds, meta) if kind == "forecasting" else run_classification(subtask, ds, meta, rng)
        res["seconds"] = time.time() - t0
        atomic_json(f, res)
        print(task, json.dumps({k: v for k, v in res.items() if not k.endswith("trials") and k != "tuning"}, default=str)[:900], flush=True)


if __name__ == "__main__":
    main()
