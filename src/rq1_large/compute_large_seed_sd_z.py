#!/usr/bin/env python3
"""MOMENT-1-Large: own training-seed SD (SD_seed_Large) and z-scores vs. Large Vanilla.

Before: Large z used Small's per-task SD_seed (Large had only seed 0 at 2k-16k).
Now:    Large Scratch (lr=3e-4) has seeds 0,1,2 at every budget 2k..64k, so
        SD_seed_Large[task] = sqrt( mean_N var_{s0,s1,s2}(score) ),  N in 2k..64k (ddof=1)
        -- same pooling formula as Small (mean of per-budget variances).
        Only the Scratch arm has 3 seeds; CPT lr=3e-4 is seed 0 only.

z[task, N] = sgn * (score - vanilla_large[task]) / SD_seed_Large[task]
  (sgn=+1 for higher-is-better, -1 for lower-is-better; SD of raw scores == SD of
   score-minus-vanilla because the vanilla reference is a constant.)

Outputs (results/rq1_large/seed_sd_z/):
  seed_sd_large_vs_small.csv     per-task SD_seed_Large, SD_seed_Small, ratio
  z_per_task_large_own_sd.csv    per checkpoint x task: score, z_own (Large SD), z_small (Small SD)
  z_pooled_large_own_sd.csv      7-task mean z per arm x N (+ best-so-far), both SD conventions
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LARGE_CSV = ROOT / "results/unified/rq1_large_per_checkpoint_7tasks.csv"
SMALL_CSV = ROOT / "results/unified/rq1_small_7tasks_3seed_summary.csv"
VAN_CSV = ROOT / "results/unified/v3_scaling_7tasks_comparison.csv"
OUT = ROOT / "results/rq1_large/seed_sd_z"

TASKS = ["tep", "sk_chemical", "hydraulic_system", "turning_chatter", "samyang", "coal_fired_boiler", "mcmaster"]
SMALL_KEY = {"turning_chatter": "turning_chatter_fw", "mcmaster": "mcmaster_soc"}
SEED_BUDGETS = [2000, 4000, 8000, 16000, 32000, 64000]
ARMS = {  # name -> (arm, lr, seeds)
    "cpt_lr3e-4_s0": ("cpt", "3e-4", [0]),
    "scratch_lr3e-4_mean3": ("scratch", "3e-4", [0, 1, 2]),
    "scratch_lr3e-4_s0": ("scratch", "3e-4", [0]),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(LARGE_CSV)
    L["lr"] = L["lr"].astype(str)
    van = pd.read_csv(VAN_CSV)
    van = van[van["size"] == "large"].set_index("task")
    sgn = {t: (+1 if van.loc[t, "direction"] == "higher" else -1) for t in TASKS}
    v0 = {t: float(van.loc[t, "vanilla_mean"]) for t in TASKS}

    # --- SD_seed_Large from Scratch s0-s2 ---
    scr = L[(L.arm == "scratch") & (L.lr == "3e-4") & L.train_seed.isin([0, 1, 2]) & L.steps.isin(SEED_BUDGETS)]
    S = pd.read_csv(SMALL_CSV)
    rows = []
    for t in TASKS:
        g = scr[scr.task == t].groupby("steps")["mean"]
        assert (g.count() == 3).all() and len(g.count()) == len(SEED_BUDGETS), f"incomplete seeds for {t}"
        sd_l = float(np.sqrt(g.var(ddof=1).mean()))
        s = S[S.task == SMALL_KEY.get(t, t)]
        sd_s = float(np.sqrt(np.mean(np.concatenate([s.A1_sd.values ** 2, s.A2_sd.values ** 2]))))
        rows.append(dict(task=t, sd_seed_large=sd_l, sd_seed_small=sd_s, ratio_large_over_small=sd_l / sd_s,
                         n_budgets=len(SEED_BUDGETS), large_source="scratch lr3e-4 s0-s2, 2k-64k",
                         small_source="A1+A2 lr1e-3 s0-s2, 2k-128k"))
    sd = pd.DataFrame(rows).set_index("task")
    sd.to_csv(OUT / "seed_sd_large_vs_small.csv")

    # --- per-task z ---
    per = []
    for name, (arm, lr, seeds) in ARMS.items():
        sub = L[(L.arm == arm) & (L.lr == lr) & L.train_seed.isin(seeds)]
        for (n, t), g in sub.groupby(["steps", "task"]):
            if t not in TASKS or g.train_seed.nunique() != len(seeds):
                continue
            val = float(g["mean"].mean())
            d = sgn[t] * (val - v0[t])
            per.append(dict(run=name, N=int(n), task=t, score=val, vanilla=v0[t],
                            z_own=d / sd.loc[t, "sd_seed_large"], z_small=d / sd.loc[t, "sd_seed_small"]))
    per = pd.DataFrame(per).sort_values(["run", "N", "task"])
    per.to_csv(OUT / "z_per_task_large_own_sd.csv", index=False)

    # --- pooled 7-task mean z + best-so-far ---
    pooled = []
    for name, g in per.groupby("run"):
        cnt = g.groupby("N").task.nunique()
        m = g.groupby("N")[["z_own", "z_small"]].mean()[cnt == len(TASKS)].sort_index()
        m["z_own_bsf"] = np.maximum.accumulate(m.z_own.values)
        m["z_small_bsf"] = np.maximum.accumulate(m.z_small.values)
        m.insert(0, "run", name)
        pooled.append(m.reset_index())
    pooled = pd.concat(pooled)
    pooled.to_csv(OUT / "z_pooled_large_own_sd.csv", index=False)

    pd.set_option("display.width", 200)
    print("== SD_seed (Large own vs Small) ==")
    print(sd[["sd_seed_large", "sd_seed_small", "ratio_large_over_small"]].round(4))
    print("\n== 7-task mean z vs Large vanilla (own SD | Small SD) ==")
    print(pooled.pivot(index="N", columns="run", values="z_own").round(2))
    print(pooled.pivot(index="N", columns="run", values="z_small").round(2))
    d = pooled.pivot(index="N", columns="run", values="z_own")
    print("\n== CPT s0 - Scratch 3-seed mean (own-SD z) ==")
    print((d["cpt_lr3e-4_s0"] - d["scratch_lr3e-4_mean3"]).dropna().round(2))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
