#!/usr/bin/env python3
"""Collect RQ2 data-scaling & fixed-mask probe results into results/unified/ and emit numerical summary tables.

Safe read-only over existing runs; writes new unified CSVs atomically with mask_mode & data_frac columns,
updates ANALYSIS_MANIFEST.md (when --update-manifest is passed), and emits numerical tables (no interpretation):
  - Implementation Difference Estimate: full 2k & 4k (fixed - existing random s0) val loss for A1 & A2
  - Table A: Mask penalty (fixed - random val loss) for A1 & A2, 1/8 (1k..32k) & full (2k..32k) with epochs
  - Table B: 64k val loss + canonical 7-task downstream (1/8 64k s0 vs full 64k 3-seed mean & s0, A1 & A2)
  - Table C: Memorization diagnostic (50k train windows, A1 & A2, fixed vs random s0 controls)
  - Table D: Full canonical 7-task downstream pivot across all evaluated probe checkpoints
"""
import argparse
import json
import os
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PRJ = Path("/mnt/workspace/jaechan_lee/project")
CPT_ROOT = PRJ / "cpt_vs_scratch"
HERE = Path(__file__).resolve().parent
REPO = Path("/mnt/workspace/jaechan_lee/cpt_vs_scratch")
UNIFIED = REPO / "results/unified"
MANIFEST = REPO / "ANALYSIS_MANIFEST.md"

KST = timezone(timedelta(hours=9))
SPE_0125 = 1507916 // 2048   # 736 steps/epoch
SPE_1000 = 12063328 // 2048  # 5890 steps/epoch

FULL_64K_3SEED_REF = {
    "A1": 0.22351,
    "A2": 0.22496,
}

TASK_ORDER = [
    "tep", "sk_chemical", "hydraulic_system", "samyang",
    "coal_fired_boiler", "turning_chatter", "mcmaster",
]

TABLE7_TASKS = [
    ("tep", "classification", "macro_f1", "up"),
    ("sk_chemical", "classification", "macro_f1", "up"),
    ("hydraulic_system", "classification", "macro_f1", "up"),
    ("samyang", "forecasting", "mse", "down"),
    ("coal_fired_boiler", "forecasting", "mse", "down"),
]


def _atomic_to_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _extract_metric(d: dict, mkey: str) -> float:
    if mkey in d and d[mkey] is not None:
        return float(d[mkey])
    if isinstance(d.get("test"), dict) and mkey in d["test"]:
        return float(d["test"][mkey])
    raise KeyError(f"Metric {mkey} not found in keys={list(d.keys())}")


def _steps_to_epochs(steps: int, data_frac: float) -> float:
    spe = SPE_0125 if data_frac < 0.5 else SPE_1000
    return steps / spe


def _parse_probe_label(label: str):
    m = re.match(r"(fixed|ext64k)_f([0-9.]+)_(A1|A2)_s(\d+)_N(\d+)$", label)
    if not m:
        return None
    prefix, frac_s, arm_code, seed_s, steps_s = m.groups()
    return {
        "mask_mode": "fixed" if prefix == "fixed" else "random",
        "data_frac": float(frac_s),
        "arm": "cpt" if arm_code == "A1" else "scratch",
        "arm_code": arm_code,
        "lr": "1e-3",
        "train_seed": int(seed_s),
        "steps": int(steps_s),
    }


def _read_val_jsonl(path: Path) -> dict:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("val_loss") is not None:
            out[(rec["phase"], int(rec["step"]))] = float(rec["val_loss"])
    return out


def collect_val_losses() -> pd.DataFrame:
    rows = []
    run_specs = [
        # New probe runs (A1 & A2)
        ("fixed_f0.125_A1_s0", "fixed", 0.125, "cpt", "A1", "1e-3", 0, HERE / "runs/fixed_f0.125_A1_s0/logs/val_full.jsonl"),
        ("fixed_f1.0_A1_s0", "fixed", 1.0, "cpt", "A1", "1e-3", 0, HERE / "runs/fixed_f1.0_A1_s0/logs/val_full.jsonl"),
        ("ext64k_f0.125_A1_s0", "random", 0.125, "cpt", "A1", "1e-3", 0, HERE / "runs/ext64k_f0.125_A1_s0/logs/val_full.jsonl"),
        ("fixed_f0.125_A2_s0", "fixed", 0.125, "scratch", "A2", "1e-3", 0, HERE / "runs/fixed_f0.125_A2_s0/logs/val_full.jsonl"),
        ("fixed_f1.0_A2_s0", "fixed", 1.0, "scratch", "A2", "1e-3", 0, HERE / "runs/fixed_f1.0_A2_s0/logs/val_full.jsonl"),
        ("ext64k_f0.125_A2_s0", "random", 0.125, "scratch", "A2", "1e-3", 0, HERE / "runs/ext64k_f0.125_A2_s0/logs/val_full.jsonl"),
        # Existing random s0 baselines (read-only)
        ("f0.125_A1_s0", "random", 0.125, "cpt", "A1", "1e-3", 0, CPT_ROOT / "data_scaling_125/runs/f0.125_A1_s0/logs/val_full.jsonl"),
        ("f0.125_A2_s0", "random", 0.125, "scratch", "A2", "1e-3", 0, CPT_ROOT / "data_scaling_125/runs/f0.125_A2_s0/logs/val_full.jsonl"),
        ("A1_s0_lr1e-3", "random", 1.0, "cpt", "A1", "1e-3", 0, CPT_ROOT / "train/runs/main/A1_s0_lr1e-3/logs/val_full.jsonl"),
        ("A2_s0_lr1e-3", "random", 1.0, "scratch", "A2", "1e-3", 0, CPT_ROOT / "train/runs/main/A2_s0_lr1e-3/logs/val_full.jsonl"),
    ]
    for run_name, mask_mode, data_frac, arm, arm_code, lr, seed, vf in run_specs:
        vals = _read_val_jsonl(vf)
        for (phase, step), vl in sorted(vals.items()):
            rows.append({
                "run": run_name,
                "mask_mode": mask_mode,
                "data_frac": data_frac,
                "arm": arm,
                "arm_code": arm_code,
                "lr": lr,
                "train_seed": seed,
                "phase": phase,
                "step": step,
                "epochs": round(_steps_to_epochs(step, data_frac), 3),
                "val_loss": vl,
            })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["arm_code", "mask_mode", "data_frac", "train_seed", "phase", "step"]).reset_index(drop=True)
    return df


def collect_memorization() -> pd.DataFrame | None:
    dfs = []
    for fn in ("memorization_diagnostic_A1.csv", "memorization_diagnostic_A2.csv", "memorization_diagnostic.csv"):
        p = HERE / "results" / fn
        if p.exists():
            dfs.append(pd.read_csv(p))
    if not dfs:
        return None
    df = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["label"], keep="first")
    return df.sort_values(["arm_code", "mask_mode", "data_frac", "steps"]).reset_index(drop=True)


def collect_7tasks() -> pd.DataFrame:
    res_root = HERE / "results"
    eval_main = res_root / "eval_main"
    mcm_res = res_root / "mcm_res"
    tc_oof = res_root / "turning_chatter_q2/oof"

    labels = set()
    if eval_main.exists():
        labels.update(d.name for d in eval_main.iterdir() if d.is_dir())
    if mcm_res.exists():
        labels.update(p.stem for p in mcm_res.glob("*.json"))
    if tc_oof.exists():
        labels.update(p.stem.removeprefix("emb__") for p in tc_oof.glob("emb__*.json"))

    rows = []
    for lab in sorted(labels):
        meta = _parse_probe_label(lab)
        if meta is None:
            continue
        for task, kind, mkey, direction in TABLE7_TASKS:
            vals = []
            for hs in (42, 43, 44):
                f = eval_main / lab / f"seed_{hs}" / task / "results.json"
                if f.exists():
                    vals.append(_extract_metric(json.loads(f.read_text()), mkey))
            if vals:
                rows.append({
                    "label": lab,
                    "size": "small",
                    **meta,
                    "task": task,
                    "metric_name": mkey,
                    "direction": direction,
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                    "n_eval_units": len(vals),
                    "protocol": "table7_linear_3seeds",
                    "source": "rq2_data_scaling_probe/eval_main",
                })
        tc_f = tc_oof / f"emb__{lab}.json"
        if tc_f.exists():
            d = json.loads(tc_f.read_text())
            reps = d.get("chunk_fw_reps", [])
            rows.append({
                "label": lab,
                "size": "small",
                **meta,
                "task": "turning_chatter",
                "metric_name": "chunk_fw",
                "direction": "up",
                "mean": float(d["chunk_fw_mean"]),
                "sd": float(d["chunk_fw_sd"]),
                "n_eval_units": len(reps) or 10,
                "protocol": "turning_chatter_q2",
                "source": "rq2_data_scaling_probe/turning_chatter_q2",
            })
        mc_f = mcm_res / f"{lab}.json"
        if mc_f.exists():
            md = json.loads(mc_f.read_text())
            cell_maes = [float(v["test_mae"]) for v in md.get("cells", {}).values()]
            rows.append({
                "label": lab,
                "size": "small",
                **meta,
                "task": "mcmaster",
                "metric_name": "cell_macro_mae",
                "direction": "down",
                "mean": float(md["cell_macro_mae"]),
                "sd": float(np.std(cell_maes, ddof=1)) if len(cell_maes) > 1 else np.nan,
                "n_eval_units": len(cell_maes) or 3,
                "protocol": "mcmaster_loco_ridge",
                "source": "rq2_data_scaling_probe/mcm_res",
            })

    cols = [
        "label", "size", "mask_mode", "data_frac", "arm", "arm_code", "lr", "train_seed", "steps",
        "task", "metric_name", "direction", "mean", "sd", "n_eval_units", "protocol", "source",
    ]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.sort_values(["arm_code", "mask_mode", "data_frac", "train_seed", "steps", "task"]).reset_index(drop=True)
    return df


def _load_full_64k_downstream_refs():
    """Returns dict[(arm_code, task)] -> (full_3seed_mean, full_s0_val) from existing unified CSVs."""
    refs_3s = {}
    p_3s = UNIFIED / "rq1_small_7tasks_3seed_summary.csv"
    alias = {"turning_chatter_fw": "turning_chatter", "mcmaster_soc": "mcmaster"}
    if p_3s.exists():
        df = pd.read_csv(p_3s)
        sub = df[df["N"] == 64000]
        for _, r in sub.iterrows():
            t = alias.get(str(r["task"]), str(r["task"]))
            refs_3s[("A1", t)] = float(r["A1_mean"])
            refs_3s[("A2", t)] = float(r["A2_mean"])

    refs_s0 = {}
    p_pc = UNIFIED / "rq1_small_per_checkpoint_7tasks.csv"
    if p_pc.exists():
        df = pd.read_csv(p_pc)
        sub = df[(df["lr"] == "1e-3") & (df["train_seed"] == 0) & (df["steps"] == 64000) & (df["arm"].isin(["A1", "A2"]))]
        for _, r in sub.iterrows():
            refs_s0[(str(r["arm"]), str(r["task"]))] = float(r["mean"])
    return refs_3s, refs_s0


def build_summary_markdown(df_val: pd.DataFrame, df_memo: pd.DataFrame | None, df_7t: pd.DataFrame) -> str:
    lines = []
    lines.append("# RQ2 Data-Scaling & Fixed-Mask Probe — Numerical Summary\n")
    lines.append(f"Generated: {datetime.now(KST).strftime('%Y-%m-%d %H:%M KST')}\n")

    def get_decay(run_name, step):
        if not len(df_val):
            return None
        sub = df_val[(df_val["run"] == run_name) & (df_val["phase"] == f"decay_N{step:06d}")]
        return float(sub["val_loss"].iloc[0]) if len(sub) else None

    # 0) Implementation Difference Estimate (full 2k & 4k, < 1 epoch)
    lines.append("## 구현 차이 추정치: Full 2k·4k (`fixed - 기존 random s0` val loss, < 1 epoch)\n")
    lines.append("| arm | data_frac | steps | epochs | random_s0 (기존) | fixed_s0 (FastT5) | delta (fixed - random) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm_code, arm_name in [("A1", "CPT (A1)"), ("A2", "Scratch (A2)")]:
        for b in (2000, 4000):
            ep = _steps_to_epochs(b, 1.0)
            vr = get_decay(f"{arm_code}_s0_lr1e-3", b)
            vf = get_decay(f"fixed_f1.0_{arm_code}_s0", b)
            vr_s = f"{vr:.5f}" if vr is not None else "-"
            vf_s = f"{vf:.5f}" if vf is not None else "-"
            d_s = f"{(vf - vr):+.5f}" if (vr is not None and vf is not None) else "-"
            lines.append(f"| {arm_name} | 1 | {b} | {ep:.2f} | {vr_s} | {vf_s} | {d_s} |")

    # A) Fixed - Random Val Loss Penalty by Arm, data_frac, budget (with epochs)
    lines.append("\n## A) Fixed vs Random Val Loss 손해 (`fixed - random`, seed 0)\n")
    lines.append("| arm | data_frac | steps | epochs | random_s0 | fixed_s0 | delta (fixed - random) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm_code, arm_name in [("A1", "CPT (A1)"), ("A2", "Scratch (A2)")]:
        for frac, fixed_run, rand_run, budgets in [
            (0.125, f"fixed_f0.125_{arm_code}_s0", f"f0.125_{arm_code}_s0", [1000, 2000, 4000, 8000, 16000, 32000]),
            (1.0, f"fixed_f1.0_{arm_code}_s0", f"{arm_code}_s0_lr1e-3", [2000, 4000, 8000, 16000, 32000]),
        ]:
            for b in budgets:
                ep = _steps_to_epochs(b, frac)
                vr = get_decay(rand_run, b)
                vf = get_decay(fixed_run, b)
                vr_s = f"{vr:.5f}" if vr is not None else "-"
                vf_s = f"{vf:.5f}" if vf is not None else "-"
                d_s = f"{(vf - vr):+.5f}" if (vr is not None and vf is not None) else "-"
                lines.append(f"| {arm_name} | {frac:g} | {b} | {ep:.2f} | {vr_s} | {vf_s} | {d_s} |")

    # B-1) 64k Val Loss
    lines.append("\n## B-1) 64k Val Loss: 1/8 (s0, 86.96 ep) vs Full (10.87 ep)\n")
    lines.append("| arm | 1/8 32k (s0) | 1/8 64k (s0) | full 64k (3-seed mean) | delta (1/8 - full_3seed) | full 64k (s0) | delta (1/8 - full_s0) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for arm_code, arm_name in [("A1", "CPT (A1)"), ("A2", "Scratch (A2)")]:
        v125_32 = get_decay(f"f0.125_{arm_code}_s0", 32000)
        v125_64 = get_decay(f"ext64k_f0.125_{arm_code}_s0", 64000)
        vfull_3s = FULL_64K_3SEED_REF[arm_code]
        vfull_s0 = get_decay(f"{arm_code}_s0_lr1e-3", 64000)
        s_32 = f"{v125_32:.5f}" if v125_32 is not None else "-"
        s_64 = f"{v125_64:.5f}" if v125_64 is not None else "-"
        d_3s = f"{(v125_64 - vfull_3s):+.5f}" if v125_64 is not None else "-"
        s_fs0 = f"{vfull_s0:.5f}" if vfull_s0 is not None else "-"
        d_s0 = f"{(v125_64 - vfull_s0):+.5f}" if (v125_64 is not None and vfull_s0 is not None) else "-"
        lines.append(f"| {arm_name} | {s_32} | {s_64} | {vfull_3s:.5f} | {d_3s} | {s_fs0} | {d_s0} |")

    # B-2) 64k Canonical 7-Task Downstream
    refs_3s, refs_s0 = _load_full_64k_downstream_refs()
    lines.append("\n## B-2) 64k Canonical 7-Task Downstream: 1/8 (s0) vs Full (3-seed mean & s0)\n")
    lines.append("| arm | task | 1/8 64k (s0) | full 64k (3-seed mean) | delta (1/8 - full_3seed) | full 64k (s0) | delta (1/8 - full_s0) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for arm_code, arm_name in [("A1", "CPT (A1)"), ("A2", "Scratch (A2)")]:
        for t in TASK_ORDER:
            v125 = None
            if len(df_7t):
                sub = df_7t[(df_7t["label"] == f"ext64k_f0.125_{arm_code}_s0_N64000") & (df_7t["task"] == t)]
                if len(sub):
                    v125 = float(sub["mean"].iloc[0])
            r3 = refs_3s.get((arm_code, t))
            rs0 = refs_s0.get((arm_code, t))
            s125 = f"{v125:.4f}" if v125 is not None else "-"
            sr3 = f"{r3:.4f}" if r3 is not None else "-"
            dr3 = f"{(v125 - r3):+.4f}" if (v125 is not None and r3 is not None) else "-"
            srs0 = f"{rs0:.4f}" if rs0 is not None else "-"
            drs0 = f"{(v125 - rs0):+.4f}" if (v125 is not None and rs0 is not None) else "-"
            lines.append(f"| {arm_name} | {t} | {s125} | {sr3} | {dr3} | {srs0} | {drs0} |")

    # C) Memorization Diagnostic
    if df_memo is not None and len(df_memo):
        lines.append("\n## C) 암기 진단 (50,000 train windows: (a) fixed mask, (b) fresh mask)\n")
        lines.append("| arm | mask_mode | data_frac | steps | epochs | (a) mse_fixed | (b) mse_fresh | (b) - (a) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for _, r in df_memo.sort_values(["arm_code", "mask_mode", "data_frac", "steps"]).iterrows():
            lines.append(
                f"| {r['arm_code']} | {r['mask_mode']} | {r['data_frac']:g} | {int(r['steps'])} | {r['epochs']:.2f} | "
                f"{r['mse_fixed_mask']:.6f} | {r['mse_fresh_mask']:.6f} | {r['memo_gap_b_minus_a']:+.6f} |"
            )

    # D) Canonical 7-Task Pivot across all probe checkpoints
    if len(df_7t):
        lines.append("\n## D) Canonical 7-Task Downstream (All Probe Checkpoints)\n")
        piv = df_7t.pivot_table(index=["arm_code", "mask_mode", "data_frac", "steps"], columns="task", values="mean")
        cols = [t for t in TASK_ORDER if t in piv.columns]
        piv = piv[cols]
        lines.append("| arm | mask_mode | data_frac | steps | " + " | ".join(cols) + " |")
        lines.append("|---|---|---:|---:|" + "---:|" * len(cols))
        for (ac, mm, df_v, st), row in piv.iterrows():
            vals = " | ".join(f"{row[t]:.4f}" if pd.notna(row[t]) else "-" for t in cols)
            lines.append(f"| {ac} | {mm} | {df_v:g} | {st} | {vals} |")

    return "\n".join(lines) + "\n"


def update_manifest():
    if not MANIFEST.exists():
        print(f"WARN: {MANIFEST} not found; skipping manifest update.")
        return
    txt = MANIFEST.read_text()
    marker = "rq2_data_scaling_probe_per_checkpoint_7tasks.csv"
    new_rows = (
        "| `rq2_data_scaling_probe_per_checkpoint_7tasks.csv` | Checkpoint × Task (`mask_mode ∈ {fixed,random}`, `data_frac ∈ {0.125,1.0}`) | "
        "`label, size, mask_mode, data_frac, arm, arm_code, lr, train_seed, steps, task, metric_name, direction, mean, sd, n_eval_units, protocol, source` | "
        "**RQ2 Data-Scaling & Fixed-Mask Probe (Small, A1/A2, s0)** — Fixed-mask 1/8 (`1k–32k`) & Full (`2k–32k`) + 1/8 64k extension (`A1/A2`), canonical 7 tasks |\n"
        "| `rq2_data_scaling_probe_val_loss.csv` | Run × Phase × Step (`mask_mode`, `data_frac`) | "
        "`run, mask_mode, data_frac, arm, arm_code, lr, train_seed, phase, step, epochs, val_loss` | "
        "**RQ2 Data-Scaling & Fixed-Mask Full-Val Loss** — Fixed vs. Random (`1/8` & `1.0`, `A1/A2`) + `1/8` 64k extension on 750,923-window val set |\n"
        "| `rq2_data_scaling_probe_memorization.csv` | Checkpoint (`fixed` & `random` s0 control, `A1/A2`) | "
        "`label, mask_mode, data_frac, arm, arm_code, lr, train_seed, steps, epochs, n_windows, mse_fixed_mask, mse_fresh_mask, memo_gap_b_minus_a` | "
        "**RQ2 Fixed-Mask Memorization Diagnostic** — 50,000 fixed-seed train windows, `(b) fresh - (a) fixed` MSE gap |\n"
    )
    if marker not in txt:
        anchor = "| `rq1_small_data_scaling_125_per_checkpoint_7tasks.csv`"
        idx = txt.find(anchor)
        if idx != -1:
            eol = txt.find("\n", idx) + 1
            txt = txt[:eol] + new_rows + txt[eol:]
        else:
            txt = txt + "\n" + new_rows
    now_kst = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    txt = re.sub(r"Last refreshed: \*\*[^*]+\*\*", f"Last refreshed: **{now_kst}**", txt, count=1)
    MANIFEST.write_text(txt)
    print(f"Updated {MANIFEST} ({now_kst})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--update-manifest", action="store_true", help="Also add new unified CSV entries to ANALYSIS_MANIFEST.md")
    args = ap.parse_args()

    UNIFIED.mkdir(parents=True, exist_ok=True)
    df_val = collect_val_losses()
    df_7t = collect_7tasks()
    df_memo = collect_memorization()

    if len(df_val):
        p_val = UNIFIED / "rq2_data_scaling_probe_val_loss.csv"
        _atomic_to_csv(df_val, p_val)
        print(f"Wrote {p_val} ({len(df_val)} rows)", flush=True)
    if len(df_7t):
        p_7t = UNIFIED / "rq2_data_scaling_probe_per_checkpoint_7tasks.csv"
        _atomic_to_csv(df_7t, p_7t)
        print(f"Wrote {p_7t} ({len(df_7t)} rows, {df_7t['label'].nunique()} ckpts)", flush=True)
    if df_memo is not None and len(df_memo):
        p_memo = UNIFIED / "rq2_data_scaling_probe_memorization.csv"
        _atomic_to_csv(df_memo, p_memo)
        print(f"Wrote {p_memo} ({len(df_memo)} rows)", flush=True)

    md = build_summary_markdown(df_val, df_memo, df_7t)
    sum_path = HERE / "results/summary_tables.md"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_md = sum_path.with_name(sum_path.name + f".{os.getpid()}.tmp")
    tmp_md.write_text(md)
    os.replace(tmp_md, sum_path)
    print("\n" + md, flush=True)

    if args.update_manifest:
        update_manifest()


if __name__ == "__main__":
    main()
