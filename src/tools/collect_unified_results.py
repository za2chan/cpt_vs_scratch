#!/usr/bin/env python3
"""Refresh tidy, analysis-ready unified CSV tables in results/unified/.

Safe read-only aggregator over /mnt/workspace/jaechan_lee/project (never modifies source runs).
Re-run this script anytime after ongoing Large jobs finish to refresh rq1_large_per_checkpoint_7tasks.csv.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

PRJ = Path("/mnt/workspace/jaechan_lee/project")
BRAIN_2023 = Path("/mnt/workspace/jaechan_lee/.gemini/antigravity/brain/2023bf28-43ce-4685-a707-f061412bb730/scratch")
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results/unified"
OUT.mkdir(parents=True, exist_ok=True)

TABLE7_TASKS = [
    ("tep", "classification", "macro_f1", "up"),
    ("sk_chemical", "classification", "macro_f1", "up"),
    ("hydraulic_system", "classification", "macro_f1", "up"),
    ("samyang", "forecasting", "mse", "down"),
    ("coal_fired_boiler", "forecasting", "mse", "down"),
]


def _extract_metric(d: dict, mkey: str) -> float:
    if mkey in d and d[mkey] is not None:
        return float(d[mkey])
    if isinstance(d.get("test"), dict) and mkey in d["test"]:
        return float(d["test"][mkey])
    raise KeyError(f"Metric {mkey} not found in keys={list(d.keys())}")


def _parse_large_label(label: str) -> dict:
    # e.g. large_cpt_lr1e-5_s0_N64000, large_scratch_lr3e-4_s2_N32000
    m = re.match(r"large_(cpt|scratch)_lr([^_]+)_s(\d+)_N(\d+)$", label)
    if m:
        return {"arm": m.group(1), "lr": m.group(2), "train_seed": int(m.group(3)), "steps": int(m.group(4))}
    if label == "vanilla_large":
        return {"arm": "vanilla", "lr": "none", "train_seed": -1, "steps": 0}
    if label == "v3_large":
        return {"arm": "v3_cpt", "lr": "1e-5", "train_seed": 42, "steps": 11780}
    return {"arm": "other", "lr": "unknown", "train_seed": -1, "steps": -1}


def collect_rq1_large() -> pd.DataFrame:
    large_root = PRJ / "cpt_vs_scratch/large_cpt_64k/results"
    rows = []

    # Include vanilla_large and v3_large reference rows from final_retrain_v3_eval
    v3_sum = PRJ / "final_retrain_v3_eval/results/summary.csv"
    if v3_sum.exists():
        df_v3 = pd.read_csv(v3_sum)
        for _, r in df_v3[df_v3["label"].isin(["vanilla_large", "v3_large"])].iterrows():
            meta = _parse_large_label(r["label"])
            rows.append({
                "label": r["label"],
                "size": "large",
                **meta,
                "task": r["task"],
                "metric_name": r["metric"],
                "direction": "up" if r["task"] in {"tep", "sk_chemical", "hydraulic_system", "turning_chatter"} else "down",
                "mean": float(r["mean"]),
                "sd": float(r["sd"]) if pd.notna(r["sd"]) else np.nan,
                "n_eval_units": int(r["n"]),
                "protocol": "turning_chatter_q2" if r["task"] == "turning_chatter" else ("mcmaster_loco_ridge" if r["task"] == "mcmaster" else "table7_linear_5seeds"),
                "source": "final_retrain_v3_eval",
            })

    # Collect all evaluated Large checkpoints from large_cpt_64k/results
    eval_dir = large_root / "eval_tuned"
    labels = sorted(
        d.name for d in eval_dir.iterdir()
        if d.is_dir() and d.name != "data"
    ) if eval_dir.exists() else []

    for lab in labels:
        meta = _parse_large_label(lab)
        # 5 Table 7 tasks
        for task, kind, mkey, direction in TABLE7_TASKS:
            vals = []
            for seed in (42, 43, 44, 45, 46):
                f = eval_dir / lab / f"seed_{seed}" / task / "results.json"
                if f.exists():
                    vals.append(_extract_metric(json.loads(f.read_text()), mkey))
            if vals:
                rows.append({
                    "label": lab,
                    "size": "large",
                    **meta,
                    "task": task,
                    "metric_name": mkey,
                    "direction": direction,
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                    "n_eval_units": len(vals),
                    "protocol": "table7_linear_5seeds",
                    "source": "large_cpt_64k",
                })
        # Turning Chatter Q2
        tc_meta = large_root / "turning_chatter/oof" / f"emb__{lab}.json"
        if tc_meta.exists():
            d = json.loads(tc_meta.read_text())
            reps = d.get("chunk_fw_reps", [])
            rows.append({
                "label": lab,
                "size": "large",
                **meta,
                "task": "turning_chatter",
                "metric_name": "chunk_fw",
                "direction": "up",
                "mean": float(d["chunk_fw_mean"]),
                "sd": float(d["chunk_fw_sd"]),
                "n_eval_units": len(reps),
                "protocol": "turning_chatter_q2",
                "source": "large_cpt_64k",
            })
        # McMaster LOCO Ridge
        mc_sum = large_root / "mcmaster" / lab / "summary.csv"
        mc_pg = large_root / "mcmaster" / lab / "per_group_metrics.csv"
        if mc_sum.exists():
            srow = pd.read_csv(mc_sum).iloc[0]
            sd_cells = float(pd.read_csv(mc_pg)["mae"].std(ddof=1)) if mc_pg.exists() else np.nan
            rows.append({
                "label": lab,
                "size": "large",
                **meta,
                "task": "mcmaster",
                "metric_name": "cell_macro_mae",
                "direction": "down",
                "mean": float(srow["cell_macro_mae"]),
                "sd": sd_cells,
                "n_eval_units": 3,
                "protocol": "mcmaster_loco_ridge",
                "source": "large_cpt_64k",
            })

    df = pd.DataFrame(rows).sort_values(["arm", "lr", "train_seed", "steps", "task"]).reset_index(drop=True)
    df.to_csv(OUT / "rq1_large_per_checkpoint_7tasks.csv", index=False)

    # Also collect Large 100% pretraining full-val loss logs (runs/*/logs/val_full.jsonl)
    vrows_100 = []
    runs_dir = PRJ / "cpt_vs_scratch/large_cpt_64k/runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            vf = rdir / "logs/val_full.jsonl"
            if not vf.exists():
                continue
            m = re.match(r"large_(cpt|scratch)_lr([^_]+)_s(\d+)(?:_early)?$", rdir.name)
            arm = m.group(1) if m else rdir.name
            lr = m.group(2) if m else "unknown"
            seed = int(m.group(3)) if m else -1
            for line in vf.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("val_loss") is None:
                    continue
                vrows_100.append({
                    "run": rdir.name,
                    "data_frac": 1.0,
                    "arm": arm,
                    "lr": lr,
                    "train_seed": seed,
                    "phase": rec["phase"],
                    "step": int(rec["step"]),
                    "val_loss": float(rec["val_loss"]),
                })
    if vrows_100:
        df_v100 = pd.DataFrame(vrows_100).drop_duplicates(
            subset=["arm", "lr", "train_seed", "phase", "step"]
        ).sort_values(["arm", "lr", "train_seed", "phase", "step"]).reset_index(drop=True)
        (REPO / "results/rq1_large").mkdir(parents=True, exist_ok=True)
        df_v100.to_csv(REPO / "results/rq1_large/val_loss_large_100pct.csv", index=False)
    return df


def _parse_large_ds125_label(label: str) -> dict:
    # e.g. large_f0.125_cpt_lr3e-4_s0_N32000
    m = re.match(r"large_f([0-9.]+)_(cpt|scratch)_lr([^_]+)_s(\d+)_N(\d+)$", label)
    if m:
        return {
            "data_frac": float(m.group(1)),
            "arm": m.group(2),
            "lr": m.group(3),
            "train_seed": int(m.group(4)),
            "steps": int(m.group(5)),
        }
    return {"data_frac": 0.125, "arm": "other", "lr": "unknown", "train_seed": -1, "steps": -1}


def collect_rq1_large_data_scaling_125() -> pd.DataFrame:
    ds_root = PRJ / "cpt_vs_scratch/large_data_scaling_125"
    res_root = ds_root / "results"
    eval_dir = res_root / "eval_tuned"
    rows = []

    labels = sorted(
        d.name for d in eval_dir.iterdir()
        if d.is_dir() and d.name != "data"
    ) if eval_dir.exists() else []

    for lab in labels:
        meta = _parse_large_ds125_label(lab)
        # 5 Table 7 tasks
        for task, kind, mkey, direction in TABLE7_TASKS:
            vals = []
            for seed in (42, 43, 44, 45, 46):
                f = eval_dir / lab / f"seed_{seed}" / task / "results.json"
                if f.exists():
                    vals.append(_extract_metric(json.loads(f.read_text()), mkey))
            if vals:
                rows.append({
                    "label": lab,
                    "size": "large",
                    **meta,
                    "task": task,
                    "metric_name": mkey,
                    "direction": direction,
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                    "n_eval_units": len(vals),
                    "protocol": "table7_linear_5seeds",
                    "source": "large_data_scaling_125",
                })
        # Turning Chatter Q2
        tc_meta = res_root / "turning_chatter/oof" / f"emb__{lab}.json"
        if tc_meta.exists():
            d = json.loads(tc_meta.read_text())
            reps = d.get("chunk_fw_reps", [])
            rows.append({
                "label": lab,
                "size": "large",
                **meta,
                "task": "turning_chatter",
                "metric_name": "chunk_fw",
                "direction": "up",
                "mean": float(d["chunk_fw_mean"]),
                "sd": float(d["chunk_fw_sd"]),
                "n_eval_units": len(reps),
                "protocol": "turning_chatter_q2",
                "source": "large_data_scaling_125",
            })
        # McMaster LOCO Ridge
        mc_sum = res_root / "mcmaster" / lab / "summary.csv"
        mc_pg = res_root / "mcmaster" / lab / "per_group_metrics.csv"
        if mc_sum.exists():
            srow = pd.read_csv(mc_sum).iloc[0]
            sd_cells = float(pd.read_csv(mc_pg)["mae"].std(ddof=1)) if mc_pg.exists() else np.nan
            rows.append({
                "label": lab,
                "size": "large",
                **meta,
                "task": "mcmaster",
                "metric_name": "cell_macro_mae",
                "direction": "down",
                "mean": float(srow["cell_macro_mae"]),
                "sd": sd_cells,
                "n_eval_units": 3,
                "protocol": "mcmaster_loco_ridge",
                "source": "large_data_scaling_125",
            })

    df = pd.DataFrame(rows).sort_values(["arm", "lr", "train_seed", "steps", "task"]).reset_index(drop=True)
    df.to_csv(OUT / "rq1_large_data_scaling_125_per_checkpoint_7tasks.csv", index=False)

    # Also save val_loss_large_0125.csv under results/rq1_large/data_scaling_125/
    sec_out = REPO / "results/rq1_large/data_scaling_125"
    sec_out.mkdir(parents=True, exist_ok=True)

    vrows = []
    runs_dir = ds_root / "runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            vf = rdir / "logs/val_full.jsonl"
            if not vf.exists():
                continue
            m = re.match(r"large_f([0-9.]+)_(cpt|scratch)_lr([^_]+)_s(\d+)$", rdir.name)
            arm = m.group(2) if m else rdir.name
            lr = m.group(3) if m else "unknown"
            seed = int(m.group(4)) if m else -1
            for line in vf.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                vrows.append({
                    "run": rdir.name,
                    "data_frac": 0.125,
                    "arm": arm,
                    "lr": lr,
                    "train_seed": seed,
                    "phase": rec["phase"],
                    "step": int(rec["step"]),
                    "val_loss": float(rec["val_loss"]),
                })
    if vrows:
        df_v125 = pd.DataFrame(vrows).sort_values(["arm", "phase", "step"]).reset_index(drop=True)
        df_v125.to_csv(sec_out / "val_loss_large_0125.csv", index=False)
        v100_p = REPO / "results/rq1_large/val_loss_large_100pct.csv"
        if v100_p.exists():
            df_v100 = pd.read_csv(v100_p, dtype={"lr": str})
            pd.concat([df_v100, df_v125], ignore_index=True).sort_values(
                ["data_frac", "arm", "lr", "train_seed", "phase", "step"]
            ).to_csv(OUT / "rq1_large_val_loss_100_vs_125.csv", index=False)
    return df


def _parse_small_label(label: str) -> dict:
    # e.g. A1_lr1e-3_s0_N64000, A2_lr1e-3_s1_N128000, R_s0, A0, v3_small
    m = re.match(r"(A1|A2)_lr([^_]+)_s(\d+)_N(\d+)$", label)
    if m:
        return {"arm": m.group(1), "lr": m.group(2), "train_seed": int(m.group(3)), "steps": int(m.group(4))}
    m2 = re.match(r"(A1|A2)_s(\d+)_lr([^@]+)@N(\d+)$", label)
    if m2:
        return {"arm": m2.group(1), "lr": m2.group(3), "train_seed": int(m2.group(2)), "steps": int(m2.group(4))}
    m3 = re.match(r"R_s(\d+)$", label)
    if m3:
        return {"arm": "R", "lr": "none", "train_seed": int(m3.group(1)), "steps": 0}
    if label in ("A0", "vanilla_small", "ZERO_BASE"):
        return {"arm": "A0", "lr": "none", "train_seed": -1, "steps": 0}
    if label == "v3_small":
        return {"arm": "v3_cpt", "lr": "1e-5", "train_seed": 42, "steps": 11780}
    return {"arm": "other", "lr": "unknown", "train_seed": -1, "steps": -1}


def collect_rq1_small() -> pd.DataFrame:
    rows = []
    # 1) 5 Table 7 tasks from canonical namespace fb14112cabd84c55
    t7_root = PRJ / "cpt_vs_scratch/eval_tuned/results/fb14112cabd84c55"
    if t7_root.exists():
        for d in sorted(t7_root.iterdir()):
            if not d.is_dir() or d.name == "data":
                continue
            lab = d.name
            meta = _parse_small_label(lab)
            for task, kind, mkey, direction in TABLE7_TASKS:
                vals = []
                for seed in (42, 43, 44):
                    f = d / f"seed_{seed}" / task / "results.json"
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
                        "source": "eval_tuned/fb14112cabd84c55",
                    })

    # 2) Turning Chatter Q2 protocol for Q1 Small (3-seed lr1e-3 + seed0 extended + baselines)
    def _norm_lr(v) -> str:
        s = str(v).strip()
        if s in ("0.001", "1e-3", "1e-03"):
            return "1e-3"
        if s in ("0.0001", "1e-4", "1e-04"):
            return "1e-4"
        return s

    tc_3seed = PRJ / "turning_chatter_eval/results/q1_on_q2_protocol/q1_lr1e3_3seed_per_seed.csv"
    if tc_3seed.exists():
        for _, r in pd.read_csv(tc_3seed).iterrows():
            lab = f"{r['arm']}_lr1e-3_s{int(r['seed'])}_N{int(r['N'])}"
            rows.append({
                "label": lab,
                "size": "small",
                "arm": r["arm"],
                "lr": "1e-3",
                "train_seed": int(r["seed"]),
                "steps": int(r["N"]),
                "task": "turning_chatter",
                "metric_name": "chunk_fw",
                "direction": "up",
                "mean": float(r["chunk_fw_mean"]),
                "sd": float(r["chunk_fw_rep_sd"]),
                "n_eval_units": 10,
                "protocol": "turning_chatter_q2",
                "source": "turning_chatter_eval/q1_lr1e3_3seed_per_seed.csv",
            })

    tc_csv = PRJ / "turning_chatter_eval/results/q1_on_q2_protocol/q1_per_seed_summary.csv"
    if tc_csv.exists():
        for _, r in pd.read_csv(tc_csv).iterrows():
            lr_s = _norm_lr(r["lr"])
            step = int(r["N"])
            if step == 0:
                continue
            lab = f"{r['arm']}_lr{lr_s}_s{int(r['seed'])}_N{step}"
            rows.append({
                "label": lab,
                "size": "small",
                "arm": r["arm"],
                "lr": lr_s,
                "train_seed": int(r["seed"]),
                "steps": step,
                "task": "turning_chatter",
                "metric_name": "chunk_fw",
                "direction": "up",
                "mean": float(r["chunk_fw_mean"]),
                "sd": float(r["chunk_fw_sd"]),
                "n_eval_units": 10,
                "protocol": "turning_chatter_q2",
                "source": "turning_chatter_eval/q1_per_seed_summary.csv",
            })

    # Add A0 (vanilla_small) and v3_small Turning Chatter Q2 baselines from final_retrain_v3_eval
    v3_sum = PRJ / "final_retrain_v3_eval/results/summary.csv"
    if v3_sum.exists():
        df_v3 = pd.read_csv(v3_sum)
        for v_lab, s_lab, arm in (("vanilla_small", "A0", "A0"), ("v3_small", "v3_small", "v3_cpt")):
            sub = df_v3[(df_v3["label"] == v_lab) & (df_v3["task"] == "turning_chatter")]
            if len(sub):
                r = sub.iloc[0]
                rows.append({
                    "label": s_lab,
                    "size": "small",
                    "arm": arm,
                    "lr": "none" if arm == "A0" else "1e-5",
                    "train_seed": -1 if arm == "A0" else 42,
                    "steps": 0 if arm == "A0" else 11780,
                    "task": "turning_chatter",
                    "metric_name": "chunk_fw",
                    "direction": "up",
                    "mean": float(r["mean"]),
                    "sd": float(r["sd"]),
                    "n_eval_units": int(r["n"]),
                    "protocol": "turning_chatter_q2",
                    "source": "final_retrain_v3_eval/summary.csv",
                })

    # 3) McMaster LOCO Ridge for Q1 Small
    mc_csv = BRAIN_2023 / "results_65dom/mcmaster_all_65dom.csv"
    if not mc_csv.exists():
        mc_csv = REPO / "results/rq1_small/mcmaster/mcmaster_all_65dom.csv"
    if mc_csv.exists():
        mc_df = pd.read_csv(mc_csv)
        if "model" in mc_df.columns:
            mc_df = mc_df[mc_df["model"] == "moment"].copy()
        for _, r in mc_df.iterrows():
            key = str(r.get("key", r.get("encoder", r.get("label", "")))).strip()
            if not key:
                continue
            meta = _parse_small_label(key)
            if meta["arm"] in ("A1", "A2"):
                lab = f"{meta['arm']}_lr{meta['lr']}_s{meta['train_seed']}_N{meta['steps']}"
            else:
                lab = key
            rows.append({
                "label": lab,
                "size": "small",
                **meta,
                "task": "mcmaster",
                "metric_name": "cell_macro_mae",
                "direction": "down",
                "mean": float(r["cell_macro_mae"]),
                "sd": float(np.std([r["mae_m1000"], r["mae_m448-N"], r["mae_m80"]], ddof=1)) if "mae_m1000" in r else np.nan,
                "n_eval_units": 3,
                "protocol": "mcmaster_loco_ridge",
                "source": "results_65dom/mcmaster_all_65dom.csv",
            })

    df = pd.DataFrame(rows).drop_duplicates(subset=["label", "task"]).sort_values(
        ["arm", "lr", "train_seed", "steps", "task"]
    ).reset_index(drop=True)
    df.to_csv(OUT / "rq1_small_per_checkpoint_7tasks.csv", index=False)
    return df


def _score_tc_fw_legacy(pred: np.ndarray, y_tc: np.ndarray, fidx_tc: np.ndarray, n_files: int, cnt: np.ndarray) -> float:
    cell = fidx_tc * 9 + y_tc * 3 + pred.astype(np.int64)
    pb = np.bincount(cell, minlength=n_files * 9).reshape(n_files, 9).astype(np.float64)
    agg = (pb / cnt[:, None]).sum(0).reshape(3, 3)
    tp = np.diag(agg)
    fp, fn = agg.sum(0) - tp, agg.sum(1) - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0)
    return float(f1.mean())


def collect_rq1_small_data_scaling_125() -> pd.DataFrame:
    ds_root = PRJ / "cpt_vs_scratch/data_scaling_125"
    res_root = ds_root / "results"
    eval_main = res_root / "eval_main"
    eval_ext = res_root / "eval_ext"
    mcm_res = res_root / "mcm_res"
    rows = []

    tc_meta_path = PRJ / "cpt_vs_scratch/report/id_ood/test_meta/turning_chatter.npz"
    tc_meta = None
    if tc_meta_path.exists():
        meta = np.load(tc_meta_path)
        y_tc = meta["test_label"].astype(np.int64)
        run_tc = meta["test_run"].astype(np.int64)
        files_tc, fidx_tc = np.unique(run_tc, return_inverse=True)
        tc_meta = (y_tc, fidx_tc, len(files_tc), np.bincount(fidx_tc).astype(np.float64))

    labels = sorted(
        d.name for d in eval_main.iterdir()
        if d.is_dir() and d.name.startswith("f0.125_")
    ) if eval_main.exists() else []

    for lab in labels:
        m = re.match(r"f([0-9.]+)_(A1|A2)_s(\d+)_N(\d+)$", lab)
        if not m:
            continue
        meta_cols = {
            "data_frac": float(m.group(1)),
            "arm": "cpt" if m.group(2) == "A1" else "scratch",
            "arm_code": m.group(2),
            "lr": "1e-3",
            "train_seed": int(m.group(3)),
            "steps": int(m.group(4)),
        }
        # 5 Table 7 tasks (3 head seeds: 42, 43, 44)
        for task, kind, mkey, direction in TABLE7_TASKS:
            vals = []
            for seed in (42, 43, 44):
                f = eval_main / lab / f"seed_{seed}" / task / "results.json"
                if f.exists():
                    vals.append(_extract_metric(json.loads(f.read_text()), mkey))
            if vals:
                rows.append({
                    "label": lab,
                    "size": "small",
                    **meta_cols,
                    "task": task,
                    "metric_name": mkey,
                    "direction": direction,
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                    "n_eval_units": len(vals),
                    "protocol": "table7_linear_3seeds",
                    "source": "data_scaling_125/eval_main",
                })
        # Turning Chatter: prefer canonical Q2 nested CV (turning_chatter_q2/oof/), fallback to legacy eval_ext
        tc_q2 = res_root / "turning_chatter_q2/oof" / f"emb__{lab}.json"
        if tc_q2.exists():
            d = json.loads(tc_q2.read_text())
            reps = d.get("chunk_fw_reps", [])
            rows.append({
                "label": lab,
                "size": "small",
                **meta_cols,
                "task": "turning_chatter",
                "metric_name": "chunk_fw",
                "direction": "up",
                "mean": float(d["chunk_fw_mean"]),
                "sd": float(d["chunk_fw_sd"]),
                "n_eval_units": len(reps) or 10,
                "protocol": "turning_chatter_q2",
                "source": "data_scaling_125/turning_chatter_q2",
            })
        elif tc_meta is not None and (eval_ext / lab).exists():
            y_tc, fidx_tc, n_files, cnt = tc_meta
            vals = []
            for seed in (42, 43, 44):
                pf = eval_ext / lab / f"seed_{seed}/turning_chatter/predictions.npy"
                if pf.exists():
                    vals.append(_score_tc_fw_legacy(np.load(pf), y_tc, fidx_tc, n_files, cnt))
            if vals:
                rows.append({
                    "label": lab,
                    "size": "small",
                    **meta_cols,
                    "task": "turning_chatter",
                    "metric_name": "chunk_fw_legacy",
                    "direction": "up",
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                    "n_eval_units": len(vals),
                    "protocol": "table7_turning_chatter_legacy",
                    "source": "data_scaling_125/eval_ext",
                })
        # McMaster LOCO Ridge
        mf = mcm_res / f"{lab}.json"
        if mf.exists():
            md = json.loads(mf.read_text())
            cell_maes = [float(v["test_mae"]) for v in md.get("cells", {}).values()]
            rows.append({
                "label": lab,
                "size": "small",
                **meta_cols,
                "task": "mcmaster",
                "metric_name": "cell_macro_mae",
                "direction": "down",
                "mean": float(md["cell_macro_mae"]),
                "sd": float(np.std(cell_maes, ddof=1)) if len(cell_maes) > 1 else np.nan,
                "n_eval_units": len(cell_maes) or 3,
                "protocol": "mcmaster_loco_ridge",
                "source": "data_scaling_125/mcm_res",
            })

    df = pd.DataFrame(rows).sort_values(["arm", "train_seed", "steps", "task"]).reset_index(drop=True)
    df.to_csv(OUT / "rq1_small_data_scaling_125_per_checkpoint_7tasks.csv", index=False)

    # Save per-seed val loss & section summaries under results/rq1_small/data_scaling_125/
    sec_out = REPO / "results/rq1_small/data_scaling_125"
    sec_out.mkdir(parents=True, exist_ok=True)
    vrows = []
    runs_dir = ds_root / "runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            vf = rdir / "logs/val_full.jsonl"
            if not vf.exists():
                continue
            m = re.match(r"f([0-9.]+)_(A1|A2)_s(\d+)$", rdir.name)
            if not m:
                continue
            for line in vf.read_text().splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("val_loss") is None:
                    continue
                vrows.append({
                    "run": rdir.name,
                    "data_frac": float(m.group(1)),
                    "arm": "cpt" if m.group(2) == "A1" else "scratch",
                    "arm_code": m.group(2),
                    "lr": "1e-3",
                    "train_seed": int(m.group(3)),
                    "phase": rec["phase"],
                    "step": int(rec["step"]),
                    "val_loss": float(rec["val_loss"]),
                })
    if vrows:
        pd.DataFrame(vrows).sort_values(["arm", "train_seed", "phase", "step"]).to_csv(
            sec_out / "val_loss_small_0125_per_seed.csv", index=False
        )
    for fn in ("summary_0125_per_task.csv", "summary_0125_pooled_z.csv", "val_loss_0125.csv", "bsf_0125_vs_100.json"):
        src = res_root / fn
        if src.exists():
            (sec_out / fn).write_bytes(src.read_bytes())
    if (ds_root / "REPORT.md").exists():
        (sec_out / "REPORT.md").write_bytes((ds_root / "REPORT.md").read_bytes())
    return df


def copy_other_unified():
    # Copy canonical aggregated CSVs into results/unified/ for one-stop agent access
    copies = [
        (PRJ / "turning_chatter_eval/results/q1_on_q2_protocol/bsf_7task/summary_7mfg_2k_to_128k_q2tc.csv",
         OUT / "rq1_small_7tasks_3seed_summary.csv"),
        (PRJ / "final_retrain_v3_eval/results/comparison_vs_vanilla.csv",
         OUT / "v3_scaling_7tasks_comparison.csv"),
        (PRJ / "final_encoder_evaluation/results/final_encoder_evaluation/summary_all_encoders.csv",
         OUT / "rq2_fe_all_encoders_1k_16k.csv"),
        (PRJ / "final_encoder_evaluation/results/scr_ext/long.csv",
         OUT / "rq2_scratch_ext_1k_64k.csv"),
        (PRJ / "final_encoder_evaluation/results/q2_gapfill_seeds/summary.csv",
         OUT / "rq2_mb_3seed_summary.csv"),
        (PRJ / "final_encoder_evaluation/results/q2_unseen5/q2_unseen5_per_checkpoint.csv",
         OUT / "rq2_unseen5_per_checkpoint.csv"),
        (PRJ / "final_encoder_evaluation/results/q2_unseen5/q2_unseen5_3seed_summary.csv",
         OUT / "rq2_unseen5_3seed_summary.csv"),
        (PRJ / "turning_chatter_eval/results/budget_chunk_fw/summary_all.csv",
         OUT / "rq2_turning_chatter_summary_all.csv"),
        (PRJ / "turning_chatter_eval/results/budget_chunk_fw/grid_emb.csv",
         OUT / "rq2_turning_chatter_grid_emb.csv"),
        (PRJ / "rq0_domain_gap_eval/results/summary_long.csv",
         OUT / "rq0_linear_probe_summary.csv"),
        (PRJ / "rq0_domain_gap_eval/results/imputation_summary.csv",
         OUT / "rq0_imputation_summary.csv"),
        (PRJ / "cpt_vs_scratch/large_cpt_64k/results/imputation_forgetting/summary.csv",
         OUT / "rq1_large_imputation_forgetting.csv"),
        (PRJ / "cpt_vs_scratch/imputation_forgetting/results_small/summary_small.csv",
         OUT / "forgetting_small_imputation.csv"),
        (PRJ / "cpt_vs_scratch/imputation_forgetting/results_small_head_refit/summary_small_head_refit.csv",
         OUT / "forgetting_small_head_refit.csv"),
        (PRJ / "cpt_vs_scratch/imputation_forgetting/results_large_head_refit/summary_large_head_refit.csv",
         OUT / "forgetting_large_head_refit.csv"),
        (PRJ / "final_encoder_evaluation/results/q2_unseen5/q2_unseen5_3seed_summary.csv",
         OUT / "rq2_unseen5_3seed_summary.csv"),
    ]
    for src, dst in copies:
        if src.exists():
            dst.write_bytes(src.read_bytes())
        else:
            print(f"WARN optional unified source missing: {src}")


def _parse_large_rq2_label(label: str) -> dict | None:
    # e.g. large_rq2_MB_cpt_lr3e-4_s0_N32000, large_rq2_B_scratch_lr3e-4_s0_N1000
    m = re.match(r"large_rq2_(R|M|B|RM|RB|MB|MB1M|RMB)_(cpt|scratch)_lr([^_]+)_s(\d+)_N(\d+)$", label)
    if not m:
        return None
    return {
        "corpus": m.group(1),
        "arm": m.group(2),
        "lr": m.group(3),
        "train_seed": int(m.group(4)),
        "steps": int(m.group(5)),
    }


def collect_rq2_large() -> tuple[pd.DataFrame, pd.DataFrame]:
    rq2_root = PRJ / "cpt_vs_scratch/large_rq2"
    res_root = rq2_root / "results"
    eval_dir = res_root / "eval_tuned"
    rows = []

    labels = sorted(
        d.name for d in eval_dir.iterdir()
        if d.is_dir() and d.name != "data"
    ) if eval_dir.exists() else []

    for lab in labels:
        meta = _parse_large_rq2_label(lab)
        if meta is None:
            continue
        ckpt_rows = []
        # 5 Table 7 tasks (require all 5 head seeds 42..46 so in-flight evals are excluded)
        for task, kind, mkey, direction in TABLE7_TASKS:
            vals = []
            for seed in (42, 43, 44, 45, 46):
                f = eval_dir / lab / f"seed_{seed}" / task / "results.json"
                if f.exists():
                    vals.append(_extract_metric(json.loads(f.read_text()), mkey))
            if len(vals) == 5:
                ckpt_rows.append({
                    "label": lab,
                    "size": "large",
                    **meta,
                    "task": task,
                    "metric_name": mkey,
                    "direction": direction,
                    "mean": float(np.mean(vals)),
                    "sd": float(np.std(vals, ddof=1)),
                    "n_eval_units": len(vals),
                    "protocol": "table7_linear_5seeds",
                    "source": "large_rq2",
                })
        # Turning Chatter Q2
        tc_meta = res_root / "turning_chatter/oof" / f"emb__{lab}.json"
        if tc_meta.exists():
            d = json.loads(tc_meta.read_text())
            reps = d.get("chunk_fw_reps", [])
            if len(reps) == 10:
                ckpt_rows.append({
                    "label": lab,
                    "size": "large",
                    **meta,
                    "task": "turning_chatter",
                    "metric_name": "chunk_fw",
                    "direction": "up",
                    "mean": float(d["chunk_fw_mean"]),
                    "sd": float(d["chunk_fw_sd"]),
                    "n_eval_units": len(reps),
                    "protocol": "turning_chatter_q2",
                    "source": "large_rq2",
                })
        # McMaster LOCO Ridge
        mc_sum = res_root / "mcmaster" / lab / "summary.csv"
        mc_pg = res_root / "mcmaster" / lab / "per_group_metrics.csv"
        if mc_sum.exists():
            srow = pd.read_csv(mc_sum).iloc[0]
            sd_cells = float(pd.read_csv(mc_pg)["mae"].std(ddof=1)) if mc_pg.exists() else np.nan
            ckpt_rows.append({
                "label": lab,
                "size": "large",
                **meta,
                "task": "mcmaster",
                "metric_name": "cell_macro_mae",
                "direction": "down",
                "mean": float(srow["cell_macro_mae"]),
                "sd": sd_cells,
                "n_eval_units": 3,
                "protocol": "mcmaster_loco_ridge",
                "source": "large_rq2",
            })
        # Emit only complete 7-task checkpoints
        if len(ckpt_rows) == 7:
            rows.extend(ckpt_rows)

    cols = [
        "label", "size", "corpus", "arm", "lr", "train_seed", "steps",
        "task", "metric_name", "direction", "mean", "sd", "n_eval_units", "protocol", "source",
    ]
    df = pd.DataFrame(rows, columns=cols)
    if len(df):
        df = df.sort_values(["corpus", "arm", "lr", "train_seed", "steps", "task"]).reset_index(drop=True)
    df.to_csv(OUT / "rq2_large_per_checkpoint_7tasks.csv", index=False)

    # Collect per-field (R, M, B) validation reconstruction loss from decay checkpoints
    sec_out = REPO / "results/rq2_domain_composition/large_rq2"
    sec_out.mkdir(parents=True, exist_ok=True)
    vrows = []
    ds_rows = []
    runs_dir = rq2_root / "runs"
    if runs_dir.exists():
        for rdir in sorted(runs_dir.iterdir()):
            if not rdir.is_dir() or rdir.name.startswith("."):
                continue
            m = re.match(r"large_rq2_(R|M|B|RM|RB|MB|MB1M|RMB)_(cpt|scratch)_lr([^_]+)_s(\d+)$", rdir.name)
            if not m:
                continue
            corpus, arm, lr, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
            for vf in sorted((rdir / "logs").glob("val_rmb_model_N*.json")):
                bm = re.search(r"N(\d+)\.json$", vf.name)
                if not bm:
                    continue
                steps = int(bm.group(1))
                rec = json.loads(vf.read_text())
                base_rec = {
                    "run": rdir.name,
                    "corpus": corpus,
                    "arm": arm,
                    "lr": lr,
                    "train_seed": seed,
                    "steps": steps,
                    "loss_R": float(rec["loss_R"]),
                    "loss_M": float(rec["loss_M"]),
                    "loss_B": float(rec["loss_B"]),
                    "primary_mean3": float(rec["primary_mean3"]),
                    "pooled_all_val": float(rec["pooled_all_val"]),
                }
                vrows.append(base_rec)
                by_ds = rec.get("by_dataset", {})
                if by_ds:
                    ds_rows.append({**base_rec, **{k: float(v) for k, v in sorted(by_ds.items())}})

    df_val = pd.DataFrame(vrows)
    if len(df_val):
        df_val = df_val.sort_values(["corpus", "arm", "lr", "train_seed", "steps"]).reset_index(drop=True)
        df_val.to_csv(OUT / "rq2_large_val_loss_rmb.csv", index=False)
        df_val.to_csv(sec_out / "val_loss_rmb.csv", index=False)
    if ds_rows:
        pd.DataFrame(ds_rows).sort_values(["corpus", "arm", "lr", "train_seed", "steps"]).to_csv(
            sec_out / "val_loss_rmb_by_dataset.csv", index=False
        )
    return df, df_val


def main():
    df_l = collect_rq1_large()
    df_l125 = collect_rq1_large_data_scaling_125()
    df_s = collect_rq1_small()
    df_s125 = collect_rq1_small_data_scaling_125()
    df_rq2_l, df_rq2_l_val = collect_rq2_large()
    copy_other_unified()
    print(f"rq1_large_per_checkpoint_7tasks.csv                  : {len(df_l)} rows ({df_l['label'].nunique()} checkpoints)")
    print(f"rq1_large_data_scaling_125_per_checkpoint_7tasks.csv : {len(df_l125)} rows ({df_l125['label'].nunique()} checkpoints)")
    print(f"rq1_small_per_checkpoint_7tasks.csv                  : {len(df_s)} rows ({df_s['label'].nunique()} checkpoints)")
    print(f"rq1_small_data_scaling_125_per_checkpoint_7tasks.csv : {len(df_s125)} rows ({df_s125['label'].nunique()} checkpoints)")
    print(f"rq2_large_per_checkpoint_7tasks.csv                  : {len(df_rq2_l)} rows ({df_rq2_l['label'].nunique()} checkpoints)")
    print(f"rq2_large_val_loss_rmb.csv                           : {len(df_rq2_l_val)} rows")
    for p in sorted(OUT.glob("*.csv")):
        print(f"  unified/{p.name:54s} ({p.stat().st_size/1024:6.1f} KB)")


if __name__ == "__main__":
    main()
