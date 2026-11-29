#!/usr/bin/env python3
"""Summarize final_retrain_v3 vs public MOMENT-1-{large,base,small} across all 7 tasks.
Computes mean, SD, 95% t-CI, and paired (v3 - vanilla) differences with 95% t-CI.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

EVAL_ROOT = Path("/mnt/workspace/jaechan_lee/project/final_retrain_v3_eval")
RES_ROOT = EVAL_ROOT / "results"

TASK_META = [
    ("tep", "macro_f1", "higher", "cls_t7"),
    ("sk_chemical", "macro_f1", "higher", "cls_t7"),
    ("hydraulic_system", "macro_f1", "higher", "cls_t7"),
    ("turning_chatter", "chunk_fw", "higher", "cls_q2"),
    ("samyang", "mse", "lower", "fc_t7"),
    ("coal_fired_boiler", "mse", "lower", "fc_t7"),
    ("mcmaster", "cell_macro_mae", "lower", "reg_mc"),
]


def t_ci95(vals):
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    mean = float(np.mean(vals))
    if n < 2:
        return mean, np.nan, np.nan, np.nan
    sd = float(np.std(vals, ddof=1))
    se = sd / np.sqrt(n)
    h = float(stats.t.ppf(0.975, df=n - 1) * se)
    return mean, sd, mean - h, mean + h


def load_eval_tuned():
    rows = []
    base = RES_ROOT / "eval_tuned"
    if not base.exists():
        return pd.DataFrame()
    for f in sorted(base.glob("*/seed_*/*/results.json")):
        r = json.loads(f.read_text())
        task = "tetouan_power" if r["task"].startswith("tetouan_power_zone") else r["task"]
        metric_name = "macro_f1" if r["kind"] == "classification" else "mse"
        sec_name = "accuracy" if r["kind"] == "classification" else "mae"
        rows.append(
            {
                "label": r["label"],
                "size": r.get("size", r["label"].split("_")[-1]),
                "task": task,
                "subtask": r["task"],
                "unit_id": int(r["head_seed"]),
                "metric": metric_name,
                "value": float(r[metric_name]),
                "secondary_metric": sec_name,
                "secondary_value": float(r[sec_name]),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    # Require all 3 zones for tetouan_power before aggregating
    tet = df[df["task"] == "tetouan_power"]
    if len(tet):
        counts = tet.groupby(["label", "unit_id"]).size()
        valid_tet = set(counts[counts == 3].index)
        df = df[(df["task"] != "tetouan_power") | df.set_index(["label", "unit_id"]).index.isin(valid_tet)]
    agg = (
        df.groupby(["label", "size", "task", "unit_id", "metric", "secondary_metric"], as_index=False)[
            ["value", "secondary_value"]
        ]
        .mean()
    )
    return agg


def load_turning_chatter():
    rows = []
    oof_dir = RES_ROOT / "turning_chatter/oof"
    if not oof_dir.exists():
        return pd.DataFrame()
    for f in sorted(oof_dir.glob("emb__*.json")):
        r = json.loads(f.read_text())
        for i, (fw, fl) in enumerate(zip(r["chunk_fw_reps"], r["file_reps"])):
            rows.append(
                {
                    "label": r["label"],
                    "size": r["size"],
                    "task": "turning_chatter",
                    "unit_id": i,
                    "metric": "chunk_fw",
                    "value": float(fw),
                    "secondary_metric": "file_f1",
                    "secondary_value": float(fl),
                }
            )
    return pd.DataFrame(rows)


def load_mcmaster():
    rows = []
    mc_dir = RES_ROOT / "mcmaster"
    if not mc_dir.exists():
        return pd.DataFrame()
    for f in sorted(mc_dir.glob("*/per_group_metrics.csv")):
        pg = pd.read_csv(f)
        for r in pg.itertuples():
            rows.append(
                {
                    "label": r.label,
                    "size": r.size,
                    "task": "mcmaster",
                    "unit_id": r.cell_id,
                    "metric": "cell_macro_mae",
                    "value": float(r.mae),
                    "secondary_metric": "r2",
                    "secondary_value": float(r.r2),
                }
            )
    return pd.DataFrame(rows)


def main():
    df_t7 = load_eval_tuned()
    df_tc = load_turning_chatter()
    df_mc = load_mcmaster()
    df = pd.concat([d for d in (df_t7, df_tc, df_mc) if len(d)], ignore_index=True)
    if not len(df):
        print("No completed results yet.")
        return

    df.to_csv(RES_ROOT / "per_seed.csv", index=False)

    # Summary per (size, label, task)
    srows = []
    for (size, label, task, metric), g in df.groupby(["size", "label", "task", "metric"]):
        mean, sd, lo, hi = t_ci95(g["value"])
        srows.append(
            {
                "size": size,
                "label": label,
                "task": task,
                "metric": metric,
                "n": len(g),
                "mean": mean,
                "sd": sd,
                "ci95_lo": lo,
                "ci95_hi": hi,
            }
        )
    sdf = pd.DataFrame(srows)
    sdf.to_csv(RES_ROOT / "summary.csv", index=False)

    # Paired comparison: v3_<size> vs vanilla_<size>
    prows = []
    meta_map = {t: (m, d, k) for t, m, d, k in TASK_META}
    for size in ["large", "base", "small"]:
        v3_lbl = f"v3_{size}"
        va_lbl = f"vanilla_{size}"
        for task, metric, direction, kind in TASK_META:
            g_v3 = df[(df["label"] == v3_lbl) & (df["task"] == task)].set_index("unit_id")["value"]
            g_va = df[(df["label"] == va_lbl) & (df["task"] == task)].set_index("unit_id")["value"]
            common = sorted(set(g_v3.index) & set(g_va.index))
            if not common:
                continue
            v3_vals = g_v3.loc[common].to_numpy(float)
            va_vals = g_va.loc[common].to_numpy(float)
            diff = v3_vals - va_vals
            # Positive gain means v3 is better
            gain = diff if direction == "higher" else -diff
            v3_m, v3_sd, v3_lo, v3_hi = t_ci95(v3_vals)
            va_m, va_sd, va_lo, va_hi = t_ci95(va_vals)
            d_m, d_sd, d_lo, d_hi = t_ci95(diff)
            g_m, g_sd, g_lo, g_hi = t_ci95(gain)
            rel_pct = (g_m / abs(va_m) * 100.0) if va_m != 0 else np.nan
            sig = "WIN" if (g_lo > 0) else ("LOSS" if (g_hi < 0) else "TIE/NS")
            prows.append(
                {
                    "size": size,
                    "task": task,
                    "metric": metric,
                    "direction": direction,
                    "n_units": len(common),
                    "vanilla_mean": va_m,
                    "vanilla_sd": va_sd,
                    "v3_mean": v3_m,
                    "v3_sd": v3_sd,
                    "delta_v3_minus_vanilla": d_m,
                    "delta_sd": d_sd,
                    "delta_ci95_lo": d_lo,
                    "delta_ci95_hi": d_hi,
                    "gain_mean": g_m,
                    "gain_ci95_lo": g_lo,
                    "gain_ci95_hi": g_hi,
                    "rel_gain_pct": rel_pct,
                    "verdict_95ci": sig,
                }
            )
    pdf = pd.DataFrame(prows)
    pdf.to_csv(RES_ROOT / "comparison_vs_vanilla.csv", index=False)

    # Render markdown table
    lines = ["# final_retrain_v3 vs Public MOMENT (7 Downstream Tasks)\n"]
    lines.append("- Table 7 tasks (5: tep, sk_chemical, hydraulic_system, samyang, coal_fired_boiler): 5 head seeds (42–46), 95% t-CI over seeds.")
    lines.append("- Turning Chatter (1): Q2 nested_cv (deterministic L2 LogisticRegression), 95% t-CI over 10 CV repeats.")
    lines.append("- McMaster Battery SOC (1): deterministic closed-form Ridge LOCO over 3 cells (m1000, m448-N, m80); mean = cell_macro_mae, paired CI over 3 cells (note: n=3).\n")
    for size in ["large", "base", "small"]:
        sub = pdf[pdf["size"] == size]
        if not len(sub):
            continue
        lines.append(f"## MOMENT-1-{size} (`v3_{size}` vs `vanilla_{size}`)\n")
        lines.append("| Task | Metric | Dir | n | Public MOMENT (mean ± SD) | v3 (mean ± SD) | Δ (v3 - Pub) [95% CI] | Rel Gain | 95% CI |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in sub.itertuples():
            arrow = "↑" if r.direction == "higher" else "↓"
            lines.append(
                f"| {r.task} | {r.metric} | {arrow} | {r.n_units} | "
                f"{r.vanilla_mean:.4f} ± {r.vanilla_sd:.4f} | "
                f"{r.v3_mean:.4f} ± {r.v3_sd:.4f} | "
                f"{r.delta_v3_minus_vanilla:+.4f} [{r.delta_ci95_lo:+.4f}, {r.delta_ci95_hi:+.4f}] | "
                f"{r.rel_gain_pct:+.2f}% | **{r.verdict_95ci}** |"
            )
        wins = (sub["verdict_95ci"] == "WIN").sum()
        losses = (sub["verdict_95ci"] == "LOSS").sum()
        ties = (sub["verdict_95ci"] == "TIE/NS").sum()
        raw_wins = (sub["gain_mean"] > 0).sum()
        lines.append(f"\n- Raw point-estimate wins: **{raw_wins}/{len(sub)}** | 95% CI: **{wins} WIN / {ties} TIE(NS) / {losses} LOSS**\n")

    md_path = RES_ROOT / "summary_table.md"
    md_path.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
