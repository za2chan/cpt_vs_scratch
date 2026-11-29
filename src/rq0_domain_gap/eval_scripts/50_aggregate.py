#!/usr/bin/env python3
"""Aggregate experiments 1-3 (+ stored manufacturing linear-probe results) into long CSVs and markdown tables.
Outputs results/summary_long.csv, results/gains.csv, results/imputation_summary.csv, results/tables.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, V3E, DATA, GEN  # noqa: E402

MFG = ["tep", "sk_chemical", "hydraulic_system", "turning_chatter", "samyang", "coal_fired_boiler", "mcmaster"]
METRIC = {"tep": ("macro_f1", "higher"), "sk_chemical": ("macro_f1", "higher"), "hydraulic_system": ("macro_f1", "higher"),
          "turning_chatter": ("chunk_fw", "higher"), "samyang": ("mse", "lower"), "coal_fired_boiler": ("mse", "lower"),
          "mcmaster": ("cell_macro_mae", "lower"), **{g: ("mse", "lower") for g in GEN}}
ENC = ["vanilla_large", "v3_large"]


def gain(model, base, d):
    return 100 * ((base - model) / base if d == "lower" else (model - base) / base)


def tci(v):
    v = np.asarray(v, float); n = len(v); m = v.mean()
    if n < 2:
        return m, np.nan, np.nan
    h = stats.t.ppf(.975, n - 1) * v.std(ddof=1) / np.sqrt(n); return m, m - h, m + h


def rows_probe():
    R = []
    ps = pd.read_csv(V3E / "results/per_seed.csv")
    for t in MFG:
        for e in ENC:
            v = ps[(ps.label == e) & (ps.task == t)].sort_values("unit_id").value.to_numpy()
            R.append(dict(task=t, domain="manufacturing", method=e, kind="linear_probe", value=v.mean(), sd=v.std(ddof=1), n=len(v),
                          units=list(v)))
    B = RES / "mfg_baselines"
    for t in MFG:
        j = json.loads((B / f"{t}.json").read_text())
        if j["kind"] == "forecasting":
            R.append(dict(task=t, domain="manufacturing", method="naive", kind="baseline", value=j["naive"]["mse"]))
            sn = j["seasonal_naive"]
            R.append(dict(task=t, domain="manufacturing", method="seasonal_naive", kind="baseline", value=sn.get("mse", np.nan),
                          note=sn.get("status", f"lag {sn.get('lag')}")))
            R.append(dict(task=t, domain="manufacturing", method="raw_linear", kind="baseline", value=j["raw_linear"]["mse"],
                          note=f"{j['raw_linear']['variant']}, alpha {j['raw_linear']['alpha']:g}"))
        elif t == "mcmaster":
            R.append(dict(task=t, domain="manufacturing", method="mean", kind="baseline", value=j["mean_predictor"]["cell_macro_mae"]))
            R.append(dict(task=t, domain="manufacturing", method="raw_linear", kind="baseline", value=j["raw_linear"]["cell_macro_mae"]))
        elif t == "turning_chatter":
            for m in ("stratified", "majority", "raw_linear"):
                R.append(dict(task=t, domain="manufacturing", method=m, kind="baseline", value=j[m]["chunk_fw_mean"], sd=j[m]["chunk_fw_sd"], n=10))
        else:
            R.append(dict(task=t, domain="manufacturing", method="stratified", kind="baseline", value=j["stratified"]["macro_f1"]))
            R.append(dict(task=t, domain="manufacturing", method="majority", kind="baseline", value=j["majority"]["macro_f1"]))
            R.append(dict(task=t, domain="manufacturing", method="raw_linear", kind="baseline", value=j["raw_linear"]["macro_f1"],
                          note=f"alpha {j['raw_linear']['alpha']:g}"))
    G = RES / "general_forecast"
    for g in GEN:
        j = json.loads((G / f"{g}__baselines.json").read_text())
        R.append(dict(task=g, domain="general", method="naive", kind="baseline", value=j["naive"]["mse"]))
        R.append(dict(task=g, domain="general", method="seasonal_naive", kind="baseline", value=j["seasonal_naive"]["mse"], note=f"lag {j['seasonal_naive']['lag']}"))
        R.append(dict(task=g, domain="general", method="raw_linear", kind="baseline", value=j["raw_linear"]["mse"],
                      note=f"{j['raw_linear']['variant']}, alpha {j['raw_linear']['alpha']:g}, n_train {j['raw_linear']['n_train_samples']}"))
        R.append(dict(task=g, domain="general", method="raw_linear_fulltrain", kind="extra", value=j["raw_linear_fulltrain"]["mse"]))
        for e in ENC:
            f = G / f"{g}__{e}.json"
            if f.exists():
                k = json.loads(f.read_text()); v = np.array([k["seeds"][str(s)]["mse"] if str(s) in k["seeds"] else k["seeds"][s]["mse"] for s in sorted(k["seeds"], key=int)])
                R.append(dict(task=g, domain="general", method=e, kind="linear_probe", value=v.mean(), sd=v.std(ddof=1), n=len(v), units=list(v),
                              note=f"lr {k['selected_lr']:g}, bs {k['selected_batch_size']}"))
    return pd.DataFrame(R)


def cluster_boot(diff_num, cnt, groups, n=2000, seed=0):
    """ratio estimator sum(diff)/sum(cnt), bootstrap over groups."""
    g = pd.factorize(groups)[0]; G = g.max() + 1
    num = np.bincount(g, diff_num, G); den = np.bincount(g, cnt, G)
    rng = np.random.default_rng(seed); idx = rng.integers(0, G, (n, G))
    est = num[idx].sum(1) / den[idx].sum(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def rows_imputation():
    D = DATA / "imputation"; O = RES / "imputation"; R = []
    S = pd.read_csv(D / "windows_summary.csv").set_index("task")
    models = {e: np.load(O / f"{e}.npz") for e in ENC if (O / f"{e}.npz").exists()}
    for t in S.index:
        b = np.load(D / f"{t}_base_se.npz"); cnt = b["count"]; meta = pd.read_csv(D / f"{t}_meta.csv")
        grp = meta.group.astype(str).to_numpy()
        if t == "mcmaster":
            grp = meta.group.astype(str).to_numpy()   # cell id (3 groups)
        se = {"mean": b["mean"], "linear": b["linear"], **{e: m[t] for e, m in models.items()}}
        dom = "general" if t in GEN else "manufacturing"
        r = dict(task=t, domain=dom, seq_len=int(S.loc[t, "seq_len"]), n_eval=int(S.loc[t, "n_eval"]), mask=S.loc[t, "mask"],
                 n_groups=len(set(grp)), **{f"mse_{k}": float(v.sum() / cnt.sum()) for k, v in se.items()})
        if "v3_large" in se and "vanilla_large" in se:
            d = se["v3_large"] - se["vanilla_large"]
            r["delta_v3_minus_vanilla"] = float(d.sum() / cnt.sum())
            r["delta_ci_lo"], r["delta_ci_hi"] = cluster_boot(d, cnt, grp)
        if t == "mcmaster":
            for ch in ("v", "i"):
                k = (meta.channel == ch).to_numpy()
                for e, v in se.items():
                    r[f"mse_{e}__{ch}"] = float(v[k].sum() / cnt[k].sum())
        R.append(r)
    return pd.DataFrame(R)


def fmt(x, nd=4):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    L = rows_probe(); L.to_csv(RES / "summary_long.csv", index=False)
    IM = rows_imputation(); IM.to_csv(RES / "imputation_summary.csv", index=False)
    out = []
    # ---- forecasting / probe table with gains
    G = []
    tasks = MFG + GEN
    out.append("## Table A. Linear probe vs simple baselines (test)\n")
    out.append("| Domain | Task | Metric | Dir | Naive / Strat. | Seasonal / Majority / Mean | Raw Linear | Best simple | vanilla_large (mean ± SD) | v3_large (mean ± SD) | vanilla vs best simple | v3 vs best simple | v3 vs vanilla [95% t-CI of Δ] |")
    out.append("|---|---|---|:-:|---|---|---|---|---|---|---|---|---|")
    for t in tasks:
        d = L[L.task == t]; met, dr = METRIC[t]
        base = d[d.kind == "baseline"].set_index("method")
        vals = base.value.dropna()
        best_m = (vals.idxmin() if dr == "lower" else vals.idxmax()); best = vals[best_m]
        enc = d[d.kind == "linear_probe"].set_index("method")
        get = lambda m: base.value.get(m, np.nan)
        c1 = get("naive") if "naive" in base.index else get("stratified")
        c2 = get("seasonal_naive") if "seasonal_naive" in base.index else (get("majority") if "majority" in base.index else get("mean"))
        if "seasonal_naive" in base.index and np.isnan(c2):
            c2s = "N/A (no clear period)"
        else:
            c2s = fmt(c2)
        row = {"task": t, "domain": "general" if t in GEN else "manufacturing", "metric": met, "dir": dr, "best_simple": best_m, "best_simple_value": best}
        cells = []
        for e in ENC:
            if e in enc.index:
                row[e] = enc.value[e]; row[f"{e}_gain_vs_best_pct"] = gain(enc.value[e], best, dr)
                for m in vals.index:
                    row[f"{e}_gain_vs_{m}_pct"] = gain(enc.value[e], vals[m], dr)
                cells.append(f"{fmt(enc.value[e])} ± {fmt(enc.sd[e])}")
            else:
                cells.append("pending")
        dl = ""
        if all(e in enc.index for e in ENC):
            dv = np.array(enc.units["v3_large"]) - np.array(enc.units["vanilla_large"])
            m, lo, hi = tci(dv); row.update(delta=m, delta_lo=lo, delta_hi=hi, v3_gain_vs_vanilla_pct=gain(enc.value["v3_large"], enc.value["vanilla_large"], dr))
            sig = "WIN" if (lo > 0 if dr == "higher" else hi < 0) else ("LOSS" if (hi < 0 if dr == "higher" else lo > 0) else "TIE/NS")
            row["verdict"] = sig
            dl = f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}] {sig}"
        G.append(row)
        gv = lambda e: (f"{row[f'{e}_gain_vs_best_pct']:+.1f}%" if f"{e}_gain_vs_best_pct" in row else "—")
        out.append(f"| {row['domain']} | {t} | {met} | {'↓' if dr=='lower' else '↑'} | {fmt(c1)} | {c2s} | {fmt(get('raw_linear'))} | {best_m} | {cells[0]} | {cells[1]} | {gv('vanilla_large')} | {gv('v3_large')} | {dl} |")
    GA = pd.DataFrame(G); GA.to_csv(RES / "gains.csv", index=False)
    # ---- imputation table
    out.append("\n## Table B. Zero-shot imputation (masked-point MSE, per-window normalized, ↓)\n")
    out.append("| Domain | Task | L | mask | n windows | Mean (0) | Linear interp | vanilla_large | v3_large | vanilla vs best simple | v3 vs best simple | Δ v3−vanilla [95% cluster-boot CI] |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in IM.iterrows():
        best = min(r.mse_mean, r.mse_linear)
        gvv = gain(r.get("mse_vanilla_large", np.nan), best, "lower"); gv3 = gain(r.get("mse_v3_large", np.nan), best, "lower")
        ci = f"{r.delta_v3_minus_vanilla:+.4f} [{r.delta_ci_lo:+.4f}, {r.delta_ci_hi:+.4f}]" if "delta_v3_minus_vanilla" in r and not pd.isna(r.get("delta_v3_minus_vanilla")) else "—"
        name = r.task + (" (L=16, 1/2 patch — excluded from averages)" if r.task == "sk_chemical" else "")
        out.append(f"| {r.domain} | {name} | {r.seq_len} | {r['mask']} | {r.n_eval:,} | {fmt(r.mse_mean)} | {fmt(r.mse_linear)} | {fmt(r.get('mse_vanilla_large', np.nan))} | {fmt(r.get('mse_v3_large', np.nan))} | {gvv:+.1f}% | {gv3:+.1f}% | {ci} |")
    if "mse_vanilla_large__v" in IM:
        r = IM[IM.task == "mcmaster"].iloc[0]
        out.append(f"\nMcMaster by channel — voltage: mean {r['mse_mean__v']:.4f}, linear {r['mse_linear__v']:.4f}, vanilla {r['mse_vanilla_large__v']:.4f}, v3 {r.get('mse_v3_large__v', np.nan):.4f}; "
                   f"current: mean {r['mse_mean__i']:.4f}, linear {r['mse_linear__i']:.4f}, vanilla {r['mse_vanilla_large__i']:.4f}, v3 {r.get('mse_v3_large__i', np.nan):.4f}")
    # ---- step-1 / step-2 summaries
    out.append("\n## Table C. Domain-gap summary (relative gain of vanilla_large over the best simple baseline, %)\n")
    out.append("| Evaluation | Domain | n tasks | mean | median | min | max | tasks where vanilla beats best simple |")
    out.append("|---|---|---|---|---|---|---|---|")
    for dom in ("general", "manufacturing"):
        g = GA[GA.domain == dom]["vanilla_large_gain_vs_best_pct"].dropna()
        out.append(f"| Linear probe | {dom} | {len(g)} | {g.mean():+.1f} | {g.median():+.1f} | {g.min():+.1f} | {g.max():+.1f} | {(g > 0).sum()}/{len(g)} |")
    IMx = IM[IM.task != "sk_chemical"].copy(); IMx["best"] = IMx[["mse_mean", "mse_linear"]].min(1)
    for e in ENC:
        if f"mse_{e}" in IMx:
            IMx[f"{e}_gain"] = 100 * (IMx.best - IMx[f"mse_{e}"]) / IMx.best
            IMx[f"{e}_gain_vs_mean"] = 100 * (IMx.mse_mean - IMx[f"mse_{e}"]) / IMx.mse_mean
            IMx[f"{e}_gain_vs_linear"] = 100 * (IMx.mse_linear - IMx[f"mse_{e}"]) / IMx.mse_linear
    for dom in ("general", "manufacturing"):
        if "vanilla_large_gain" in IMx:
            g = IMx[IMx.domain == dom]["vanilla_large_gain"]
            out.append(f"| Zero-shot imputation (excl. sk_chemical) | {dom} | {len(g)} | {g.mean():+.1f} | {g.median():+.1f} | {g.min():+.1f} | {g.max():+.1f} | {(g > 0).sum()}/{len(g)} |")
    IMx.to_csv(RES / "imputation_gains.csv", index=False)
    out.append("\n## Table D. Manufacturing: does v3 widen the gap? (relative gain over best simple baseline, %; Δ = v3 − vanilla)\n")
    out.append("| Task | eval | vanilla vs best simple | v3 vs best simple | gap change (pp) | v3 vs vanilla | verdict |")
    out.append("|---|---|---|---|---|---|---|")
    for _, r in GA[GA.domain == "manufacturing"].iterrows():
        out.append(f"| {r.task} | LP | {r.vanilla_large_gain_vs_best_pct:+.1f}% | {r.v3_large_gain_vs_best_pct:+.1f}% | {r.v3_large_gain_vs_best_pct - r.vanilla_large_gain_vs_best_pct:+.1f} | {r.v3_gain_vs_vanilla_pct:+.1f}% | {r.verdict} |")
    if "v3_large_gain" in IMx:
        for _, r in IM[IM.domain == "manufacturing"].iterrows():
            best = min(r.mse_mean, r.mse_linear); gvv = gain(r.mse_vanilla_large, best, "lower"); gv3 = gain(r.mse_v3_large, best, "lower")
            lo, hi = r.delta_ci_lo, r.delta_ci_hi; vd = "WIN" if hi < 0 else ("LOSS" if lo > 0 else "TIE/NS")
            out.append(f"| {r.task}{' (L=16)' if r.task=='sk_chemical' else ''} | Imputation | {gvv:+.1f}% | {gv3:+.1f}% | {gv3-gvv:+.1f} | {gain(r.mse_v3_large, r.mse_vanilla_large, 'lower'):+.1f}% | {vd} |")
    (RES / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
