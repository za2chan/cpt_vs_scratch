#!/usr/bin/env python
"""Stage 1 — run identification and metadata evidence (no raw-data scan).

Reads train_config.json, checkpoint 'args', run logs, cache sidecars, domain_config.yaml,
the HF snapshot of the MOMENT weights and the dataset folder tree, and writes
outputs/meta/*.json. Nothing outside the audit folder is written.

Usage:  nomax_env/bin/python -B scripts/audit_meta.py [--no-ckpt]
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import audit_common as C

ad, kd = C.import_training_code()


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_train_log(p: Path) -> dict:
    t = p.read_text(errors="replace")
    g = lambda pat: (re.findall(pat, t) or [None])  # noqa: E731
    return {
        "log": str(p),
        "kamp_files_selected": g(r"(\d+) KAMP files selected")[0],
        "kamp_train_val": re.findall(r"KAMP_Univariate_Dataset ready:\s+Train windows: ([\d,]+)\s+Val windows\s+: ([\d,]+)", t),
        "awesome_cache_line": g(r"\[cache (?:hit|miss)\][^\n]*")[0],
        "awesome_train_val": re.findall(r"AwesomePretrain_Dataset ready:\s+Train windows\s+: ([\d,]+)\s+Val windows\s+: ([\d,]+)", t),
        "total_train": g(r"\nTrain windows : ([\d,]+)")[0],
        "total_val": g(r"\nVal windows   : ([\d,]+)")[0],
        "steps_per_epoch": g(r"Steps/epoch\s+: ([\d,]+)")[0],
        "model_loaded_from": g(r"Loading MOMENT from (\S+)")[0],
        "epoch_lines": re.findall(r"Epoch \d+: Train=[^\n]+", t),
        "steps_done": g(r"Steps done\s+: (\d+)")[0],
        "training_complete": "Training Complete!" in t,
        "nan_or_inf_mentions": len(re.findall(r"\b(nan|inf)\b", t, flags=re.I)),
    }


def parse_kamp_log(p: Path):
    """Per-file KAMP lines of the run preflight (order = file order)."""
    t = p.read_text(errors="replace")
    sec = t.split("Building KAMP dataset", 1)[1].split("KAMP_Univariate_Dataset ready", 1)[0]
    rows = []
    for m in re.finditer(r"^  (.+?): ([\d,]+)×(\d+) → train ([\d,]+) / val ([\d,]+)$", sec, flags=re.M):
        rows.append(dict(name=m.group(1), rows=int(m.group(2).replace(",", "")), cols=int(m.group(3)),
                         train=int(m.group(4).replace(",", "")), val=int(m.group(5).replace(",", ""))))
    skipped = re.findall(r"^  Skipped (.+)$", sec, flags=re.M)
    return rows, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-ckpt", action="store_true", help="do not torch.load the .pth files")
    args = ap.parse_args()
    out = C.assert_outside_protected(C.OUT / "meta")
    out.mkdir(parents=True, exist_ok=True)
    ev = {}

    # ── 1. training configs ────────────────────────────────────────────────
    cfgs = {s: json.loads((d / "train_config.json").read_text()) for s, d in C.CKPT.items()}
    keys = sorted(set().union(*(c["args"].keys() for c in cfgs.values())))
    diff = {k: {s: cfgs[s]["args"].get(k) for s in cfgs} for k in keys
            if len({json.dumps(cfgs[s]["args"].get(k)) for s in cfgs}) > 1}
    ev["train_config"] = {
        "args_small": cfgs["small"]["args"],
        "args_differing_between_sizes": diff,
        "per_size": {s: {"total_time_min": c["total_time_min"], "saved_at": c["saved_at"],
                         "train_losses": c["metrics"]["train_losses"], "val_losses": c["metrics"]["val_losses"],
                         "best_val_loss": c["metrics"]["best_val_loss"],
                         "n_step_losses": len(c["metrics"]["step_train_losses"])} for s, c in cfgs.items()},
    }

    # ── 2. checkpoint args (independent copy saved in the .pth) ─────────────
    if not args.no_ckpt:
        import torch
        ck = {}
        for s, d in C.CKPT.items():
            obj = torch.load(d / "checkpoint_moment_joint_final.pth", map_location="cpu", weights_only=False)
            a = obj.get("args", {})
            ck[s] = {"keys": sorted(obj.keys()),
                     "args_equal_train_config": a == cfgs[s]["args"],
                     "global_step": obj.get("metrics", {}).get("global_step"),
                     "size_bytes": (d / "checkpoint_moment_joint_final.pth").stat().st_size}
            del obj
        ev["checkpoint_pth"] = ck

    # ── 3. logs ────────────────────────────────────────────────────────────
    ev["run_log_dir"] = str(C.RUN_LOG_DIR)
    ev["train_logs"] = {s: parse_train_log(C.RUN_LOG_DIR / f"{s}_train.log") for s in ("small", "base", "large")}
    kamp_rows, kamp_skipped = parse_kamp_log(C.RUN_LOG_DIR / "preflight.log")
    ev["preflight_kamp"] = {"n_file_lines": len(kamp_rows), "train": sum(r["train"] for r in kamp_rows),
                            "val": sum(r["val"] for r in kamp_rows), "skipped_lines": kamp_skipped}
    (out / "preflight_kamp_files.json").write_text(json.dumps(kamp_rows, ensure_ascii=False, indent=0))
    pf = (C.RUN_LOG_DIR / "preflight.log").read_text()
    ev["preflight_tail"] = pf[pf.index("[preflight] KAMP"):]
    # other runs with the same tag?
    all_logs = sorted((C.CODE_DIR / "checkpoints" / "logs").iterdir())
    ev["log_dirs"] = {d.name: sorted(f.name for f in d.iterdir()) for d in all_logs}
    ev["log_dirs_mentioning_final_post"] = [
        str(f) for d in all_logs for f in d.iterdir()
        if "12209aba6fbe" in f.read_text(errors="replace") or "final_post" in f.read_text(errors="replace")]

    # ── 4. cache sidecars + recomputed hash ────────────────────────────────
    cc = json.loads((C.CACHE_DIR / "cache_config.json").read_text())
    bi = json.loads((C.CACHE_DIR / "build_info.json").read_text())
    dc = json.loads((C.CACHE_DIR / "domain_counts.json").read_text())
    pad = json.loads((C.CACHE_DIR / "pad_lengths.json").read_text())
    from collections import Counter
    o = ad.AwesomePretrain_Dataset.__new__(ad.AwesomePretrain_Dataset)
    o.seq_len, o.stride, o.min_rows, o.min_cols = C.SEQ_LEN, C.STRIDE, C.AWESOME_MIN_ROWS, 1
    o.max_missing_rate, o.min_series_std, o.max_windows_per_domain, o.val_split = C.MAX_MISSING, 1e-6, -1, C.VAL_SPLIT
    o.extra_data_dirs = [C.POST_DIR]
    ev["cache"] = {
        "dir": str(C.CACHE_DIR), "cache_config": cc, "build_info": bi,
        "files": {f.name: {"bytes": f.stat().st_size, "mode": oct(f.stat().st_mode)[-3:]} for f in C.CACHE_DIR.iterdir()},
        "train_bin_rows": (C.CACHE_DIR / "train_windows.bin").stat().st_size // (4 * C.SEQ_LEN),
        "val_bin_rows": (C.CACHE_DIR / "val_windows.bin").stat().st_size // (4 * C.SEQ_LEN),
        "domain_counts_sum_train": sum(v["train_windows"] for v in dc.values()),
        "domain_counts_n": len(dc),
        "pad_train_n": len(pad.get("train", {})), "pad_val_n": len(pad.get("val", {})),
        "pad_observed_length_hist": dict(Counter(pad.get("train", {}).values())),
        "pad_index_range": [min(map(int, pad["train"])), max(map(int, pad["train"]))] if pad.get("train") else None,
        "recomputed_config_hash_current_code": o._config_hash(),
    }
    ev["cache"]["hash_matches_current_code"] = ev["cache"]["recomputed_config_hash_current_code"] == cc["config_hash"]
    ev["other_caches"] = sorted(p.name for p in C.CACHE_ROOT.iterdir())

    # ── 5. code identity ───────────────────────────────────────────────────
    code_files = ["run_pretrain_final.sh", "preflight.py", "CODE_COMMIT", "mfm/pretrain_moment.py",
                  "mfm/data/awesome_dataset.py", "mfm/data/kamp_dataset.py", "mfm/data/domain_config.yaml",
                  "mfm/models/moment/base.py", "mfm/utils/masking.py"]
    ev["code"] = {"dir": str(C.CODE_DIR), "git": "not a git repository",
                  "CODE_COMMIT": (C.CODE_DIR / "CODE_COMMIT").read_text().strip(),
                  "files": {f: {"sha256": sha256(C.CODE_DIR / f),
                                "mtime_utc": __import__("time").strftime("%Y-%m-%d %H:%M:%S", __import__("time").gmtime((C.CODE_DIR / f).stat().st_mtime))}
                            for f in code_files},
                  "run_started_utc": "2026-10-18 04:05:12 (final_post_train.log header)"}

    # ── 6. MOMENT weights snapshot ─────────────────────────────────────────
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    ev["moment_weights"] = {}
    for s in ("small", "base", "large"):
        d = hub / f"models--AutonLab--MOMENT-1-{s}"
        snaps = sorted(p.name for p in (d / "snapshots").iterdir()) if d.exists() else []
        ev["moment_weights"][s] = {"hf_repo": f"AutonLab/MOMENT-1-{s}", "cached_snapshots": snaps,
                                   "refs_main": (d / "refs" / "main").read_text().strip() if (d / "refs" / "main").exists() else None,
                                   "note": "revision is not logged by the run; only one snapshot is cached"}

    # ── 7. folder inventory + rules ────────────────────────────────────────
    cfg = ad._load_domain_config().get("domains", {})
    inv = []
    for root, src in ((C.AWESOME_DIR, "awesome"), (C.POST_DIR, "post_awesome")):
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            r = cfg.get(d.name) or {}
            files = sorted(d.rglob(r.get("file_filter", "*.parquet")))
            seg = r.get("segment") or {}
            if seg.get("file_regex"):
                files = [f for f in files if re.search(seg["file_regex"], f.name)]
            allf = [f for f in d.rglob("*") if f.is_file()]
            inv.append(dict(source=src, folder=d.name, in_yaml=d.name in cfg, skip=bool(r.get("skip")),
                            skip_comment=None, transpose=bool(r.get("transpose")),
                            segment=json.dumps(seg, ensure_ascii=False) if seg else "",
                            pad_short=json.dumps(r.get("pad_short")) if r.get("pad_short") else "",
                            file_filter=r.get("file_filter", "*.parquet"),
                            exclude_cols=json.dumps(r.get("exclude_cols", []), ensure_ascii=False),
                            exclude_patterns=json.dumps(r.get("exclude_patterns", []), ensure_ascii=False),
                            n_files_all=len(allf), n_parquet=len(list(d.rglob("*.parquet"))),
                            n_selected=len(files), bytes_all=sum(f.stat().st_size for f in allf),
                            bytes_selected=sum(f.stat().st_size for f in files),
                            newest_file_mtime_utc=__import__("time").strftime("%Y-%m-%d", __import__("time").gmtime(max((f.stat().st_mtime for f in allf), default=0)))))
    # yaml comments carry the skip reasons
    ytxt = (C.CODE_DIR / "mfm/data/domain_config.yaml").read_text()
    for row in inv:
        m = re.search(r'^  "' + re.escape(row["folder"]) + r'":\s*\n(?:    [^\n]*\n)*?    skip: true\s*#\s*([^\n]*)', ytxt, flags=re.M)
        row["skip_comment"] = m.group(1).strip() if m else None
    yaml_not_on_disk = [k for k in cfg if k not in {r["folder"] for r in inv}]
    (out / "folder_inventory.json").write_text(json.dumps(inv, ensure_ascii=False, indent=1))
    ev["yaml_entries_not_on_disk"] = {k: {"skip": bool((cfg[k] or {}).get("skip"))} for k in yaml_not_on_disk}
    ev["kamp_folders"] = {d.name: len(list(d.rglob("*.parquet"))) for d in sorted(C.KAMP_DIR.iterdir()) if d.is_dir()}
    ev["data_root_dirs"] = sorted(p.name for p in C.DATA_ROOT.iterdir())

    (out / "meta_evidence.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: ev[k] for k in ("cache",)}, indent=1, default=str)[:3000])
    print("args differing:", list(diff))
    print("yaml not on disk:", yaml_not_on_disk)


if __name__ == "__main__":
    main()
