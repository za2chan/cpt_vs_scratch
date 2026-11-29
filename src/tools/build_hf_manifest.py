#!/usr/bin/env python3
"""Scan all pretrained model checkpoints, compute SHA-256 + byte sizes, and write:
  - checkpoints/HF_CHECKPOINT_MANIFEST.csv
  - checkpoints/HF_STORAGE_SUMMARY.md

Excludes head.pth, optimizer states (*.pt), and duplicate step-0 model_N000000.pth by default.
Re-run after ongoing Large runs complete to automatically include newly finished checkpoints.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path

PRJ = Path("/mnt/workspace/jaechan_lee/project")
REPO = Path(__file__).resolve().parents[2]
CKPT_DIR = REPO / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
KST = timezone(timedelta(hours=9))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_step(fname: str) -> int:
    m = re.search(r"N(\d+)", fname)
    return int(m.group(1)) if m else -1


def discover_checkpoints(include_n0: bool = False) -> list[dict]:
    entries = []

    def add(path: Path, group: str, tier: str, size: str, corpus: str, arm: str, lr: str, seed: str, status: str, hf_rel: str):
        if not path.is_file():
            return
        if not include_n0 and path.name == "model_N000000.pth":
            return
        entries.append({
            "group": group,
            "tier": tier,  # core | already_backed_up | optional_aux
            "model_size": size,
            "corpus": corpus,
            "arm": arm,
            "lr": lr,
            "seed": seed,
            "steps": parse_step(path.name),
            "size_bytes": path.stat().st_size,
            "size_gib": round(path.stat().st_size / (1024 ** 3), 4),
            "status": status,
            "hf_rel_path": hf_rel,
            "local_path": str(path),
        })

    # 1) v3 (already backed up to postech-lst/mfm-moment-post-nomax-v2-*)
    for sz in ("small", "base", "large"):
        p = PRJ / f"final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_{sz}/checkpoint_moment_joint_final.pth"
        add(p, "v3_already_backed_up", "already_backed_up", sz, "65_domain_v3", "CPT", "1e-5", "42",
            "already_backed_up", f"v3/moment_{sz}_v3_final.pth")

    # 2) RQ1-Large main (cpt_vs_scratch/large_cpt_64k/runs/large_*)
    lroot = PRJ / "cpt_vs_scratch/large_cpt_64k/runs"
    if lroot.exists():
        for run_dir in sorted(lroot.glob("large_*")):
            m = re.match(r"large_(cpt|scratch)_lr([^_]+)_s(\d+)(_early)?$", run_dir.name)
            if not m:
                continue
            arm = "CPT" if m.group(1) == "cpt" else "Scratch"
            lr, seed = m.group(2), f"s{m.group(3)}"
            canonical_run = f"large_{m.group(1)}_lr{lr}_{seed}"
            for p in sorted((run_dir / "models").glob("model_N*.pth")):
                add(p, "rq1_large", "core", "large", "65_domain", arm, lr, seed,
                    "ready", f"rq1_large/{canonical_run}/{p.name}")

    # 3) RQ1-Small main (cpt_vs_scratch/train/runs/main)
    sroot = PRJ / "cpt_vs_scratch/train/runs/main"
    if sroot.exists():
        for run_dir in sorted(sroot.iterdir()):
            m = re.match(r"(A1|A2)_s(\d+)_lr(.+)$", run_dir.name)
            if not m:
                continue
            arm = "CPT" if m.group(1) == "A1" else "Scratch"
            seed, lr = f"s{m.group(2)}", m.group(3)
            grp = "rq1_small_lr1e-3" if lr == "1e-3" else "rq1_small_lr1e-4"
            for p in sorted((run_dir / "models").glob("model_N*.pth")):
                add(p, grp, "core", "small", "65_domain", arm, lr, seed,
                    "ready", f"{grp}/{run_dir.name}/{p.name}")

    # 4) RQ2-Small main + recover (manufacturing_adaptation_strategy/runs)
    q2root = PRJ / "manufacturing_adaptation_strategy/runs"
    for sub in ("main", "recover"):
        sdir = q2root / sub
        if not sdir.exists():
            continue
        for run_dir in sorted(sdir.iterdir()):
            m = re.match(r"([A-Z]+)_(CPT|SCR)_s(\d+)_lr(.+)$", run_dir.name)
            if not m:
                continue
            corpus, arm_code, seed, lr = m.group(1), m.group(2), f"s{m.group(3)}", m.group(4)
            arm = "CPT" if arm_code == "CPT" else "Scratch"
            for p in sorted((run_dir / "models").glob("model_N*.pth")):
                add(p, "rq2_small", "core", "small", corpus, arm, lr, seed,
                    "ready", f"rq2_small/{run_dir.name}/{p.name}")

    # 5) Optional auxiliary experiments (listed separately so user has full visibility)
    aux_specs = [
        ("aux_data_scaling_125", PRJ / "cpt_vs_scratch/data_scaling_125/runs"),
        ("aux_layer_reuse_pilot", PRJ / "cpt_vs_scratch/layer_reuse_pilot/runs"),
        ("aux_huber_pilot", PRJ / "cpt_vs_scratch/train/runs/huber_pilot"),
        ("aux_rho1_filter", PRJ / "cpt_vs_scratch/train/runs/rho1_filter"),
        ("aux_winfilter", PRJ / "cpt_vs_scratch/train/runs/winfilter"),
        ("aux_rq2_lr_probe", PRJ / "manufacturing_adaptation_strategy/runs/lr_probe"),
    ]
    for grp, root in aux_specs:
        if not root.exists():
            continue
        for run_dir in sorted(root.iterdir()):
            if not run_dir.is_dir():
                continue
            for p in sorted((run_dir / "models").glob("model_N*.pth")):
                add(p, grp, "optional_aux", "small", grp, "aux", "var", "var",
                    "ready", f"{grp}/{run_dir.name}/{p.name}")

    # Deduplicate by hf_rel_path (e.g., if recover duplicates main)
    seen = {}
    dedup = []
    for e in entries:
        k = e["hf_rel_path"]
        if k not in seen:
            seen[k] = e
            dedup.append(e)
    return dedup


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--include-n0", action="store_true", help="Include step-0 model_N000000.pth files")
    ap.add_argument("--skip-sha", action="store_true", help="Skip SHA-256 hashing (fast dry check)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    entries = discover_checkpoints(include_n0=args.include_n0)
    csv_path = CKPT_DIR / "HF_CHECKPOINT_MANIFEST.csv"
    cached_sha = {}
    if csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                if r.get("sha256"):
                    cached_sha[(r["local_path"], int(r["size_bytes"]))] = r["sha256"]

    if not args.skip_sha:
        to_hash = []
        for e in entries:
            hit = cached_sha.get((e["local_path"], e["size_bytes"]))
            if hit:
                e["sha256"] = hit
            else:
                to_hash.append(e)
        if to_hash:
            print(f"Computing SHA-256 for {len(to_hash)} new/changed checkpoints (cached {len(entries)-len(to_hash)})...", flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                hashes = list(ex.map(lambda e: sha256_file(Path(e["local_path"])), to_hash))
            for e, h in zip(to_hash, hashes):
                e["sha256"] = h
        else:
            print(f"All {len(entries)} checkpoint SHA-256 hashes reused from existing manifest.", flush=True)
    else:
        for e in entries:
            e["sha256"] = ""
    fields = [
        "group", "tier", "model_size", "corpus", "arm", "lr", "seed", "steps",
        "size_bytes", "size_gib", "status", "sha256", "hf_rel_path", "local_path",
    ]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(entries)

    # Write storage summary markdown
    now_kst = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
    by_grp = {}
    for e in entries:
        g = (e["tier"], e["group"])
        by_grp.setdefault(g, [0, 0])
        by_grp[g][0] += 1
        by_grp[g][1] += e["size_bytes"]

    core_cnt = sum(c for (t, _), (c, _) in by_grp.items() if t == "core")
    core_gib = sum(b for (t, _), (_, b) in by_grp.items() if t == "core") / (1024 ** 3)
    aux_cnt = sum(c for (t, _), (c, _) in by_grp.items() if t == "optional_aux")
    aux_gib = sum(b for (t, _), (_, b) in by_grp.items() if t == "optional_aux") / (1024 ** 3)

    lines = [
        "# HuggingFace Checkpoint Backup Storage Summary",
        "",
        f"- Generated: **{now_kst}**",
        f"- Scope: 순수 모델 가중치(`model_N*.pth`)만 집계 (옵티마이저 상태 `*.pt`, `head.pth`, 중복 `model_N000000.pth` 제외)",
        "- `v3` (`final_retrain_v3`)는 이미 백업 완료로 별도 표기 (`tier=already_backed_up`).",
        "",
        "## 1. 그룹별 용량 요약",
        "",
        "| Tier | Group | Files | Size (GiB) | Notes |",
        "|---|---|---:|---:|---|",
    ]
    notes = {
        "rq1_large": "Large CPT (`lr1e-5`, `lr3e-4`) + Large Scratch (`lr3e-4`, s0–s2)",
        "rq1_small_lr1e-3": "Small 65-domain 메인 (`A1`/`A2`, s0–s2, 2k–128k)",
        "rq1_small_lr1e-4": "Small 65-domain LR 민감도 (`A1`, s0–s2, 2k–128k)",
        "rq2_small": "Small 도메인 구성 (`M/B/MB` 3-seed + `R/RM/RB/RMB` 1-seed, 1k–64k)",
        "v3_already_backed_up": "이미 백업 완료 (`postech-lst/mfm-moment-post-nomax-v2-*`)",
    }
    for (tier, grp), (cnt, b) in sorted(by_grp.items()):
        lines.append(f"| `{tier}` | `{grp}` | {cnt} | {b/1024**3:.2f} | {notes.get(grp, '선택 보조 실험')} |")

    pending_large = 1 * 1.29
    lines += [
        "",
        "## 2. 합계 및 예상 필요 공간",
        "",
        f"- **Core 메인 전 예산 (현재 디스크 완료분, `v3`·`N0` 제외)**: **{core_cnt} files / {core_gib:.2f} GiB**",
        f"- **진행 중 Large 128k 완료 시 추가 예상** (`large_cpt_lr3e-4_s0` 128k = 1개): **+1 file / +{pending_large:.2f} GiB**",
        f"- **Core 메인 최종 합계 (진행 중 Large 128k 포함)**: **{core_cnt + 1} files / {core_gib + pending_large:.2f} GiB**",
        f"- **선택 보조 실험 (`optional_aux`)까지 전부 포함 시**: **+{aux_cnt} files / +{aux_gib:.2f} GiB** → 총 **{core_cnt + 1 + aux_cnt} files / {core_gib + pending_large + aux_gib:.2f} GiB**",
        "",
        "## 3. 업로드 실행 방법 (확인 후 실행)",
        "```bash",
        "# 1) 진행 중 Large 완료 후 매니페스트 갱신",
        "python3 src/tools/build_hf_manifest.py",
        "",
        "# 2) Dry-run 확인 (기본값 — 실제 업로드 안 함)",
        "/mnt/workspace/jaechan_lee/project/nomax_env/bin/python src/tools/upload_to_hf.py --repo-id postech-lst/mfg-tsfm-checkpoints --tier core",
        "",
        "# 3) 실제 업로드 (Private repo 자동 생성, 이미 올라간 동일 경로는 자동 스킵)",
        "HF_HOME=/mnt/workspace/jaechan_lee/.cache/huggingface /mnt/workspace/jaechan_lee/project/nomax_env/bin/python \\",
        "  src/tools/upload_to_hf.py --repo-id postech-lst/mfg-tsfm-checkpoints --tier core --execute",
        "```",
    ]
    (CKPT_DIR / "HF_STORAGE_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote {csv_path} ({len(entries)} rows) and HF_STORAGE_SUMMARY.md")
    print(f"Core ready: {core_cnt} files, {core_gib:.2f} GiB | Optional aux: {aux_cnt} files, {aux_gib:.2f} GiB")


if __name__ == "__main__":
    main()
