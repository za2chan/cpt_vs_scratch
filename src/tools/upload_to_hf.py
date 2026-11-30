#!/usr/bin/env python3
"""Fast, resumable, batched HuggingFace Hub uploader driven by checkpoints/HF_CHECKPOINT_MANIFEST.csv.

Uses batched create_commit (CommitOperationAdd) + hf_xet parallel pre-upload so hundreds of
checkpoints upload rapidly without hitting HuggingFace's per-hour commit rate limit.

Safety defaults:
  - Runs in --dry-run mode unless --execute is explicitly passed.
  - Creates the target repository as PRIVATE by default (--public to override).
  - Skips files already present on the remote repo with matching size (safe to resume).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "checkpoints/HF_CHECKPOINT_MANIFEST.csv"

GROUP_PRIORITY = [
    "rq1_large",
    "large_data_scaling_125",
    "rq1_small_lr1e-3",
    "rq1_small_lr1e-4",
    "small_data_scaling_125",
    "rq2_data_scaling_probe",
    "rq2_small",
    "large_rq2",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_batches(rows: list[dict], max_files: int, max_gib: float) -> list[list[dict]]:
    max_bytes = int(max_gib * (1024 ** 3))
    batches: list[list[dict]] = []
    cur: list[dict] = []
    cur_bytes = 0
    cur_grp = None
    for r in rows:
        sz = int(r["size_bytes"])
        grp = r["group"]
        if cur and (grp != cur_grp or len(cur) >= max_files or cur_bytes + sz > max_bytes):
            batches.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(r)
        cur_bytes += sz
        cur_grp = grp
    if cur:
        batches.append(cur)
    return batches


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", required=True, help="Target HF model repo, e.g. postech-lst/mfg-tsfm-checkpoints")
    ap.add_argument("--tier", nargs="+", default=["core"], choices=["core", "large_rq2", "optional_aux", "already_backed_up"])
    ap.add_argument("--groups", nargs="*", default=None, help="Optional group filter")
    ap.add_argument("--batch-files", type=int, default=20, help="Max files per HF commit")
    ap.add_argument("--batch-gib", type=float, default=10.0, help="Max GiB per HF commit")
    ap.add_argument("--num-threads", type=int, default=8, help="Upload concurrency threads")
    ap.add_argument("--verify-sha", action="store_true", help="Re-verify local SHA-256 before each upload")
    ap.add_argument("--public", action="store_true", help="Create repo as public (default: private)")
    ap.add_argument("--execute", action="store_true", help="Actually upload to HuggingFace Hub (default: dry-run)")
    args = ap.parse_args()

    with open(MANIFEST) as f:
        rows = list(csv.DictReader(f))

    selected = [
        r for r in rows
        if r["tier"] in args.tier and (not args.groups or r["group"] in args.groups)
    ]
    prio_map = {g: i for i, g in enumerate(GROUP_PRIORITY)}
    selected.sort(key=lambda r: (prio_map.get(r["group"], 999), r["group"], r["hf_rel_path"]))

    total_bytes = sum(int(r["size_bytes"]) for r in selected)
    print(f"Selected {len(selected)} checkpoints ({total_bytes/1024**3:.2f} GiB) -> {args.repo_id} (private={not args.public})", flush=True)

    if not args.execute:
        print("\n[DRY-RUN] No files uploaded. Pass --execute to perform upload.")
        by_grp = {}
        for r in selected:
            by_grp.setdefault(r["group"], [0, 0])
            by_grp[r["group"]][0] += 1
            by_grp[r["group"]][1] += int(r["size_bytes"])
        for g in sorted(by_grp.keys(), key=lambda x: (prio_map.get(x, 999), x)):
            c, b = by_grp[g]
            print(f"  {g:28s}: {c:4d} files | {b/1024**3:6.2f} GiB")
        batches = make_batches(selected, args.batch_files, args.batch_gib)
        print(f"Planned commits: {len(batches)} batches (max {args.batch_files} files or {args.batch_gib:.1f} GiB each)")
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated on HuggingFace as: {who.get('name', 'unknown')}", flush=True)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)

    # List existing remote files for idempotent resume
    existing = {}
    for info in api.list_repo_tree(repo_id=args.repo_id, repo_type="model", recursive=True):
        if hasattr(info, "size") and info.size is not None:
            existing[info.path] = info.size
    print(f"Remote repo already has {len(existing)} files.", flush=True)

    # Upload manifest & summary first in one commit
    doc_ops = []
    for doc in ("HF_CHECKPOINT_MANIFEST.csv", "HF_STORAGE_SUMMARY.md"):
        p = REPO / "checkpoints" / doc
        if p.exists():
            doc_ops.append(CommitOperationAdd(path_in_repo=doc, path_or_fileobj=str(p)))
    if doc_ops:
        api.create_commit(
            repo_id=args.repo_id,
            repo_type="model",
            operations=doc_ops,
            commit_message="Update checkpoint manifest and storage summary",
        )

    pending = []
    skipped = 0
    for r in selected:
        local = Path(r["local_path"])
        if not local.is_file():
            raise FileNotFoundError(f"Missing local checkpoint: {local}")
        expected_sz = int(r["size_bytes"])
        if existing.get(r["hf_rel_path"]) == expected_sz:
            skipped += 1
            continue
        if args.verify_sha and r.get("sha256"):
            actual = sha256_file(local)
            if actual != r["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {local}: {actual} != {r['sha256']}")
        pending.append(r)

    pending_bytes = sum(int(r["size_bytes"]) for r in pending)
    print(f"Pending upload: {len(pending)} files ({pending_bytes/1024**3:.2f} GiB), skipped: {skipped} files.", flush=True)

    batches = make_batches(pending, args.batch_files, args.batch_gib)
    print(f"Uploading in {len(batches)} batched commits (num_threads={args.num_threads})...", flush=True)

    t0 = time.time()
    done_bytes = 0
    done_files = 0
    for bi, batch in enumerate(batches, 1):
        grp = batch[0]["group"]
        b_bytes = sum(int(r["size_bytes"]) for r in batch)
        ops = [
            CommitOperationAdd(path_in_repo=r["hf_rel_path"], path_or_fileobj=r["local_path"])
            for r in batch
        ]
        bt0 = time.time()
        print(f"[Batch {bi}/{len(batches)}] {grp}: {len(batch)} files ({b_bytes/1024**3:.2f} GiB) ...", flush=True)
        for attempt in range(1, 4):
            try:
                api.create_commit(
                    repo_id=args.repo_id,
                    repo_type="model",
                    operations=ops,
                    commit_message=f"Upload {grp} batch {bi}/{len(batches)} ({len(batch)} files, {b_bytes/1024**3:.2f} GiB)",
                    num_threads=args.num_threads,
                )
                break
            except Exception as e:
                print(f"  [WARN] Attempt {attempt} failed: {e}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(10 * attempt)
        dt = max(time.time() - bt0, 0.1)
        done_bytes += b_bytes
        done_files += len(batch)
        elapsed = max(time.time() - t0, 0.1)
        avg_mbs = (done_bytes / (1024 ** 2)) / elapsed
        batch_mbs = (b_bytes / (1024 ** 2)) / dt
        rem_bytes = pending_bytes - done_bytes
        eta_min = (rem_bytes / (1024 ** 2) / avg_mbs) / 60.0 if avg_mbs > 0 else 0.0
        print(
            f"  [OK] {dt:.1f}s ({batch_mbs:.1f} MiB/s) | Total: {done_files}/{len(pending)} files "
            f"({done_bytes/1024**3:.2f}/{pending_bytes/1024**3:.2f} GiB) | Avg: {avg_mbs:.1f} MiB/s | ETA: {eta_min:.1f} min",
            flush=True,
        )

    print(f"\nDONE: uploaded={done_files}, skipped={skipped}, total={len(selected)}, elapsed={(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
