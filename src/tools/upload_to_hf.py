#!/usr/bin/env python3
"""Resumable, SHA-256-verified HuggingFace Hub uploader driven by checkpoints/HF_CHECKPOINT_MANIFEST.csv.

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
from pathlib import Path

os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "checkpoints/HF_CHECKPOINT_MANIFEST.csv"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-id", required=True, help="Target HF model repo, e.g. postech-lst/mfg-tsfm-checkpoints")
    ap.add_argument("--tier", nargs="+", default=["core"], choices=["core", "optional_aux", "already_backed_up"])
    ap.add_argument("--groups", nargs="*", default=None, help="Optional group filter (e.g. rq1_large rq1_small_lr1e-3)")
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
    total_gib = sum(int(r["size_bytes"]) for r in selected) / (1024 ** 3)
    print(f"Selected {len(selected)} checkpoints ({total_gib:.2f} GiB) -> {args.repo_id} (private={not args.public})")

    if not args.execute:
        print("\n[DRY-RUN] No files uploaded. Pass --execute to perform upload.")
        by_grp = {}
        for r in selected:
            by_grp.setdefault(r["group"], [0, 0])
            by_grp[r["group"]][0] += 1
            by_grp[r["group"]][1] += int(r["size_bytes"])
        for g, (c, b) in sorted(by_grp.items()):
            print(f"  {g:28s}: {c:4d} files | {b/1024**3:6.2f} GiB")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated on HuggingFace as: {who.get('name', 'unknown')}")
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)

    # List existing remote files for idempotent resume
    existing = {}
    for info in api.list_repo_tree(repo_id=args.repo_id, repo_type="model", recursive=True):
        if hasattr(info, "size") and info.size is not None:
            existing[info.path] = info.size

    # Always upload manifest & summary first
    for doc in ("HF_CHECKPOINT_MANIFEST.csv", "HF_STORAGE_SUMMARY.md"):
        p = REPO / "checkpoints" / doc
        if p.exists():
            api.upload_file(path_or_fileobj=str(p), path_in_repo=doc, repo_id=args.repo_id, repo_type="model")

    uploaded, skipped = 0, 0
    for i, r in enumerate(selected, 1):
        local = Path(r["local_path"])
        remote = r["hf_rel_path"]
        expected_sz = int(r["size_bytes"])
        if not local.is_file():
            raise FileNotFoundError(f"Missing local checkpoint: {local}")
        if existing.get(remote) == expected_sz:
            print(f"[{i}/{len(selected)}] SKIP (already uploaded): {remote}")
            skipped += 1
            continue
        if args.verify_sha and r["sha256"]:
            actual = sha256_file(local)
            if actual != r["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {local}: {actual} != {r['sha256']}")
        print(f"[{i}/{len(selected)}] UPLOADING ({expected_sz/1024**3:.2f} GiB): {remote}", flush=True)
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=remote,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message=f"Upload {remote} ({r['group']})",
        )
        uploaded += 1

    print(f"\nDONE: uploaded={uploaded}, skipped={skipped}, total={len(selected)}")


if __name__ == "__main__":
    main()
