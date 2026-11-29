#!/usr/bin/env python
"""Stage 5 — re-read the candidate manifest and check it independently of stage 4.

Per field: train rows == 1,000,000; window_uid unique in train and in val; content hashes
unique in train and in val; train ∩ val on window_uid / hash / group_id / run_id = 0;
every manifest row exists in the stage-1 index with the same hash; validation groups are
complete (all index windows of a val group are in val, up to duplicate-content drops);
no window matches a downstream record; entity overlap reported (expected for run-level units).
Writes outputs/manifest/verification.json.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
MAN = HERE / "outputs" / "manifest"
IDX = HERE / "outputs" / "index"
FIELDS = {"R": ["IMS", "XJTU", "PHM09"], "M": ["BOSCH", "NASAMILL", "CNCMILL"],
          "B": ["HIRF", "PAN18650", "NASABATT", "KAMP9"]}


def main():
    dsh = pd.read_csv(HERE / "outputs" / "downstream_overlap_detail.csv", dtype={"pretrain_hash": str})
    dsh_h = set(dsh.pretrain_hash.astype("uint64").tolist()) if len(dsh) else set()
    res = {}
    for f, keys in FIELDS.items():
        tr = pd.read_parquet(MAN / f"{f}_train.parquet")
        va = pd.read_parquet(MAN / f"{f}_val.parquet")
        idx = pd.concat([pd.read_parquet(IDX / f"{k}.parquet", columns=["dataset", "file", "seg_key", "col",
                                                                          "piece_start", "w_idx", "hash"])
                         for k in keys], ignore_index=True)
        idx["window_uid"] = (idx.dataset + "|" + idx.file + "|" + idx.seg_key + "|" + idx.col + "|"
                             + idx.piece_start.astype(str) + "|" + idx.w_idx.astype(str))
        ih = idx.set_index("window_uid").hash
        both = pd.concat([tr, va])
        in_index = both.window_uid.isin(ih.index)
        same_hash = (ih.reindex(both.window_uid).to_numpy() == both.hash.to_numpy())
        groups = pd.read_csv(HERE / "outputs" / "groups.csv")
        gsz = groups[groups.field == f].set_index("group_id").windows
        vsz = va.groupby("group_id").size()
        vg = pd.read_csv(MAN / "val_groups.csv")
        heldout = set(vg[vg.field == f].group_id)
        r = {
            "train_rows": len(tr), "train_unique_window_uid": int(tr.window_uid.nunique()),
            "train_unique_hash": int(tr.hash.nunique()),
            "val_rows": len(va), "val_unique_window_uid": int(va.window_uid.nunique()),
            "val_unique_hash": int(va.hash.nunique()),
            "val_groups": int(va.group_id.nunique()),
            "train_val_window_uid_intersection": len(set(tr.window_uid) & set(va.window_uid)),
            "train_val_hash_intersection": len(set(tr.hash) & set(va.hash)),
            "train_val_group_id_intersection": len(set(tr.group_id) & set(va.group_id)),
            "train_val_run_id_intersection": len(set(tr.run_id) & set(va.run_id)),
            "train_val_entity_id_intersection": sorted(set(tr.entity_id) & set(va.entity_id)),
            "rows_missing_from_index": int((~in_index).sum()),
            "rows_hash_mismatch_vs_index": int((~same_hash).sum()),
            "val_groups_partially_evaluated": {g: [int(vsz[g]), int(gsz[g])] for g in vsz.index if vsz[g] != gsz[g]},
            "heldout_groups_listed": int(len(heldout)),
            "train_rows_in_heldout_groups": int(tr.group_id.isin(heldout).sum()),
            "val_rows_outside_heldout_groups": int((~va.group_id.isin(heldout)).sum()),
            "downstream_matches_in_manifest": int(both.hash.isin(dsh_h).sum()),
            "train_by_dataset": tr.groupby("dataset").size().to_dict(),
            "val_by_dataset": va.groupby("dataset").size().to_dict(),
        }
        r["pass"] = (r["train_rows"] == 1_000_000 and r["train_unique_window_uid"] == 1_000_000
                     and r["train_unique_hash"] == 1_000_000 and r["val_unique_hash"] == r["val_rows"]
                     and r["train_val_window_uid_intersection"] == 0 and r["train_val_hash_intersection"] == 0
                     and r["train_val_group_id_intersection"] == 0 and r["train_val_run_id_intersection"] == 0
                     and r["rows_missing_from_index"] == 0 and r["rows_hash_mismatch_vs_index"] == 0
                     and r["downstream_matches_in_manifest"] == 0
                     and r["train_rows_in_heldout_groups"] == 0 and r["val_rows_outside_heldout_groups"] == 0)
        res[f] = r
        print(f, json.dumps(r, ensure_ascii=False, default=int), flush=True)
    (MAN / "verification.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=int))


if __name__ == "__main__":
    main()
