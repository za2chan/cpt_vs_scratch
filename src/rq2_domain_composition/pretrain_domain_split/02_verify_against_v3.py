#!/usr/bin/env python
"""Stage 2 — check the stage-1 index against the v3 corpus records.

For every dataset, the multiset of 64-bit window hashes in outputs/index/<key>.parquet
must equal the multiset of v3 train+val hashes recorded for that dataset folder in
corpus_audit_final_post/outputs_v3/rebuild (awesome_pieces.csv.gz + awesome_{train,val}_hash.npy).
Also reports the v3 train / val counts (the existing split) per dataset.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RB = Path("/mnt/workspace/jaechan_lee/project/corpus_audit_final_post/outputs_v3/rebuild")
FOLDER = {
    "IMS": "NASA_4_Bearings", "XJTU": "XJTU-SY Bearing Datasets", "PHM09": "Gearbox Fault Detection",
    "BOSCH": "Bosch CNC Machining", "NASAMILL": "NASA_3_Milling", "CNCMILL": "CNC Mill Tool Wear",
    "HIRF": "NASA_15_High-Intensity Radiated Field (HIRF) Battery",
    "PAN18650": "Panasonic 18650PF Li-ion Battery Data", "NASABATT": "NASA_5_Batteries",
    "KAMP9": "9_전자부품(배터리팩) 품질보증 AI 데이터셋", "KAMP11": "11_전자부품(배터리팩) 예지보전 AI 데이터셋",
}


def main():
    pieces = pd.read_csv(RB / "awesome_pieces.csv.gz",
                         usecols=["source", "dataset", "file", "n_train", "n_val", "train_start", "val_start"])
    H = {sp: np.load(RB / f"awesome_{sp}_hash.npy", mmap_mode="r") for sp in ("train", "val")}
    out = []
    for key, folder in FOLDER.items():
        idx = pd.read_parquet(HERE / "outputs" / "index" / f"{key}.parquet", columns=["hash", "file"])
        p = pieces[pieces.dataset == folder]
        v3 = {}
        for sp in ("train", "val"):
            q = p[p[f"n_{sp}"] > 0]
            parts = [np.asarray(H[sp][int(s):int(s) + int(n)]) for s, n in zip(q[f"{sp}_start"], q[f"n_{sp}"])]
            v3[sp] = np.concatenate(parts) if parts else np.zeros(0, np.uint64)
        both = np.sort(np.concatenate([v3["train"], v3["val"]]))
        mine = np.sort(idx["hash"].to_numpy(np.uint64))
        same = len(both) == len(mine) and bool((both == mine).all())
        out.append(dict(dataset=key, folder=folder, index_windows=len(mine), v3_train=len(v3["train"]),
                        v3_val=len(v3["val"]), v3_total=len(both), hash_multiset_equal=same,
                        index_files=int(idx.file.nunique()), v3_files_windowed=int(p.file.nunique())))
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(HERE / "outputs" / "check_v3_reproduction.csv", index=False)


if __name__ == "__main__":
    main()
