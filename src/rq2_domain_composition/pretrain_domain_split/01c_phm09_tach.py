#!/usr/bin/env python
"""PHM 2009 gearbox: the Awesome copy has no metadata (Run_N.parquet, header = first data row).
Estimate the shaft-speed level of every run from the 3rd column (tachometer pulse train,
values ~0 / ~5 V): rising edges per 1e5 samples. Used only to stratify validation runs and
to describe the data; not a physical-entity ID (gear set / fault case is not recoverable).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/mnt/data/MFM_data/awesome_industrial_dataset/Gearbox Fault Detection")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "phm09_runs.csv"
rows = []
for fp in sorted(ROOT.glob("Run_*.parquet"), key=lambda p: int(p.stem.split("_")[1])):
    df = pd.read_parquet(fp)
    t = pd.to_numeric(df.iloc[:, 2], errors="coerce").to_numpy(np.float64)
    hi = t > (np.nanmin(t) + np.nanmax(t)) / 2
    edges = int((~hi[:-1] & hi[1:]).sum())
    rows.append(dict(file=fp.name, run=int(fp.stem.split("_")[1]), rows=len(df),
                     header_values="|".join(map(str, df.columns)), tach_edges_per_1e5=edges / len(t) * 1e5,
                     ch1_std=float(pd.to_numeric(df.iloc[:, 0], errors="coerce").std()),
                     ch2_std=float(pd.to_numeric(df.iloc[:, 1], errors="coerce").std())))
r = pd.DataFrame(rows)
r["speed_level"] = pd.cut(r.tach_edges_per_1e5, bins=5, labels=False)
r.to_csv(OUT, index=False)
print(r.groupby("speed_level").tach_edges_per_1e5.agg(["count", "min", "max"]))
print(r.rows.value_counts().head())
