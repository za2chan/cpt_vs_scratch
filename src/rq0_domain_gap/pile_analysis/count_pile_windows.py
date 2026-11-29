"""Count Time Series Pile pre-training windows with the official moment-research loader.

Mirrors moment/data/dataloader.py::get_timeseries_dataloader(dataset_names='all'):
each dataset class is built with the merged default.yaml + pretrain.yaml args, and
ConcatDataset keeps only datasets with ds.length_timeseries >= seq_len.
"""
import json
import os
import sys
from argparse import Namespace

import yaml
from joblib import Parallel, delayed

REPO = sys.argv[1]
OUT = sys.argv[2]
sys.path.insert(0, REPO)

# moment.common only calls dotenv.load_dotenv(); MOMENT_DATA_DIR comes from the env instead.
import types  # noqa: E402

sys.modules.setdefault("dotenv", types.SimpleNamespace(load_dotenv=lambda *a, **k: None))

from moment.data.dataloader import get_all_datasets  # noqa: E402


def load_args(split):
    cfg = yaml.safe_load(open(os.path.join(REPO, "configs/default.yaml")))
    cfg.update(yaml.safe_load(open(os.path.join(REPO, "configs/pretraining/pretrain.yaml"))))
    cfg["data_split"] = split
    cfg["batch_size"] = cfg["train_batch_size"]
    return cfg


def build(name, cls, cfg):
    kw = dict(cfg, full_file_path_and_name=name)
    try:
        ds = cls(**kw)
        return dict(name=name, cls=cls.__name__, ok=True,
                    length_timeseries=int(ds.length_timeseries),
                    n_channels=int(getattr(ds, "n_channels", 1)),
                    len=int(len(ds)),
                    kept=bool(ds.length_timeseries >= cfg["seq_len"]))
    except Exception as e:  # report, don't hide
        return dict(name=name, cls=cls.__name__, ok=False, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    _, name_to_cls = get_all_datasets(1.0)
    results = {}
    for split in ["train", "val"]:
        cfg = load_args(split)
        # fork-based backend so workers inherit the dotenv stub
        rows = Parallel(n_jobs=48, backend="multiprocessing", verbose=0)(
            delayed(build)(n, c, cfg) for n, c in name_to_cls.items())
        results[split] = rows
        kept = [r for r in rows if r.get("ok") and r["kept"]]
        print(f"[{split}] datasets={len(rows)} failed={sum(not r['ok'] for r in rows)} "
              f"kept={len(kept)} windows={sum(r['len'] for r in kept):,}", flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
