"""Shared paths and read-only guards for the final_post corpus audit.

Every script in this folder only READS the training code, raw data, caches, logs and
checkpoints. Outputs go to the audit folder (AUDIT_DIR). `assert_outside_protected`
is called on every output path before writing.
"""
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True          # never write __pycache__ into the training code
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

AUDIT_DIR = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("AUDIT_OUT", str(AUDIT_DIR / "outputs")))
EVID = AUDIT_DIR / "evidence"

CODE_DIR = Path(os.environ.get("AUDIT_CODE_DIR", "/mnt/workspace/jaechan_lee/project/final_retrain"))
DATA_ROOT = Path(os.environ.get("AUDIT_DATA_ROOT", "/mnt/data/MFM_data"))
AWESOME_DIR = DATA_ROOT / "awesome_industrial_dataset"
POST_DIR = DATA_ROOT / "post_awesome_dataset"
KAMP_DIR = DATA_ROOT / "kamp_dataset"
DOWNSTREAM_DIR = DATA_ROOT / "downstream_task"
CACHE_ROOT = DATA_ROOT / "_cache" / "awesome_windows"
CACHE_ID = os.environ.get("AUDIT_CACHE_ID", "awesome_seq512_stride512_12209aba6fbe")
CACHE_DIR = CACHE_ROOT / CACHE_ID
RUN_LOG_DIR = CODE_DIR / "checkpoints" / "logs" / "20261018_040512"
CKPT = {s: CODE_DIR / "checkpoints" / f"kamp_awesome_final_post_nomax_{s}" for s in ("small", "base", "large")}

# Run settings recorded in train_config.json (identical for the three sizes; checked in audit_meta.py)
SEQ_LEN = 512
STRIDE = 512
MIN_ROWS = 512          # KAMP --min_rows
AWESOME_MIN_ROWS = 512  # --awesome_min_rows
MAX_MISSING = 0.3
VAL_SPLIT = 0.02
BATCH = 2048
EPOCHS = 2

PROTECTED = [CODE_DIR, Path("/mnt/workspace/jaechan_lee/project/final_retrain"), DATA_ROOT]


def assert_outside_protected(p: Path) -> Path:
    p = Path(p).resolve()
    for q in PROTECTED:
        q = q.resolve()
        if p == q or q in p.parents:
            raise RuntimeError(f"refusing to write inside protected path {q}: {p}")
    return p


def import_training_code():
    """Import the run's loader modules without writing bytecode."""
    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))
    from mfm.data import awesome_dataset as ad      # noqa: E402
    from mfm.data import kamp_dataset as kd         # noqa: E402
    return ad, kd
