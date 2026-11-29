"""Shared paths / helpers for the RQ0 domain-gap evaluation. Read-only use of existing project code."""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HOME", "/mnt/workspace/jaechan_lee/.cache/huggingface")

import numpy as np

PRJ = Path("/mnt/workspace/jaechan_lee/project")
HERE = PRJ / "rq0_domain_gap_eval"
DATA = HERE / "data"
RES = HERE / "results"
V3E = PRJ / "final_retrain_v3_eval"          # existing linear-probe results (read only)

sys.path.insert(0, str(PRJ / "cpt_vs_scratch/eval_tuned"))
sys.path.insert(0, str(PRJ / "downstream_pilots"))
sys.path.insert(0, str(PRJ / "final_encoder_evaluation/scripts"))

HF_REV_LARGE = "ca58581bc7bea2ebed4e80dc0a3e4b8b609c6ecc"
V3_LARGE = str(PRJ / "final_retrain_v3/checkpoints/kamp_awesome_final_v3_nomax_large/checkpoint_moment_joint_final.pth")
ENCODERS = {"vanilla_large": "vanilla", "v3_large": V3_LARGE}
HEAD_SEEDS = [42, 43, 44, 45, 46]
MFG_T7 = ["tep", "sk_chemical", "hydraulic_system", "samyang", "coal_fired_boiler"]
GEN = ["ETTh1", "weather", "exchange_rate"]
RIDGE_ALPHAS = [float(10 ** k) for k in np.arange(-3, 5.01, 0.5)]   # same grid as fe_heads.MC_ALPHAS


def load_protocol():
    p = json.loads((PRJ / "cpt_vs_scratch/eval_tuned/protocol.json").read_text())
    p["size"] = "large"
    p["hf_revision"] = HF_REV_LARGE
    p["head_seeds"] = list(HEAD_SEEDS)
    return p


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False, allow_nan=False, default=_np_default))
    os.replace(tmp, path)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def macro_f1(y, pred, k):
    f = []
    for j in range(k):
        tp = np.sum((pred == j) & (y == j)); fp = np.sum((pred == j) & (y != j)); fn = np.sum((pred != j) & (y == j))
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


class RidgePath:
    """Closed-form ridge for every alpha of a grid via one SVD of the centered training design.
    Columns are standardized with training statistics (zero-variance columns left at 0)."""

    def __init__(self, X, Y, gpu=True):
        import torch
        self.torch = torch
        dev = "cuda" if gpu and torch.cuda.is_available() else "cpu"
        X = torch.as_tensor(X, dtype=torch.float64, device=dev)
        Y = torch.as_tensor(Y, dtype=torch.float64, device=dev)
        if Y.ndim == 1:
            Y = Y[:, None]
        self.mu = X.mean(0); sd = X.std(0, unbiased=False); sd[sd == 0] = 1.0; self.sd = sd
        Z = (X - self.mu) / self.sd
        self.ym = Y.mean(0)
        U, s, Vt = torch.linalg.svd(Z, full_matrices=False)
        self.s, self.Vt, self.UtY = s, Vt, U.T @ (Y - self.ym)
        self.dev = dev

    def coef(self, a):
        return self.Vt.T @ ((self.s / (self.s ** 2 + a))[:, None] * self.UtY)

    def predict(self, X, a, W=None):
        torch = self.torch
        X = torch.as_tensor(X, dtype=torch.float64, device=self.dev)
        W = self.coef(a) if W is None else W
        return (((X - self.mu) / self.sd) @ W + self.ym).cpu().numpy()
