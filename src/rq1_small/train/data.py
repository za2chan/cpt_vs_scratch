"""Deterministic training/validation streams over the v3 manufacturing window cache.

Every batch is a pure function of (training seed, optimizer step):
  * order: epoch e uses permutation SeedSequence([seed, ORDER_TAG, e]) of all train windows,
    drawn without replacement; the last n_train % batch_size windows of each epoch are dropped
    (drop_last, as in v3);
  * masks: step k uses SeedSequence([seed, MASK_TAG, k]).
So the same seed gives A1 and A2 identical inputs and masks, and resuming at step k needs
nothing but k. Model init and dropout use torch's RNG, which never touches these streams.

Validation uses all val windows in cache order with masks from a fixed seed shared by every run.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

CACHE = Path('/mnt/data/MFM_data/_cache/awesome_windows/awesome_seq512_stride512_da376abb7a1b')
SEQ_LEN, PATCH_LEN, MASK_RATIO = 512, 8, 0.3
N_PATCHES = SEQ_LEN // PATCH_LEN
ORDER_TAG, MASK_TAG, VAL_MASK_TAG, VAL_SUBSET_TAG = 1, 2, 3, 4
VAL_SEED = 20261030


def short_hash(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


class WindowCache:
    """The v3 cache: float32 [n, 512] memmaps plus left-padding lengths (n_observed < 512)."""

    def __init__(self, root=CACHE):
        self.root = Path(root)
        meta = json.loads((self.root/'cache_config.json').read_text())
        self.config_hash, self.n_train, self.n_val = meta['config_hash'], meta['n_train'], meta['n_val']
        if meta['seq_len'] != SEQ_LEN:
            raise ValueError(f"cache seq_len {meta['seq_len']} != {SEQ_LEN}")
        pad = json.loads((self.root/'pad_lengths.json').read_text())
        self.observed = {}
        for split, n in [('train', self.n_train), ('val', self.n_val)]:
            obs = np.full(n, SEQ_LEN, dtype=np.int16)
            for k, v in pad.get(split, {}).items():
                obs[int(k)] = v
            self.observed[split] = obs
        self._mm = {}

    def windows(self, split):
        # Opened lazily so each DataLoader worker maps the file itself.
        if split not in self._mm:
            n = self.n_train if split == 'train' else self.n_val
            self._mm[split] = np.memmap(self.root/f'{split}_windows.bin', dtype='float32', mode='r', shape=(n, SEQ_LEN))
        return self._mm[split]

    def identity(self):
        return {'root': str(self.root), 'config_hash': self.config_hash, 'n_train': self.n_train, 'n_val': self.n_val,
                'train_bytes': (self.root/'train_windows.bin').stat().st_size,
                'val_bytes': (self.root/'val_windows.bin').stat().st_size}

    def __getstate__(self):
        state = dict(self.__dict__); state['_mm'] = {}
        return state


def input_mask(observed):
    """1 = observed, 0 = left padding; [B, 512] uint8."""
    return (np.arange(SEQ_LEN)[None, :] >= (SEQ_LEN - observed.astype(np.int64))[:, None]).astype(np.uint8)


def patch_mask(observed, rng):
    """[B, 64] uint8, 1 = visible, 0 = masked.

    Masks int(n_full * 0.3) patches chosen uniformly among fully observed patches, which is v3's
    PatchMasking + restrict_to_observed rule (19 of 64 without padding, 18 of 62 for n_observed=500).
    """
    b = len(observed)
    first_full = -(-(SEQ_LEN - observed.astype(np.int64)) // PATCH_LEN)      # ceil(padding / patch_len)
    n_full = N_PATCHES - first_full
    n_masked = np.floor(n_full * MASK_RATIO + 1e-9).astype(np.int64)
    scores = rng.random((b, N_PATCHES))
    scores[np.arange(N_PATCHES)[None, :] < first_full[:, None]] = np.inf   # padded patches never masked
    rank = np.empty((b, N_PATCHES), dtype=np.int64)
    rank[np.arange(b)[:, None], np.argsort(scores, axis=1, kind='stable')] = np.arange(N_PATCHES)
    return (rank >= n_masked[:, None]).astype(np.uint8)


def read_rows(mm, idx):
    """mm[idx] with a sorted read for locality, returned in the order of idx."""
    order = np.argsort(idx, kind='stable')
    out = np.empty((len(idx), SEQ_LEN), dtype=np.float32)
    out[order] = mm[idx[order]]
    return out


class TrainStream(Dataset):
    """Item i is the full batch for optimizer step start + i."""

    def __init__(self, cache, seed, batch_size, start, stop):
        self.cache, self.seed, self.batch_size, self.start, self.stop = cache, seed, batch_size, start, stop
        self.steps_per_epoch = cache.n_train // batch_size
        if self.steps_per_epoch < 1:
            raise ValueError('batch larger than the train split')
        self._perm_epoch, self._perm = None, None

    def __len__(self):
        return self.stop - self.start

    def permutation(self, epoch):
        if self._perm_epoch != epoch:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, ORDER_TAG, epoch]))
            self._perm, self._perm_epoch = rng.permutation(self.cache.n_train), epoch
        return self._perm

    def indices(self, step):
        epoch, pos = divmod(step, self.steps_per_epoch)
        return self.permutation(epoch)[pos*self.batch_size:(pos+1)*self.batch_size]

    def batch(self, step):
        idx = self.indices(step)
        obs = self.cache.observed['train'][idx]
        pm = patch_mask(obs, np.random.default_rng(np.random.SeedSequence([self.seed, MASK_TAG, step])))
        x = read_rows(self.cache.windows('train'), idx)
        if not np.isfinite(x).all():
            raise ValueError(f'non-finite values in train batch for step {step}')
        return {'step': step, 'epoch': step // self.steps_per_epoch, 'idx_hash': short_hash(idx), 'mask_hash': short_hash(pm),
                'x': torch.from_numpy(x), 'input_mask': torch.from_numpy(input_mask(obs)), 'patch_mask': torch.from_numpy(pm)}

    def __getitem__(self, i):
        return self.batch(self.start + i)


class ValStream(Dataset):
    """Validation batches in cache order with fixed masks; optional fixed random subset."""

    def __init__(self, cache, batch_size, subset=None):
        self.cache, self.batch_size = cache, batch_size
        if subset:
            rng = np.random.default_rng(np.random.SeedSequence([VAL_SEED, VAL_SUBSET_TAG]))
            self.rows = np.sort(rng.choice(cache.n_val, size=min(subset, cache.n_val), replace=False))
        else:
            self.rows = np.arange(cache.n_val)

    def __len__(self):
        return -(-len(self.rows) // self.batch_size)

    def __getitem__(self, b):
        idx = self.rows[b*self.batch_size:(b+1)*self.batch_size]
        obs = self.cache.observed['val'][idx]
        pm = patch_mask(obs, np.random.default_rng(np.random.SeedSequence([VAL_SEED, VAL_MASK_TAG, int(idx[0])])))
        return {'x': torch.from_numpy(read_rows(self.cache.windows('val'), idx)),
                'input_mask': torch.from_numpy(input_mask(obs)), 'patch_mask': torch.from_numpy(pm)}
