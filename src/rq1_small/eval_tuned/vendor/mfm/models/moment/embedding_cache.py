"""
Encoder Embedding Cache for MOMENT.

When encoder and embedder are frozen, the encoder output for a given input
is always the same. This module caches those outputs to disk as memory-mapped
numpy arrays so that fine-tuning only needs to run the (small) task head.

Memory-mapped I/O means:
  - During extraction: each batch is written directly to disk (no RAM accumulation)
  - During training: only the current batch is loaded into RAM (~100MB)
  - Total RAM usage is independent of dataset size

Typical speedup: 5-10x for fine-tuning.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Extraction
# ─────────────────────────────────────────────────────────────────────────────

def _run_frozen_encoder(
    model: nn.Module,
    timeseries: torch.Tensor,
    input_mask: torch.Tensor,
    task: str = "forecasting",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the frozen part of MOMENT (normalizer -> tokenizer -> embedder -> encoder)."""
    from momentfm.utils.masking import Masking

    batch_size, n_channels, seq_len = timeseries.shape

    x = model.normalizer(x=timeseries, mask=input_mask, mode="norm")
    norm_mean = model.normalizer.mean.clone()
    norm_std = model.normalizer.stdev.clone()

    x = torch.nan_to_num(x, nan=0, posinf=0, neginf=0)
    x = model.tokenizer(x=x)
    embed_mask = torch.ones_like(input_mask) if task == "forecasting" else input_mask
    enc_in = model.patch_embedding(x, mask=embed_mask)

    n_patches = enc_in.shape[2]
    enc_in = enc_in.reshape(batch_size * n_channels, n_patches, model.config.d_model)

    patch_view_mask = Masking.convert_seq_to_patch_view(input_mask, model.patch_len)
    attention_mask = patch_view_mask.repeat_interleave(n_channels, dim=0)

    outputs = model.encoder(inputs_embeds=enc_in, attention_mask=attention_mask)
    enc_out = outputs.last_hidden_state
    enc_out = enc_out.reshape(batch_size, n_channels, n_patches, model.config.d_model)

    return enc_out, norm_mean, norm_std


# ─────────────────────────────────────────────────────────────────────────────
# Streaming memmap writer: write each batch directly to disk, no RAM buildup
# ─────────────────────────────────────────────────────────────────────────────

class _MemmapWriter:
    """Incrementally write batches to a memory-mapped file."""

    def __init__(self, path: str, dtype, sample_shape: tuple, total_samples: int):
        self.path = path
        self.shape = (total_samples, *sample_shape)
        self.fp = np.memmap(path, dtype=dtype, mode="w+", shape=self.shape)
        self.offset = 0

    def write(self, batch: np.ndarray):
        n = batch.shape[0]
        self.fp[self.offset : self.offset + n] = batch
        self.offset += n

    def flush(self):
        self.fp.flush()

    def close(self):
        self.fp.flush()
        del self.fp


def _count_samples(dataloader: DataLoader) -> int:
    """Count total samples in a dataloader without iterating."""
    ds = dataloader.dataset
    return len(ds)


def extract_forecasting_cache(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    pad_fn,
    convert_fn,
) -> str:
    """Extract encoder embeddings and stream-write to memmap files.

    No large RAM allocation — each batch is written directly to disk.
    Returns path to the cache directory.
    """
    model.eval()
    cache_dir = tempfile.mkdtemp(prefix="mfm_fc_cache_")
    total = _count_samples(dataloader)

    writers = {}
    first_batch = True

    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Caching encoder embeddings"):
            if len(batch_data) == 4:
                seq_x, seq_y, _, _ = batch_data
                timeseries, forecast, input_mask = convert_fn(seq_x, seq_y)
            else:
                timeseries, forecast, input_mask = batch_data

            timeseries = timeseries.float().to(device)
            input_mask = input_mask.long().to(device)
            timeseries, input_mask = pad_fn(timeseries, input_mask)

            enc_out, norm_mean, norm_std = _run_frozen_encoder(
                model, timeseries, input_mask, task="forecasting",
            )

            emb_np = enc_out.cpu().numpy().astype(np.float16)
            mean_np = norm_mean.cpu().numpy().astype(np.float16)
            std_np = norm_std.cpu().numpy().astype(np.float16)
            tgt_np = forecast.cpu().numpy().astype(np.float16)

            # Create writers on first batch (now we know shapes)
            if first_batch:
                writers["embeddings"] = _MemmapWriter(
                    os.path.join(cache_dir, "embeddings.npy"), np.float16, emb_np.shape[1:], total)
                writers["norm_means"] = _MemmapWriter(
                    os.path.join(cache_dir, "norm_means.npy"), np.float16, mean_np.shape[1:], total)
                writers["norm_stds"] = _MemmapWriter(
                    os.path.join(cache_dir, "norm_stds.npy"), np.float16, std_np.shape[1:], total)
                writers["targets"] = _MemmapWriter(
                    os.path.join(cache_dir, "targets.npy"), np.float16, tgt_np.shape[1:], total)
                first_batch = False

            writers["embeddings"].write(emb_np)
            writers["norm_means"].write(mean_np)
            writers["norm_stds"].write(std_np)
            writers["targets"].write(tgt_np)

    # Save shapes and close
    for name, w in writers.items():
        np.save(os.path.join(cache_dir, f"{name}_shape.npy"), np.array(w.shape))
        w.close()

    total_mb = sum(
        os.path.getsize(os.path.join(cache_dir, f))
        for f in os.listdir(cache_dir)
    ) / 1024 / 1024
    print(f"  Cached {total} embeddings to disk ({total_mb:.0f} MB)")
    return cache_dir


def extract_classification_cache(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> str:
    """Extract encoder embeddings and stream-write to memmap files."""
    model.eval()
    cache_dir = tempfile.mkdtemp(prefix="mfm_cls_cache_")
    total = _count_samples(dataloader)

    writers = {}
    first_batch = True

    with torch.no_grad():
        for batch_x, labels, input_mask in tqdm(
            dataloader, desc="Caching encoder embeddings"
        ):
            batch_x = batch_x.float().to(device)
            input_mask = input_mask.long().to(device)

            enc_out, _, _ = _run_frozen_encoder(model, batch_x, input_mask, task="classification")

            emb_np = enc_out.cpu().numpy().astype(np.float16)
            mask_np = input_mask.cpu().numpy().astype(np.int64)
            label_np = labels.numpy().astype(np.int64)

            if first_batch:
                writers["embeddings"] = _MemmapWriter(
                    os.path.join(cache_dir, "embeddings.npy"), np.float16, emb_np.shape[1:], total)
                writers["input_masks"] = _MemmapWriter(
                    os.path.join(cache_dir, "input_masks.npy"), np.int64, mask_np.shape[1:], total)
                writers["labels"] = _MemmapWriter(
                    os.path.join(cache_dir, "labels.npy"), np.int64, label_np.shape[1:], total)
                first_batch = False

            writers["embeddings"].write(emb_np)
            writers["input_masks"].write(mask_np)
            writers["labels"].write(label_np)

    for name, w in writers.items():
        np.save(os.path.join(cache_dir, f"{name}_shape.npy"), np.array(w.shape))
        w.close()

    total_mb = sum(
        os.path.getsize(os.path.join(cache_dir, f))
        for f in os.listdir(cache_dir)
    ) / 1024 / 1024
    print(f"  Cached {total} embeddings to disk ({total_mb:.0f} MB)")
    return cache_dir


# ─────────────────────────────────────────────────────────────────────────────
# Memory-mapped Datasets — only current batch in RAM
# ─────────────────────────────────────────────────────────────────────────────

class CachedForecastingDataset(Dataset):
    """Reads encoder embeddings via memory-mapped files. Only accessed data in RAM."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        emb_shape = tuple(np.load(os.path.join(cache_dir, "embeddings_shape.npy")))
        mean_shape = tuple(np.load(os.path.join(cache_dir, "norm_means_shape.npy")))
        std_shape = tuple(np.load(os.path.join(cache_dir, "norm_stds_shape.npy")))
        tgt_shape = tuple(np.load(os.path.join(cache_dir, "targets_shape.npy")))

        self.embeddings = np.memmap(os.path.join(cache_dir, "embeddings.npy"),
                                    dtype=np.float16, mode="r", shape=emb_shape)
        self.norm_means = np.memmap(os.path.join(cache_dir, "norm_means.npy"),
                                    dtype=np.float16, mode="r", shape=mean_shape)
        self.norm_stds = np.memmap(os.path.join(cache_dir, "norm_stds.npy"),
                                   dtype=np.float16, mode="r", shape=std_shape)
        self.targets = np.memmap(os.path.join(cache_dir, "targets.npy"),
                                  dtype=np.float16, mode="r", shape=tgt_shape)

    def __len__(self):
        return self.embeddings.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.embeddings[idx].copy()).float(),
            torch.from_numpy(self.norm_means[idx].copy()).float(),
            torch.from_numpy(self.norm_stds[idx].copy()).float(),
            torch.from_numpy(self.targets[idx].copy()).float(),
        )


class CachedClassificationDataset(Dataset):
    """Reads encoder embeddings via memory-mapped files."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        emb_shape = tuple(np.load(os.path.join(cache_dir, "embeddings_shape.npy")))
        mask_shape = tuple(np.load(os.path.join(cache_dir, "input_masks_shape.npy")))
        label_shape = tuple(np.load(os.path.join(cache_dir, "labels_shape.npy")))

        self.embeddings = np.memmap(os.path.join(cache_dir, "embeddings.npy"),
                                    dtype=np.float16, mode="r", shape=emb_shape)
        self.input_masks = np.memmap(os.path.join(cache_dir, "input_masks.npy"),
                                     dtype=np.int64, mode="r", shape=mask_shape)
        self.labels = np.memmap(os.path.join(cache_dir, "labels.npy"),
                                 dtype=np.int64, mode="r", shape=label_shape)

    def __len__(self):
        return self.embeddings.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.embeddings[idx].copy()).float(),
            int(self.labels[idx]),
            torch.from_numpy(self.input_masks[idx].copy()),
        )


def cleanup_cache(*paths: str):
    """Delete temporary cache directories."""
    for p in paths:
        try:
            if p and os.path.isdir(p):
                shutil.rmtree(p)
            elif p and os.path.isfile(p):
                os.remove(p)
        except OSError:
            pass
