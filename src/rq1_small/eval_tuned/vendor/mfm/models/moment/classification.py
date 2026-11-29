"""
MOMENT classification backend.

Uses MOMENT's classification head for multiclass time series classification.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from mfm.models.moment.base import MOMENTBackend


class MOMENTClassification(MOMENTBackend):
    """MOMENT multiclass classification."""

    def load_pretrained(self, task_name: str = "classification", **kwargs) -> None:
        """Load pretrained model, defaulting to classification."""
        super().load_pretrained(task_name=task_name, **kwargs)

    def _disable_gradient_checkpointing(self):
        """Disable gradient checkpointing to avoid warnings with frozen encoder."""
        disabled = False
        if hasattr(self.model, "gradient_checkpointing_disable"):
            try:
                self.model.gradient_checkpointing_disable()
                disabled = True
            except Exception:
                pass
        for module in self.model.modules():
            if hasattr(module, "gradient_checkpointing"):
                try:
                    if getattr(module, "gradient_checkpointing"):
                        module.gradient_checkpointing = False
                        disabled = True
                except Exception:
                    pass
            if hasattr(module, "gradient_checkpointing_disable"):
                try:
                    module.gradient_checkpointing_disable()
                    disabled = True
                except Exception:
                    pass
        if disabled:
            print("  Disabled gradient checkpointing for classification fine-tuning")

    def fine_tune(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune MOMENT for multiclass classification.

        When encoder and embedder are frozen (default), uses embedding cache:
        encoder output is computed once and reused across epochs.
        """
        if self.model is None or self._task_name != "classification":
            self.load_pretrained(task_name="classification")

        self._disable_gradient_checkpointing()
        warnings.filterwarnings(
            "ignore",
            message="None of the inputs have requires_grad=True. Gradients will be None",
            category=UserWarning,
        )

        if self.config.model.freeze_encoder and self.config.model.freeze_embedder:
            return self._fine_tune_cached(train_loader, val_loader)
        return self._fine_tune_full(train_loader, val_loader)

    def _fine_tune_cached(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune with embedding cache (head-only, encoder skipped after 1st pass)."""
        from mfm.models.moment.embedding_cache import (
            extract_classification_cache,
            CachedClassificationDataset,
            cleanup_cache,
        )

        print("Starting MOMENT classification fine-tuning (embedding cache mode)...")
        print(f"  Hyperparams: lr={self.config.training.moment_ft_learning_rate}, "
              f"batch_size={train_loader.batch_size or self.config.training.batch_size}, "
              f"epochs={self.config.training.ft_epochs}, "
              f"head_type={self.config.model.head_type}")

        # Step 1: Cache encoder outputs to disk
        train_cache_path = extract_classification_cache(
            self.model, train_loader, self.device,
        )
        cached_train_ds = CachedClassificationDataset(train_cache_path)
        bs = train_loader.batch_size or self.config.training.batch_size
        cached_train_loader = DataLoader(
            cached_train_ds, batch_size=bs,
            shuffle=True, num_workers=0,
        )

        # Cache val embeddings for per-epoch monitoring (no model selection —
        # training stays fixed-epoch so milestone/data-efficiency semantics hold).
        cached_val_loader = None
        val_cache_path = None
        if val_loader is not None and len(val_loader) > 0:
            val_cache_path = extract_classification_cache(
                self.model, val_loader, self.device,
            )
            cached_val_loader = DataLoader(
                CachedClassificationDataset(val_cache_path),
                batch_size=bs, shuffle=False, num_workers=0,
            )

        # Step 2: Train head only
        self.model.train()
        head = self.model.head
        n_channels = cached_train_ds.embeddings.shape[1]  # C from [N, C, n_patches, d_model]

        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=self.config.training.moment_ft_learning_rate,
            weight_decay=self.config.training.moment_ft_weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        epoch_steps = len(cached_train_loader)
        total_epoch_iterations = epoch_steps * self.config.training.ft_epochs
        max_iter = self.config.training.ft_max_iterations
        use_iteration_limit = max_iter > 0 and max_iter < total_epoch_iterations
        total_steps = max_iter if use_iteration_limit else total_epoch_iterations
        global_step = 0
        losses: List[float] = []

        # Milestone checkpointing
        milestone = None
        if self.config.training.ft_save_milestones and hasattr(self, '_milestone_dir'):
            from mfm.models.moment.milestone import MilestoneTracker
            milestone = MilestoneTracker(
                total_steps, self.config.training.ft_milestone_pcts, self._milestone_dir,
            )

        for epoch in range(self.config.training.ft_epochs):
            epoch_losses: List[float] = []
            for enc_out, labels, input_mask in tqdm(
                cached_train_loader,
                desc=f"Cls Epoch {epoch+1}/{self.config.training.ft_epochs}",
            ):
                if use_iteration_limit and global_step >= total_steps:
                    break
                optimizer.zero_grad()

                enc_out = enc_out.to(self.device)
                labels = labels.long().to(self.device)
                input_mask = input_mask.to(self.device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    # Apply reduction (concat) then head — same as MOMENT.classify()
                    batch_size = enc_out.shape[0]
                    n_patches = enc_out.shape[2]
                    d_model = enc_out.shape[3]
                    reduced = enc_out.permute(0, 2, 3, 1).reshape(
                        batch_size, n_patches, d_model * n_channels,
                    )
                    logits = head(reduced, input_mask=input_mask)
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), self.config.training.gradient_clip,
                )
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())
                global_step += 1

                if milestone:
                    milestone.check_and_save(global_step, head)

            avg = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            losses.append(avg)
            msg = f"Epoch {epoch+1}: Classification Loss = {avg:.6f}"
            if cached_val_loader is not None:
                val_loss = self._eval_cached_val_loss(
                    cached_val_loader, head, n_channels, criterion, use_amp,
                )
                msg += f"  Val Loss = {val_loss:.6f}"
            print(msg)
            if use_iteration_limit and global_step >= total_steps:
                print(f"Reached max_iterations ({total_steps}). Stopping classification fine-tuning.")
                break

        if milestone:
            milestone.save_final(head)

        self._is_trained = True
        cleanup_cache(train_cache_path)
        if val_cache_path is not None:
            cleanup_cache(val_cache_path)
        return {"train_loss": losses[-1] if losses else 0.0}

    def _eval_cached_val_loss(
        self, cached_val_loader, head, n_channels, criterion, use_amp,
    ) -> float:
        """Compute CrossEntropy loss on cached val embeddings (monitoring only)."""
        head.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for enc_out, labels, input_mask in cached_val_loader:
                enc_out = enc_out.to(self.device)
                labels = labels.long().to(self.device)
                input_mask = input_mask.to(self.device)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    batch_size = enc_out.shape[0]
                    n_patches = enc_out.shape[2]
                    d_model = enc_out.shape[3]
                    reduced = enc_out.permute(0, 2, 3, 1).reshape(
                        batch_size, n_patches, d_model * n_channels,
                    )
                    logits = head(reduced, input_mask=input_mask)
                    val_losses.append(criterion(logits, labels).item())
        head.train()
        return float(np.mean(val_losses)) if val_losses else float("nan")

    def _fine_tune_full(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, Any]:
        """Fine-tune with full forward pass (when encoder is not frozen)."""
        print(f"  Hyperparams: lr={self.config.training.moment_ft_learning_rate}, "
              f"batch_size={train_loader.batch_size or self.config.training.batch_size}, "
              f"epochs={self.config.training.ft_epochs}, "
              f"head_type={self.config.model.head_type}")
        self.model.train()
        optimizer = self._build_optimizer_with_icm(
            self.config.training.moment_ft_learning_rate,
            self.config.training.moment_ft_weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        epoch_steps = len(train_loader)
        total_epoch_iterations = epoch_steps * self.config.training.ft_epochs
        max_iter = self.config.training.ft_max_iterations
        use_iteration_limit = max_iter > 0 and max_iter < total_epoch_iterations
        total_steps = max_iter if use_iteration_limit else total_epoch_iterations
        global_step = 0
        losses: List[float] = []

        milestone = None
        if self.config.training.ft_save_milestones and hasattr(self, '_milestone_dir'):
            from mfm.models.moment.milestone import MilestoneTracker
            milestone = MilestoneTracker(
                total_steps, self.config.training.ft_milestone_pcts, self._milestone_dir,
            )

        for epoch in range(self.config.training.ft_epochs):
            epoch_losses: List[float] = []
            for batch_x, labels, input_mask in tqdm(train_loader, desc=f"Cls Epoch {epoch+1}/{self.config.training.ft_epochs}"):
                if use_iteration_limit and global_step >= total_steps:
                    break
                optimizer.zero_grad()
                batch_x = batch_x.float().to(self.device)
                labels = labels.long().to(self.device)
                input_mask = input_mask.long().to(self.device)
                self._set_icm_channels(batch_x.shape[1])

                with torch.amp.autocast("cuda", enabled=use_amp):
                    output = self.model(x_enc=batch_x, input_mask=input_mask)
                    loss = criterion(output.logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self._get_all_parameters(), self.config.training.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
                epoch_losses.append(loss.item())
                global_step += 1

                if milestone:
                    milestone.check_and_save(global_step, self.model.head)

            avg = float(np.mean(epoch_losses)) if epoch_losses else 0.0
            losses.append(avg)
            msg = f"Epoch {epoch+1}: Classification Loss = {avg:.6f}"
            if val_loader is not None and len(val_loader) > 0:
                msg += f"  Val Loss = {self._eval_full_val_loss(val_loader, criterion, use_amp):.6f}"
            print(msg)
            if use_iteration_limit and global_step >= total_steps:
                print(f"Reached max_iterations ({total_steps}). Stopping classification fine-tuning.")
                break

        if milestone:
            milestone.save_final(self.model.head)

        self._is_trained = True
        return {"train_loss": losses[-1] if losses else 0.0}

    def _eval_full_val_loss(self, val_loader, criterion, use_amp) -> float:
        """Compute CrossEntropy loss on val via full forward (monitoring only)."""
        self.model.eval()
        val_losses: List[float] = []
        with torch.no_grad():
            for batch_x, labels, input_mask in val_loader:
                batch_x = batch_x.float().to(self.device)
                labels = labels.long().to(self.device)
                input_mask = input_mask.long().to(self.device)
                self._set_icm_channels(batch_x.shape[1])
                with torch.amp.autocast("cuda", enabled=use_amp):
                    output = self.model(x_enc=batch_x, input_mask=input_mask)
                    val_losses.append(criterion(output.logits, labels).item())
        self.model.train()
        return float(np.mean(val_losses)) if val_losses else float("nan")

    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict class labels using MOMENT classification head."""
        if self.model is None or self._task_name != "classification":
            self.load_pretrained(task_name="classification")

        self.model.eval()
        all_pred: List[np.ndarray] = []
        all_true: List[np.ndarray] = []
        with torch.no_grad():
            for batch_x, labels, input_mask in tqdm(data_loader, desc="Predicting classes"):
                batch_x = batch_x.float().to(self.device)
                labels = labels.long().to(self.device)
                input_mask = input_mask.long().to(self.device)
                self._set_icm_channels(batch_x.shape[1])
                output = self.model(x_enc=batch_x, input_mask=input_mask)
                pred = torch.argmax(output.logits, dim=-1)
                all_pred.append(pred.cpu().numpy())
                all_true.append(labels.cpu().numpy())

        preds = np.concatenate(all_pred, axis=0) if all_pred else np.array([])
        trues = np.concatenate(all_true, axis=0) if all_true else np.array([])
        return preds, trues
